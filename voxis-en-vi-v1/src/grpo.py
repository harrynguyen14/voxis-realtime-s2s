"""S3 GRPO (free-running RL with chrF + EOS reward and Teacher KL anchor, docs/S2S_STUDENT_LM.md §3).

Fixes exposure bias and teaches the student to emit TEXT_EOS on silence after SRC_EOS:
  1. Student runs free-running rollouts (ParallelLMGen / LMGen, G=4 per utterance) on English source codes
     followed by Mimi silence frames after SRC_EOS.
  2. Rewards each rollout by sentence chrF + EOS bonus - excessive-length penalty; group-normalized advantage.
  3. Updates policy with PPO-clip on text tokens (up to TEXT_EOS) + KL anchor to the 3B Teacher (text + audio).

  python grpo.py train --resume out_par1536/student.pt --cache D/en-vi/en-vi-grounded-v2 \
      --teacher W/release/twoway_grpo1400 --ids text_ids.json --mimi M --tokenizer T \
      --fleurs data/fleurs/en_vi_test.jsonl --out out_grpo --backup-dir DRIVE_DIR
  python grpo.py check
"""
import argparse
import math
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

import evaluate
import student
from cache import SRC_EOS, TEXT_EOS, shards as list_shards
from distill import N_TEXT, make_lut, pad, teacher_text_probs


def silence_template(mimi, device, seconds=8.0):
    """Precompute Mimi silence codes once so rollouts never need to run Mimi during training."""
    n_samples = int(evaluate.SR * seconds)
    with torch.no_grad():
        return mimi.encode(torch.zeros(1, 1, n_samples, device=device)).cpu()  # [1, N_CB, T_sil]


def build_source_batch(utts, sil_codes, tail_frames=40, max_src_frames=250):
    """Build [B, N_CB, T_max] English source codes + SRC_EOS + Mimi silence tail."""
    trimmed = []
    for x in utts:
        en = min(int(x["en_frames"]), max_src_frames)
        trimmed.append((x["codes"][17:17 + student.N_CB, :en], en))
    t_max = max(en for _, en in trimmed) + 1 + tail_frames
    out = torch.empty((len(trimmed), student.N_CB, t_max), dtype=torch.long)
    for i, (src, en) in enumerate(trimmed):
        out[i, :, :en] = src
        out[i, :, en] = SRC_EOS
        rem = t_max - (en + 1)
        if rem > 0:
            reps = math.ceil(rem / sil_codes.shape[-1])
            out[i, :, en + 1:] = sil_codes[0].repeat(1, reps)[:, :rem]
    return out, torch.tensor([en for _, en in trimmed], dtype=torch.long)


@torch.no_grad()
def rollout_group(st, src_batch, sil_codes, group_size=4, temp=0.8, top_k=250):
    """Run G free-running rollouts per utterance; returns made [B*G, 1+N_CB, T_out] and expanded src."""
    dev = next(st.parameters()).device
    st.eval()
    src_g = src_batch.repeat_interleave(group_size, dim=0).to(dev)  # [B*G, N_CB, T_src]
    bg = src_g.shape[0]
    gen = student.make_gen(st, use_sampling=(temp > 0), temp=max(temp, 1e-6), temp_text=max(temp, 1e-6),
                         top_k=top_k, top_k_text=top_k, condition_tensors=evaluate.conditions(st))
    reps = math.ceil(gen.max_delay / sil_codes.shape[-1])
    warm = sil_codes.repeat(bg, 1, reps)[:, :, :gen.max_delay].to(dev)
    outs, done = [], torch.zeros(bg, dtype=torch.bool, device=dev)
    with gen.streaming(bg):
        for t in range(warm.shape[-1]):
            gen.step(warm[:, :, t:t + 1])
        for t in range(src_g.shape[-1]):
            o = gen.step(src_g[:, :, t:t + 1])
            if o is None:
                continue
            outs.append(o[:, :1 + student.N_CB, 0])
            done |= o[:, 0, 0] == TEXT_EOS
            if done.all():
                break
    st.train()
    made = torch.stack(outs, -1)  # [B*G, 1+N_CB, T_out]
    return made, src_g


def score_rollouts(made, refs, table, sp, group_size, eos_bonus=0.05, len_pen=0.25, src_eos_pos=None, prefix_alpha=0.7):
    """Compute Prefix+Full chrF advantage (Hibiki-Zero) and SegRPO split EOS+length advantage."""
    import sacrebleu
    seqs = made[:, 0].tolist()
    r_qual, r_eos_list, chrf_vals, eos_flags = [], [], [], []
    n_table = len(table)

    def _decode(tok_ids):
        t_ids = [table[i] for i in tok_ids if 3 < i < n_table]
        return sp.decode(t_ids) if sp is not None else " ".join(map(str, t_ids))

    for idx, seq in enumerate(seqs):
        ref = refs[idx // group_size]
        has_eos = TEXT_EOS in seq
        cut = seq[:seq.index(TEXT_EOS)] if has_eos else seq
        pred = _decode(cut)
        c_full = sacrebleu.sentence_chrf(pred, [ref]).score / 100.0 if pred.strip() else 0.0
        if src_eos_pos is not None and prefix_alpha < 1.0:
            mid_cut = cut[:int(src_eos_pos[idx].item())]
            pred_mid = _decode(mid_cut)
            ref_mid = ref[:max(1, int(len(ref) * 0.65))]
            c_mid = sacrebleu.sentence_chrf(pred_mid, [ref_mid]).score / 100.0 if pred_mid.strip() else 0.0
            c_score = (1.0 - prefix_alpha) * c_mid + prefix_alpha * c_full
        else:
            c_score = c_full
        r_eos = eos_bonus if (has_eos and pred.strip()) else -eos_bonus
        ratio = len(pred) / max(len(ref), 1)
        r_len = len_pen * max(0.0, ratio - 1.35)
        r_qual.append(c_score - r_len)
        r_eos_list.append(r_eos - r_len)
        chrf_vals.append(c_full * 100.0)
        eos_flags.append(float(has_eos))

    def _norm(vals):
        t = torch.tensor(vals, dtype=torch.float32).view(-1, group_size)
        std = t.std(dim=1, keepdim=True)
        return torch.where(std > 1e-6, (t - t.mean(dim=1, keepdim=True)) / (std + 1e-6), torch.zeros_like(t)).flatten()

    adv_q = _norm(r_qual)
    adv_e = _norm(r_eos_list)
    r_mean = (sum(r_qual) + sum(r_eos_list)) / max(len(r_qual), 1)
    return adv_q, adv_e, r_mean, sum(chrf_vals) / len(chrf_vals), sum(eos_flags) / len(eos_flags)


def eos_policy_mask(made_text, text_mask):
    """True at valid positions up to and including the first TEXT_EOS."""
    B, T = made_text.shape
    is_eos = made_text == TEXT_EOS
    # Cumsum of eos before current position == 0 means we haven't passed the first EOS yet
    before_or_at_eos = (is_eos.cumsum(dim=1) - is_eos.long()) == 0
    return text_mask & before_or_at_eos


def to_teacher_codes33(codes_st, to_teacher, t_dev):
    """Convert student [B, 17, T] rollout codes into [B, 33, T] for Teacher 3B KL anchor."""
    B, _, T = codes_st.shape
    c33 = torch.full((B, 33, T), -1, dtype=torch.long, device=t_dev)
    t_ids = to_teacher[codes_st[:, 0]].to(t_dev)
    c33[:, 0] = torch.where(t_ids >= 0, t_ids, t_ids.new_full((), 3))
    c33[:, 1:1 + student.N_CB] = codes_st[:, 1:1 + student.N_CB].to(t_dev)
    c33[:, 17:17 + student.N_CB] = codes_st[:, 1 + student.N_CB:].to(t_dev)
    return c33


def train(a):
    student.setup_cuda()
    s_dev = torch.device(a.student_device)
    amp_dtype = student.resolve_dtype(a.dtype, s_dev)
    use_amp = s_dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    use_scaler = s_dev.type == "cuda" and amp_dtype == torch.float16

    table, _ = student.text_table(a.ids, a.other)
    to_teacher = evaluate.to_teacher_ids(table, a.other, s_dev)
    st, ck = student.load(a.resume, s_dev)
    cfg = ck["config"]
    assert ck.get("other", False) == a.other, "--other must match checkpoint"

    teacher = None
    table_t = None
    if a.teacher:
        from teacher import load_teacher
        teacher = getattr(a, "teacher_model", None) or load_teacher(a.teacher, a.teacher_device, dtype=amp_dtype)
        table_t = torch.tensor(table, device=next(teacher.parameters()).device)

    import sentencepiece as spm
    sp = getattr(a, "sp_model", None) or spm.SentencePieceProcessor(model_file=a.tokenizer)
    mimi = getattr(a, "mimi_model", None) or evaluate.load_mimi(a.mimi, st, s_dev)
    sil_codes = silence_template(mimi, s_dev, seconds=8.0)

    opt = torch.optim.AdamW(st.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = 0
    if ck.get("stage") == "grpo":
        opt.load_state_dict(ck["opt"])
        if use_scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step = ck["step"]

    all_shards = list_shards(a.cache)
    train_paths = [p for p in all_shards if "validation" not in p] or all_shards
    rng = random.Random(a.seed + step)
    rows = evaluate.read_rows(a.fleurs, a.fleurs_n) if a.fleurs else None
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "student_grpo.pt")

    def sample_utts():
        while True:
            rng.shuffle(train_paths)
            for p in train_paths:
                s = [x for x in torch.load(p, weights_only=True)["samples"]
                     if 10 <= int(x["en_frames"]) <= a.max_src_frames and x.get("text_vi", "").strip()]
                rng.shuffle(s)
                yield from s

    utt_it = sample_utts()

    best_chrf = ck.get("best_chrf", -1.0) if ck.get("stage") == "grpo" else -1.0
    stale_evals = 0
    early_stop = getattr(a, "early_stop", 0)

    def save(save_path=None):
        target = save_path or path
        extra = dict(other=a.other, opt=opt.state_dict(), scaler=scaler.state_dict(),
                     step=step, stage="grpo", best_chrf=best_chrf)
        student.save(target, st, cfg, **extra)
        if a.backup_dir:
            try:
                os.makedirs(a.backup_dir, exist_ok=True)
                dst = os.path.join(a.backup_dir, os.path.basename(target))
                shutil.copy2(target, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
            except Exception as e:
                tqdm.write(f"backup failed: {type(e).__name__}: {e}")

    def run_eval():
        nonlocal best_chrf, stale_evals
        if not rows:
            return False
        st.eval()
        score, eos, empty, lr_ratio = evaluate.chrf(
            st, mimi, sp, rows, a.eval_batch, to_teacher, return_stats=True,
            temp=getattr(a, "eval_temp", 0.5), top_k=getattr(a, "eval_top_k", 100),
        )
        st.train()
        msg = f"step {step} eval FLEURS({len(rows)}): chrF {score:.2f} | eos {eos:.0%} | empty {empty} | len_ratio {lr_ratio:.2f}"
        if score > best_chrf + 0.05 and lr_ratio <= 1.8:
            best_chrf = score
            stale_evals = 0
            if step > 0:
                save(os.path.join(a.out, "student_grpo_best.pt"))
            msg += " [BEST]"
        else:
            stale_evals += 1
            if early_stop > 0:
                msg += f" [stale {stale_evals}/{early_stop}]"
        tqdm.write(msg)
        return early_stop > 0 and stale_evals >= early_stop

    st.train()
    t0 = time.time()
    pbar = tqdm(total=a.steps if a.steps < 10**9 else None, initial=step, desc="grpo", mininterval=2.0)
    try:
        while step < a.steps and time.time() - t0 < a.hours * 3600:
            utts = [next(utt_it) for _ in range(a.batch)]
            refs = [x["text_vi"] for x in utts]
            src_batch, src_lens = build_source_batch(utts, sil_codes, tail_frames=a.tail_frames, max_src_frames=a.max_src_frames)
            src_eos_pos = src_lens.repeat_interleave(a.group_size)
            made, src_g = rollout_group(st, src_batch, sil_codes, a.group_size, a.temp, a.top_k)
            n = made.shape[-1]
            if n < 2:
                continue
            codes_st = torch.cat([made, src_g[:, :, :n]], 1)  # [B*G, 17, n]
            adv_q, adv_e, r_mean, c_mean, eos_rate = score_rollouts(
                made.cpu(), refs, table, sp, a.group_size, a.eos_bonus, a.len_pen,
                src_eos_pos=src_eos_pos, prefix_alpha=getattr(a, "prefix_alpha", 0.7),
            )
            if adv_q.abs().max().item() < 1e-6 and adv_e.abs().max().item() < 1e-6:
                continue
            t_idx = torch.arange(n, device=s_dev)[None, :]
            tail_mask = t_idx >= src_eos_pos.to(s_dev)[:, None]
            adv = torch.where(tail_mask, 0.5 * adv_q.to(s_dev)[:, None] + adv_e.to(s_dev)[:, None], adv_q.to(s_dev)[:, None])

            # Old log-probs & teacher KL targets under no_grad
            old_lp_chunks, pt_chunks, pa_chunks, pm_chunks, am_chunks = [], [], [], [], []
            with torch.no_grad():
                for i in range(0, codes_st.shape[0], a.micro_batch):
                    cb = codes_st[i:i + a.micro_batch]
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        o0 = st(cb)
                    pm = eos_policy_mask(cb[:, 0], o0.text_mask[:, 0])
                    lp0 = F.log_softmax(o0.text_logits[:, 0].float(), -1).gather(-1, cb[:, 0].unsqueeze(-1)).squeeze(-1)
                    old_lp_chunks.append(lp0)
                    pm_chunks.append(pm)
                    if teacher is not None:
                        t_dev = next(teacher.parameters()).device
                        ot = teacher(to_teacher_codes33(cb, to_teacher, t_dev), condition_tensors={})
                        am = o0.mask & ot.mask[:, :student.N_CB].to(s_dev)
                        pt = teacher_text_probs(ot.text_logits[:, 0][pm.to(t_dev)], table_t, a.other).to(s_dev)
                        pa = ot.logits[:, :student.N_CB][am.to(t_dev)].float().softmax(-1).to(s_dev)
                        del ot
                        pt_chunks.append(pt); pa_chunks.append(pa); am_chunks.append(am)

            # PPO-clip + KL anchor updates
            n_chunks = math.ceil(codes_st.shape[0] / a.micro_batch)
            for _ in range(a.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                pg_tot = kl_tot = 0.0
                for idx, i in enumerate(range(0, codes_st.shape[0], a.micro_batch)):
                    cb = codes_st[i:i + a.micro_batch]
                    ab = adv[i:i + a.micro_batch]
                    pm = pm_chunks[idx]
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        o = st(cb)
                    lp = F.log_softmax(o.text_logits[:, 0].float(), -1).gather(-1, cb[:, 0].unsqueeze(-1)).squeeze(-1)
                    ratio = torch.exp((lp - old_lp_chunks[idx]).clamp(-5.0, 5.0))
                    surr1 = ratio * ab
                    surr2 = torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps) * ab
                    pg_loss = -torch.min(surr1, surr2)[pm].mean() if pm.any() else lp.sum() * 0.0
                    kl_loss = lp.new_zeros(())
                    if teacher is not None and pm.any():
                        kl_t = F.kl_div(F.log_softmax(o.text_logits[:, 0][pm].float(), -1), pt_chunks[idx], reduction="batchmean")
                        am = am_chunks[idx]
                        kl_a = F.kl_div(F.log_softmax(o.logits[am].float(), -1), pa_chunks[idx], reduction="batchmean") if am.any() else lp.new_zeros(())
                        kl_loss = a.text_kl_weight * kl_t + kl_a
                    loss = (pg_loss + a.kl_coef * kl_loss) / n_chunks
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    pg_tot += pg_loss.item() / n_chunks
                    kl_tot += kl_loss.item() / n_chunks
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
                    opt.step()

            step += 1
            pbar.update(1)
            if step % a.log_every == 0:
                tqdm.write(f"step {step} r={r_mean:.3f} chrF={c_mean:.2f} eos={eos_rate:.0%} pg={pg_tot:.4f} kl={kl_tot:.4f}")
            if a.save_every and step % a.save_every == 0:
                save()
            if a.eval_every and step % a.eval_every == 0:
                if run_eval():
                    tqdm.write(f"early stopping at step {step} (no chrF improvement for {early_stop} evals)")
                    break
    finally:
        pbar.close()
    save()
    run_eval()
    return st


def check():
    import json, tempfile
    import distill
    torch.manual_seed(0)
    d = tempfile.mkdtemp()
    table = list(range(4)) + list(range(100, 300))
    distill.synthetic_shard(os.path.join(d, "cache", "train", "shard_0.pt"), table, n=8)
    json.dump({"teacher_ids": table}, open(os.path.join(d, "ids.json"), "w"))
    size = dict(dim=64, num_heads=4, num_layers=2, context=50)
    st = student.build(student.config(len(table), "parallel", **size))
    ckpt = os.path.join(d, "student.pt")
    student.save(ckpt, st, student.config(len(table), "parallel", **size), other=False, step=10, stage="s1")

    class FakeMimi:
        def encode(self, x):
            return torch.randint(0, 2048, (x.shape[0], student.N_CB, max(1, math.ceil(x.shape[-1] / 1920))))

    class FakeSP:
        def decode(self, ids):
            return "xin chào " + " ".join(str(i) for i in ids[:4])

    args = argparse.Namespace(
        resume=ckpt, cache=os.path.join(d, "cache"), teacher="tiny", ids=os.path.join(d, "ids.json"),
        mimi=None, tokenizer=None, fleurs=None, fleurs_n=0, out=os.path.join(d, "out"), backup_dir=None,
        student_device="cpu", teacher_device="cpu", dtype="fp32", other=False, lr=1e-5, seed=0,
        batch=2, group_size=2, micro_batch=2, ppo_epochs=2, clip_eps=0.2, kl_coef=0.05, text_kl_weight=3.0,
        tail_frames=8, max_src_frames=40, temp=0.8, top_k=50, eos_bonus=0.1, len_pen=0.15,
        steps=2, hours=1.0, log_every=1, save_every=0, eval_every=0, eval_batch=2,
        teacher_model=distill.tiny_teacher(), sp_model=FakeSP(), mimi_model=FakeMimi(),
    )
    st_out = train(args)
    assert os.path.exists(os.path.join(d, "out", "student_grpo.pt"))
    assert isinstance(st_out, student.ParallelLM)
    print("grpo check ok")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    t = sub.add_parser("train")
    t.add_argument("--resume", required=True); t.add_argument("--cache", required=True)
    t.add_argument("--ids", required=True); t.add_argument("--out", default="out_grpo")
    t.add_argument("--teacher"); t.add_argument("--mimi", required=True); t.add_argument("--tokenizer", required=True)
    t.add_argument("--fleurs"); t.add_argument("--fleurs-n", type=int, default=64)
    t.add_argument("--backup-dir"); t.add_argument("--other", action="store_true")
    t.add_argument("--student-device", default="cuda:0")
    t.add_argument("--teacher-device", default="cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    t.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    t.add_argument("--lr", type=float, default=1e-5); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--batch", type=int, default=4, help="utterances per rollout step")
    t.add_argument("--group-size", type=int, default=4, help="G rollouts per utterance")
    t.add_argument("--micro-batch", type=int, default=4, help="PPO/KL micro-batch size")
    t.add_argument("--ppo-epochs", type=int, default=2); t.add_argument("--clip-eps", type=float, default=0.2)
    t.add_argument("--kl-coef", type=float, default=0.05); t.add_argument("--text-kl-weight", type=float, default=3.0)
    t.add_argument("--tail-frames", type=int, default=40); t.add_argument("--max-src-frames", type=int, default=250)
    t.add_argument("--temp", type=float, default=0.8); t.add_argument("--top-k", type=int, default=250)
    t.add_argument("--eval-temp", type=float, default=0.5); t.add_argument("--eval-top-k", type=int, default=100)
    t.add_argument("--eos-bonus", type=float, default=0.05); t.add_argument("--len-pen", type=float, default=0.25)
    t.add_argument("--prefix-alpha", type=float, default=0.7, help="Hibiki-Zero process reward: (1-a)*mid + a*full")
    t.add_argument("--steps", type=int, default=1000); t.add_argument("--hours", type=float, default=10.5)
    t.add_argument("--log-every", type=int, default=5); t.add_argument("--save-every", type=int, default=100)
    t.add_argument("--eval-every", type=int, default=100); t.add_argument("--eval-batch", type=int, default=8)
    t.add_argument("--early-stop", type=int, default=0, help="stop after N evals without FLEURS chrF gain (0=off)")
    a = p.parse_args()
    check() if a.cmd == "check" else train(a)


if __name__ == "__main__":
    main()
