"""Free-running EN->VI eval: chrF of the Vietnamese text on FLEURS-en (G0 teacher, G2/G3 student).

Protocol as huybik's training/finetune/generation.py: source padded with tail_s of silence, Mimi codes,
the frame after the source's end set to 2048 on every codebook (source EOS), max_delay silent warm-up
frames, then one LMGen step a frame until every row emits text EOS. Sampling: temp 0.8, top-k 250
(the teacher's lm_gen_config).

  python evaluate.py --teacher W/release/twoway_grpo1400 --manifest data/fleurs/en_vi_test.jsonl --n 200
  python evaluate.py --student out/student.pt --ids text_ids.json --mimi M --tokenizer T --manifest ...
Manifest rows (scripts/data/fleurs_testset.py): {id, audio (relative to the manifest's folder), duration_s, vi_text}.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from moshi.models import loaders
from tqdm import tqdm

from student import N_CB, make_gen, resolve_dtype, setup_cuda

SR, FPS, SRC_EOS, TEXT_EOS, PAD = 24000, 12.5, 2048, 2, 3


def resolve_audio(root, rel):
    parts = rel.replace("\\", "/").split("/")
    tails = [os.path.join(*parts[i:]) for i in range(len(parts))]
    for base in (root, os.getcwd(), os.path.dirname(os.path.dirname(root))):
        for t in tails:
            p = os.path.join(base, t)
            if os.path.exists(p):
                return p
    return os.path.join(root, rel)


def read_rows(manifest, n):
    root = os.path.dirname(os.path.abspath(manifest))
    rows = [json.loads(line) for line in open(manifest, encoding="utf-8")][:n]
    return [r | {"path": resolve_audio(root, r["audio"])} for r in rows]


def load_wav(path, target_rms=0.08):
    import torchaudio
    wav, sr = torchaudio.load(path)
    wav = torchaudio.functional.resample(wav.mean(0, keepdim=True), sr, SR)
    rms = wav.pow(2).mean().sqrt().item()
    if rms > 1e-5:  # FLEURS-en female wavs sit at ~-60 dBFS (peak < 0.01); Mimi needs normal speech level
        wav = (wav * (target_rms / rms)).clamp(-1.0, 1.0)
    return wav


def conditions(lm):
    return None if lm.fuser is None else {}  # the teacher's config has an empty fuser


@torch.no_grad()
def translate(lm, mimi, wavs, to_teacher=None, tail_s=20.0, temp=0.8, top_k=250):
    """Text token ids (teacher ids) per row, cut at text EOS; and whether each row reached EOS."""
    dev = next(lm.parameters()).device
    durations = [w.shape[-1] / SR for w in wavs]
    length = int((max(durations) + tail_s) * SR)
    batch = torch.zeros(len(wavs), 1, length)
    for i, w in enumerate(wavs):
        batch[i, :, :w.shape[-1]] = w
    codes = torch.cat([mimi.encode(c.to(dev)) for c in batch.split(4)])
    for i, d in enumerate(durations):
        codes[i, :, min(math.ceil(d * FPS), codes.shape[-1] - 1)] = SRC_EOS
    gen = make_gen(lm, use_sampling=(temp > 0), temp=max(temp, 1e-6), temp_text=max(temp, 1e-6),
                   top_k=top_k, top_k_text=top_k, condition_tensors=conditions(lm))
    warm = mimi.encode(torch.zeros(len(wavs), 1, int(SR / FPS) * gen.max_delay, device=dev))
    text, done = [], torch.zeros(len(wavs), dtype=torch.bool, device=dev)
    with gen.streaming(len(wavs)):
        for t in range(warm.shape[-1]):
            gen.step(warm[:, :, t:t + 1])
        for t in range(codes.shape[-1]):
            out = gen.step(codes[:, :, t:t + 1])
            if out is None:
                continue
            tok = out[:, 0, 0]
            if to_teacher is not None:
                tok = to_teacher[tok]
            text.append(tok)
            done |= tok == TEXT_EOS
            if done.all():
                break
    rows = []
    for seq in torch.stack(text, 1).tolist():
        seq = seq[:seq.index(TEXT_EOS)] if TEXT_EOS in seq else seq
        rows.append([i for i in seq if i > PAD])
    return rows, done.tolist()


def chrf(lm, mimi, sp, rows, batch, to_teacher=None, out_path=None, return_stats=False, temp=0.8, top_k=250):
    import sacrebleu
    preds, eos = [], []
    for i in tqdm(range(0, len(rows), batch), desc="eval", mininterval=2.0):
        part = rows[i:i + batch]
        ids, found = translate(lm, mimi, [load_wav(r["path"]) for r in part], to_teacher, temp=temp, top_k=top_k)
        preds += [sp.decode(x) for x in ids]
        eos += found
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r, p, e in zip(rows, preds, eos):
                f.write(json.dumps({"id": r["id"], "ref": r["vi_text"], "pred": p, "eos": e}, ensure_ascii=False) + "\n")
    score = sacrebleu.corpus_chrf(preds, [[r["vi_text"] for r in rows]]).score
    eos_rate = sum(eos) / len(eos)
    if return_stats:
        empty = sum(1 for p in preds if not p.strip())
        avg_len_ratio = sum(len(p) / max(len(r["vi_text"]), 1) for p, r in zip(preds, rows)) / max(len(rows), 1)
        return score, eos_rate, empty, avg_len_ratio
    return score, eos_rate


@torch.no_grad()
def ablation(lm, shard_path, lut=None, batch=8, n=64, seed=0):
    """Source Ablation: compare teacher-forced text CE with real EN audio vs randomized EN audio codes."""
    from distill import pad, student_codes
    dev = next(lm.parameters()).device
    s = torch.load(shard_path, weights_only=True)["samples"][:n]
    g = torch.Generator().manual_seed(seed)
    ce_all_sum = w_real_sum = w_rand_sum = 0.0
    n_all = n_word = 0
    for i in tqdm(range(0, len(s), batch), desc="ablation", mininterval=2.0):
        raw = pad([x["codes"] for x in s[i:i + batch]])
        c = student_codes(raw, lut) if lut is not None else raw
        en_slice = slice(1 + N_CB, 1 + 2 * N_CB) if c.shape[1] == 1 + 2 * N_CB else slice(17, 33)
        c_rand = c.clone()
        en = c_rand[:, en_slice]
        valid = (en >= 0) & (en < SRC_EOS)
        en[valid] = torch.randint(0, SRC_EOS, (int(valid.sum().item()),), generator=g, dtype=en.dtype)
        cond = conditions(lm)
        o_real = lm(c.to(dev), condition_tensors=cond)
        o_rand = lm(c_rand.to(dev), condition_tensors=cond)
        tm = o_real.text_mask[:, 0]
        tgt = c[:, 0].to(dev)[tm]
        ce_real = F.cross_entropy(o_real.text_logits[:, 0][tm].float(), tgt, reduction="none")
        ce_rand = F.cross_entropy(o_rand.text_logits[:, 0][tm].float(), tgt, reduction="none")
        wm = tgt != PAD
        ce_all_sum += ce_real.sum().item()
        n_all += tgt.numel()
        w_real_sum += ce_real[wm].sum().item()
        w_rand_sum += ce_rand[wm].sum().item()
        n_word += int(wm.sum().item())
    ce_all = ce_all_sum / max(n_all, 1)
    w_real = w_real_sum / max(n_word, 1)
    w_rand = w_rand_sum / max(n_word, 1)
    return ce_all, w_real, w_rand, w_rand - w_real


def load_mimi(path, lm, device):
    return loaders.get_mimi(path, device=device, num_codebooks=lm.num_audio_codebooks - lm.dep_q).eval()


def to_teacher_ids(table, other, device):
    return torch.tensor(table + [-1] * int(other), device=device)  # "other" bucket -> dropped from the text


def main():
    import sentencepiece as spm
    p = argparse.ArgumentParser()
    p.add_argument("--teacher"); p.add_argument("--student"); p.add_argument("--ids")
    p.add_argument("--mimi"); p.add_argument("--tokenizer")
    p.add_argument("--manifest"); p.add_argument("--n", type=int, default=200)
    p.add_argument("--ablation-shard", help="validation shard .pt for Source Ablation (Delta_EN)")
    p.add_argument("--ablation-n", type=int, default=64); p.add_argument("--ablation-seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=8); p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--temp", type=float, default=0.8, help="sampling temperature (0 = greedy)")
    p.add_argument("--top-k", type=int, default=250)
    p.add_argument("--out", default="preds.jsonl")
    a = p.parse_args()
    if not (a.manifest or a.ablation_shard):
        p.error("provide --manifest and/or --ablation-shard")
    setup_cuda()
    dt = resolve_dtype(a.dtype, a.device)
    to_teacher = lut = None
    if a.teacher:
        from teacher import load_teacher
        lm = load_teacher(a.teacher, a.device, dtype=dt)
        a.mimi = a.mimi or os.path.join(a.teacher, "mimi-pytorch-e351c8d8@125.safetensors")
        a.tokenizer = a.tokenizer or os.path.join(a.teacher, "tokenizer_spm_48k_multi6_2_vi6k.model")
    else:
        import student
        from distill import make_lut
        lm, ck = student.load(a.student, a.device, dtype=dt)
        table = student.text_table(a.ids)[0]
        to_teacher = to_teacher_ids(table, ck.get("other", False), a.device)
        lut = make_lut(table)
    lm.eval()
    if a.manifest:
        rows = read_rows(a.manifest, a.n)
        score, eos, empty, len_ratio = chrf(
            lm, load_mimi(a.mimi, lm, a.device), spm.SentencePieceProcessor(model_file=a.tokenizer),
            rows, a.batch, to_teacher, a.out, return_stats=True, temp=a.temp, top_k=a.top_k)
        print(f"chrF {score:.2f}, text EOS reached {eos:.0%}, empty {empty}/{len(rows)}, "
              f"avg_len_ratio {len_ratio:.2f}, predictions -> {a.out}")
    if a.ablation_shard:
        ce_all, w_real, w_rand, delta_en = ablation(lm, a.ablation_shard, lut, a.batch, a.ablation_n, a.ablation_seed)
        print(f"ablation (n={a.ablation_n}): CE_all = {ce_all:.4f} | Word_Real = {w_real:.4f} | "
              f"Word_Rand = {w_rand:.4f} | Delta_EN = {delta_en:+.4f}")


if __name__ == "__main__":
    main()
