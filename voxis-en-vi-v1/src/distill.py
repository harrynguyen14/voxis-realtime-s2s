"""S1 KL distillation teacher -> student, S2 QAT W8 (docs/S2S_STUDENT_LM.md §3, gates §4).

The teacher needs all 33 rows, so this reads the ORIGINAL cache shards and cuts the student's 17 rows on
the fly (cache.KEEP + the text id table). Supports both single-GPU Colab Pro (A100/L4/G4, auto bf16 + TF32)
and dual-GPU Kaggle (2xT4, fp16 + GradScaler). Loss = text_weight * KL(text) + KL(8 target codebooks) + src_weight * CE(en_cb1).

  python distill.py train --cache /content/cache --teacher /content/teacher --ids text_ids.json --out /content/out \
      --backup-dir /content/drive/MyDrive/AI_Project/runs/par1536 --dtype auto --grad-accum 1 \
      --tokenizer T --mimi M --fleurs data/fleurs/en_vi_test.jsonl           # S1 on Colab Pro (L4/A100)
  python distill.py train ... --overfit 32 --steps 400 --eval-every 100      # G1: 32 samples of one shard
  python distill.py train ... --ce-frac 0.5                                  # §3 switch rule (teacher < 2000 fr/s)
  python distill.py train ... --resume out/student.pt --qat --lr 1e-5 --export   # S2
  python distill.py train ... --audio-heads parallel                         # docs §5b, new model (or --resume a
                                                                             # prune.py --audio-heads parallel output)
  python distill.py check                                                    # CPU self-check, no downloads
Without --teacher it trains on CE against the cache labels; then --cache may also be the 17-row int16 cut
(cache.py cut), whose text row is already in student ids.
"""
import argparse
import math
import os
import queue
import random
import shutil
import threading
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

import student
from cache import KEEP, shards as list_shards

N_TEXT = 48000


def make_lut(table):
    lut = torch.full((N_TEXT,), -1, dtype=torch.long)
    lut[torch.tensor(table)] = torch.arange(len(table))
    return lut


def student_codes(codes33, lut):
    if codes33.shape[1] == len(KEEP):  # cache.py cut: already the student's rows and text ids
        return codes33.clone()
    c = codes33[:, KEEP].clone()
    t = c[:, 0]
    m = t >= 0  # -1 padding stays -1
    t[m] = lut[t[m]]
    return c


def samples(paths, rng, overfit=0):
    while True:
        paths = list(paths)
        if not overfit:
            rng.shuffle(paths)
        for p in paths:
            s = [x["codes"] for x in torch.load(p, weights_only=True)["samples"]]
            if overfit:
                s = s[:overfit]
            else:
                rng.shuffle(s)
            yield from s


def pad(codes):
    out = torch.full((len(codes), codes[0].shape[0], max(c.shape[1] for c in codes)), -1, dtype=torch.long)
    for i, c in enumerate(codes):
        out[i, :, :c.shape[1]] = c
    return out


def pack_batches(items, batch, key, max_frames=0):
    """Split length-sorted items into batches of <= `batch` items and <= `max_frames` padded frames."""
    groups, cur = [], []
    for x in items:
        if cur and (len(cur) == batch or (max_frames and (len(cur) + 1) * key(x) > max_frames)):
            groups.append(cur)
            cur = []
        cur.append(x)
    if cur:
        groups.append(cur)
    return groups


def batches(it, batch, rng=None, bucket=32, max_frames=0):
    """Length-bucketed batches (sorted to cut -1 padding, then batch order shuffled)."""
    while True:
        if rng is None or bucket <= 1:
            yield pad([next(it) for _ in range(batch)])
            continue
        pool = [next(it) for _ in range(batch * bucket)]
        pool.sort(key=lambda c: c.shape[1])
        groups = pack_batches(pool, batch, lambda c: c.shape[1], max_frames)
        rng.shuffle(groups)
        for g in groups:
            yield pad(g)


class PrefetchIter:
    """Background shard/batch prefetcher with optional CUDA pinned memory (avoids GPU stalls on shard I/O)."""

    def __init__(self, it, maxsize=4, pin=False):
        self._q = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._err = None
        self._t = threading.Thread(target=self._run, args=(it, pin), daemon=True)
        self._t.start()

    def _run(self, it, pin):
        try:
            while not self._stop.is_set():
                x = next(it)
                if pin:
                    x = x.pin_memory()
                while not self._stop.is_set():
                    try:
                        self._q.put(x, timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except StopIteration:
            pass
        except BaseException as e:
            self._err = e
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    pass

    def __next__(self):
        if self._err is not None:
            raise self._err
        x = self._q.get()
        if self._err is not None:
            raise self._err
        if x is None:
            raise StopIteration
        return x

    def close(self):
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._t.join(timeout=2.0)


def teacher_text_probs(logits, table, other):
    p = logits.float().softmax(-1)
    q = p[:, table]
    if other:  # G0 found > 2% outside the table: one bucket takes it, no renormalising
        return torch.cat([q, (1 - q.sum(-1, keepdim=True)).clamp(min=0)], -1)
    return q / q.sum(-1, keepdim=True)


def _src_loss(src_head, h_box, c17, ref):
    if src_head is None:
        return ref.new_zeros((), dtype=torch.float32)
    en_cb1 = c17[:, 1 + student.N_CB]  # English semantic stream (delay 0, shifted right by 1 inside LMModel)
    sm = (en_cb1 >= 0) & (en_cb1 < 2048)
    if not sm.any():
        return ref.new_zeros((), dtype=torch.float32)
    return F.cross_entropy(src_head(h_box[0][sm].float()), en_cb1[sm])


def _mtp_loss(mtp_heads, h_box, c17, ref, horizon=2):
    """Multi-Token Prediction (t+2 ahead) for text + semantic cb1; discarded at inference (0 ms cost)."""
    if mtp_heads is None or c17.shape[2] <= horizon:
        return ref.new_zeros((), dtype=torch.float32)
    h = h_box[0][:, :-horizon].float()
    tgt_t = c17[:, 0, horizon:]
    tgt_a = c17[:, 1, horizon:]
    tm = tgt_t >= 0
    am = (tgt_a >= 0) & (tgt_a < 2048)
    mtp_t, mtp_a = mtp_heads
    lt = F.cross_entropy(mtp_t(h[tm]), tgt_t[tm]) if tm.any() else ref.new_zeros((), dtype=torch.float32)
    la = F.cross_entropy(mtp_a(h[am]), tgt_a[am]) if am.any() else ref.new_zeros((), dtype=torch.float32)
    return 0.5 * (lt + la)


def corrupt_target_inputs(c17, p, text_card):
    """Corrupt student's own Vietnamese target history (text + 8 audio codebooks) to break exposure bias.

    Keeps -1 padding intact (so LMModel masks stay identical) and leaves the English source stream clean.
    """
    c_in = c17.clone()
    if p <= 0:
        return c_in
    # Text stream: replace valid positions (>= 0) with PAD (3) or a random text token in [4, text_card)
    tm = c_in[:, 0] >= 0
    drop_t = tm & (torch.rand_like(c_in[:, 0], dtype=torch.float32) < p)
    if drop_t.any():
        rand_t = torch.randint(4, max(5, text_card), c_in[:, 0].shape, device=c_in.device, dtype=c_in.dtype)
        use_pad = torch.rand_like(c_in[:, 0], dtype=torch.float32) < 0.5
        c_in[:, 0] = torch.where(drop_t, torch.where(use_pad, c_in.new_full((), 3), rand_t), c_in[:, 0])
    # 8 Vietnamese target audio codebooks: replace valid positions in [0, 2048) with random codes
    aud = c_in[:, 1:1 + student.N_CB]
    am = (aud >= 0) & (aud < 2048)
    drop_a = am & (torch.rand_like(aud, dtype=torch.float32) < p)
    if drop_a.any():
        rand_a = torch.randint(0, 2048, aud.shape, device=c_in.device, dtype=c_in.dtype)
        c_in[:, 1:1 + student.N_CB] = torch.where(drop_a, rand_a, aud)
    return c_in


def _audio_loss(s_logits, target, am, cb1_weight=1.0, is_kl=False):
    if is_kl:
        if cb1_weight == 1.0:
            return F.kl_div(s_logits.log_softmax(-1), target, reduction="batchmean")
        kl_pos = F.kl_div(s_logits.log_softmax(-1), target, reduction="none").sum(-1)
    else:
        if cb1_weight == 1.0:
            return F.cross_entropy(s_logits, target)
        kl_pos = F.cross_entropy(s_logits, target, reduction="none")
    aw = torch.ones_like(am, dtype=torch.float32)
    aw[:, 0] = float(cb1_weight)
    w = aw[am]
    return (kl_pos * w).sum() / w.sum().clamp(min=1.0)


def losses(st, teacher, codes33, lut, table_t, other, use_teacher, word_weight=1.0, src_head=None, amp_dtype=None, corrupt_tgt=0.0, cb1_weight=1.0, mtp_heads=None):
    s_dev = next(st.parameters()).device
    dt = amp_dtype or student.resolve_dtype("auto", s_dev)
    use_amp = s_dev.type == "cuda" and dt in (torch.float16, torch.bfloat16)
    c17 = student_codes(codes33, lut).to(s_dev, non_blocking=True)
    c_in = corrupt_target_inputs(c17, corrupt_tgt, st.text_card) if corrupt_tgt > 0 else c17
    if use_teacher:
        assert codes33.shape[1] == 33, "the teacher needs the original 33-row shards, not the cut"
        t_dev = next(teacher.parameters()).device
        c33_t = codes33.to(t_dev, non_blocking=True)
    h_box = []
    hook = st.out_norm.register_forward_hook(lambda m, i, o: h_box.append(o)) if (src_head is not None or mtp_heads is not None) else None
    try:
        with torch.autocast("cuda", dtype=dt, enabled=use_amp):
            o = st(c_in)  # launches async on cuda:0 before teacher on cuda:1 (no boolean-mask sync in between)
    finally:
        if hook is not None:
            hook.remove()
    if not use_teacher:
        tm, am = o.text_mask[:, 0], o.mask
        ce_pos = F.cross_entropy(o.text_logits[:, 0][tm].float(), c17[:, 0][tm], reduction="none")
        if word_weight != 1.0:
            w = torch.where(c17[:, 0][tm] != 3, float(word_weight), 1.0)
            lt = (ce_pos * w).sum() / w.sum().clamp(min=1.0)
        else:
            lt = ce_pos.mean()
        return lt, _audio_loss(o.logits[am].float(), c17[:, 1:1 + student.N_CB][am], am, cb1_weight, is_kl=False), _src_loss(src_head, h_box, c17, o.text_logits) + _mtp_loss(mtp_heads, h_box, c17, o.text_logits)
    with torch.no_grad():
        ot = teacher(c33_t, condition_tensors={})
        # both sides are undelayed to (codebook, audio frame); with the parallel student's staircase delays the
        # valid frames differ at the end of the sequence, so KL only where both are valid
        tm, am = o.text_mask[:, 0], o.mask & ot.mask[:, :student.N_CB].to(s_dev)
        p_text = teacher_text_probs(ot.text_logits[:, 0][tm.to(t_dev)], table_t, other).to(s_dev)
        p_audio = ot.logits[:, :student.N_CB][am.to(t_dev)].float().softmax(-1).to(s_dev)
        del ot  # free teacher logits before student backward (important on 1-GPU L4 24GB)
    s_text, s_audio = o.text_logits[:, 0][tm].float(), o.logits[am].float()
    if word_weight != 1.0:
        kl_pos = F.kl_div(s_text.log_softmax(-1), p_text, reduction="none").sum(-1)
        w = torch.where(c17[:, 0][tm] != 3, float(word_weight), 1.0)
        lt = (kl_pos * w).sum() / w.sum().clamp(min=1.0)
    else:
        lt = F.kl_div(s_text.log_softmax(-1), p_text, reduction="batchmean")
    return lt, _audio_loss(s_audio, p_audio, am, cb1_weight, is_kl=True), _src_loss(src_head, h_box, c17, o.text_logits) + _mtp_loss(mtp_heads, h_box, c17, o.text_logits)


@torch.no_grad()
def validate(st, teacher, val_path, lut, table_t, other, batch, n, sp=None, table=None, max_frames=0, amp_dtype=None):
    st.eval()
    s_dev = next(st.parameters()).device
    dt = amp_dtype or student.resolve_dtype("auto", s_dev)
    use_amp = s_dev.type == "cuda" and dt in (torch.float16, torch.bfloat16)
    s = torch.load(val_path, weights_only=True)["samples"][:n]
    first = s[0]
    ordered = sorted(s, key=lambda x: x["codes"].shape[1]) if max_frames else s
    groups = pack_batches(ordered, batch, lambda x: x["codes"].shape[1], max_frames)
    lt = la = 0.0
    for g in tqdm(groups, desc="val", leave=False, mininterval=2.0):
        a, b, _ = losses(st, teacher, pad([x["codes"] for x in g]), lut, table_t, other, teacher is not None, amp_dtype=dt)
        lt, la = lt + a.item() * len(g), la + b.item() * len(g)
    if sp is not None:  # G1 "reads back the right sentence": teacher-forced argmax of the first sample
        c17 = student_codes(pad([first["codes"]]), lut).to(s_dev)
        with torch.autocast("cuda", dtype=dt, enabled=use_amp):
            ids = st(c17).text_logits[0, 0].argmax(-1).tolist()[:first["vi_frames"]]
        tqdm.write(f"  argmax: {sp.decode([table[i] for i in ids if 3 < i < len(table)])}\n  ref:    {first['text_vi']}")
    st.train()
    return lt / len(s), la / len(s)


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


def train(a):
    student.setup_cuda()
    s_dev = torch.device(a.student_device)
    amp_dtype = student.resolve_dtype(getattr(a, "dtype", "auto"), s_dev)
    use_scaler = s_dev.type == "cuda" and amp_dtype == torch.float16
    grad_accum = getattr(a, "grad_accum", 1)
    assert grad_accum >= 1, "--grad-accum must be >= 1"
    prefetch = getattr(a, "prefetch", 4)
    backup_dir = getattr(a, "backup_dir", None)
    reset_sched = getattr(a, "reset_sched", False)
    table, V = student.text_table(a.ids, a.other)
    lut, table_t = make_lut(table), None
    use_bridge = getattr(a, "dcmd_bridge", False)
    use_mixer = getattr(a, "codebook_mixer", False)
    upgraded_bridge = False
    if a.resume:
        st, ck = student.load(a.resume, s_dev, dcmd_bridge=use_bridge, codebook_mixer=use_mixer)
        cfg = ck["config"]
        upgraded_bridge = (use_bridge and "bridge_proj.0.weight" not in ck["state"]) or (
            use_mixer and "mixer_layer.self_attn.in_proj_weight" not in ck["state"]
        )
        assert ck.get("other", False) == a.other, "--other must match the checkpoint"
    else:
        cfg, ck = student.config(V, a.audio_heads, dcmd_bridge=use_bridge, codebook_mixer=use_mixer, **a.size), {}
        st = student.build(cfg, s_dev)
    stage = "qat" if a.qat else "s1"
    if a.qat:
        import qat
        qat.apply_w8a8_qat(st, keep=lambda name: name == "text_linear", quant_act=False)  # w8a16
    teacher = None
    if a.teacher:
        from teacher import load_teacher
        teacher = getattr(a, "teacher_model", None) or load_teacher(a.teacher, a.teacher_device, dtype=amp_dtype)
        table_t = torch.tensor(table, device=next(teacher.parameters()).device)
    word_weight = getattr(a, "word_weight", 1.0)
    cb1_weight = getattr(a, "cb1_weight", 1.0)
    src_weight = getattr(a, "src_weight", 0.0)
    mtp_weight = getattr(a, "mtp_weight", 0.0)
    corrupt_tgt = getattr(a, "corrupt_tgt", 0.0)
    src_head = torch.nn.Linear(cfg["dim"], 2048, bias=False, device=s_dev) if src_weight > 0 else None
    mtp_heads = (
        torch.nn.ModuleList([
            torch.nn.Linear(cfg["dim"], V, bias=False, device=s_dev),
            torch.nn.Linear(cfg["dim"], 2048, bias=False, device=s_dev),
        ]) if mtp_weight > 0 else None
    )
    if src_head is not None and "src_head" in ck:
        src_head.load_state_dict(ck["src_head"])
    if mtp_heads is not None and "mtp_heads" in ck:
        mtp_heads.load_state_dict(ck["mtp_heads"])
    params = (
        list(st.parameters())
        + (list(src_head.parameters()) if src_head is not None else [])
        + (list(mtp_heads.parameters()) if mtp_heads is not None else [])
    )
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, a.total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = 0
    if ck.get("stage") == stage:  # same stage: continue its optimizer; a new stage starts fresh
        if ("src_head" in ck) == (src_head is not None) and ("mtp_heads" in ck) == (mtp_heads is not None) and not upgraded_bridge:
            opt.load_state_dict(ck["opt"])
            if not reset_sched:
                sched.load_state_dict(ck["sched"])
            if use_scaler and ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
        else:
            tqdm.write("warning: architecture/head changed on resume, starting fresh optimizer state")
        step = ck["step"]
    all_shards = list_shards(a.cache)
    train_paths = [p for p in all_shards if "validation" not in p] or all_shards
    val_path = next((p for p in all_shards if "validation" in p), all_shards[0])
    if a.overfit:  # G1: the same samples train and validate
        train_paths = [train_paths[0]]
        val_path = train_paths[0]
    rng = random.Random(a.seed + step)  # ponytail: a resume reshuffles instead of finding its data position
    max_frames = getattr(a, "max_frames", 0)
    bucket = getattr(a, "bucket", 32)
    raw_it = batches(samples(train_paths, rng, a.overfit), a.batch, None if a.overfit else rng, bucket, max_frames)
    prefetcher = PrefetchIter(raw_it, maxsize=prefetch, pin=(s_dev.type == "cuda")) if (prefetch > 0 and not a.overfit) else None
    it = prefetcher if prefetcher is not None else raw_it
    sp = mimi = rows = None
    if a.tokenizer:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    if a.fleurs:
        import evaluate
        mimi = evaluate.load_mimi(a.mimi, st, "cpu" if s_dev.type == "cuda" else s_dev)
        rows = evaluate.read_rows(a.fleurs, a.fleurs_n)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "student.pt" if stage == "s1" else "student_qat.pt")
    if s_dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(s_dev)
        gpu_gb = torch.cuda.get_device_properties(s_dev).total_memory / 1024**3
        tqdm.write(f"run: {gpu_name} ({gpu_gb:.1f}GB) | dtype={str(amp_dtype).split('.')[-1]} | "
                   f"step={step} | batch={a.batch} max_frames={max_frames} grad_accum={grad_accum} corrupt_tgt={corrupt_tgt} | "
                   f"teacher_dev={a.teacher_device if teacher is not None else 'none'} | backup={backup_dir or 'none'}")

    best_val = ck.get("best_val", float("inf")) if a.resume else float("inf")
    stale_evals = 0
    early_stop = getattr(a, "early_stop", 0)

    def save(save_path=None):
        target = save_path or path
        extra = dict(other=a.other, opt=opt.state_dict(), sched=sched.state_dict(),
                     scaler=scaler.state_dict(), step=step, stage=stage, best_val=best_val)
        if src_head is not None:
            extra["src_head"] = src_head.state_dict()
        if mtp_heads is not None:
            extra["mtp_heads"] = mtp_heads.state_dict()
        student.save(target, st, cfg, **extra)
        if backup_dir:
            try:
                os.makedirs(backup_dir, exist_ok=True)
                dst = os.path.join(backup_dir, os.path.basename(target))
                tmp = dst + ".tmp"
                shutil.copy2(target, tmp)
                os.replace(tmp, dst)
            except Exception as e:  # Drive FUSE hiccup must not kill training
                tqdm.write(f"backup copy failed: {type(e).__name__}: {e}")
        if a.push_repo and save_path is None:
            try:
                from huggingface_hub import HfApi
                api = HfApi()
                api.create_repo(a.push_repo, private=True, exist_ok=True)
                api.upload_file(path_or_fileobj=target, path_in_repo=os.path.basename(target), repo_id=a.push_repo)
            except Exception as e:  # a failed upload must not stop training; the local file is there
                tqdm.write(f"push failed: {type(e).__name__}: {e}")

    def evaluation():
        nonlocal best_val, stale_evals
        if s_dev.type == "cuda":
            torch.cuda.empty_cache()
        lt, la = validate(st, teacher, val_path, lut, table_t, a.other, a.batch, a.val_n, sp, table, max_frames, amp_dtype)
        msg = f"step {step} val text {lt:.4f} audio {la:.4f}"
        if rows:
            import evaluate
            if s_dev.type == "cuda":
                torch.cuda.empty_cache()
            mimi.to(s_dev)
            eval_batch = min(4, max(1, a.batch)) if (s_dev.type == "cuda" and torch.cuda.get_device_properties(s_dev).total_memory < 30 * 1024**3) else 8
            st.eval()
            score, eos = evaluate.chrf(st, mimi, sp, rows, eval_batch, evaluate.to_teacher_ids(table, a.other, s_dev))
            st.train()
            if s_dev.type == "cuda":
                mimi.cpu()
                torch.cuda.empty_cache()
            msg += f" chrF {score:.2f} eos {eos:.0%}"
        if lt < best_val - 1e-4:
            best_val = lt
            stale_evals = 0
            if step > 0:
                best_name = "student_best.pt" if stage == "s1" else "student_qat_best.pt"
                save(os.path.join(a.out, best_name))
            msg += " [BEST]"
        else:
            stale_evals += 1
            if early_stop > 0:
                msg += f" [stale {stale_evals}/{early_stop}]"
        tqdm.write(msg)
        return early_stop > 0 and stale_evals >= early_stop

    st.train()
    if s_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(s_dev)
    t0, frames, tl = time.time(), 0, time.time()
    pbar = tqdm(total=a.steps if a.steps < 10**9 else None, initial=step, desc=stage, mininterval=2.0)
    try:
        while step < a.steps and time.time() - t0 < a.hours * 3600:
            opt.zero_grad(set_to_none=True)
            lt_sum = la_sum = ls_sum = 0.0
            n_kl = 0
            for _ in range(grad_accum):
                codes = next(it)
                use_teacher = teacher is not None and rng.random() >= a.ce_frac
                lt, la, ls = losses(st, teacher, codes, lut, table_t, a.other, use_teacher, word_weight, src_head, amp_dtype, corrupt_tgt, cb1_weight, mtp_heads)
                aux_w = max(src_weight, mtp_weight) if (src_weight > 0 or mtp_weight > 0) else 0.0
                loss = (a.text_weight * lt + la + aux_w * ls) / grad_accum
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                lt_sum += lt.item(); la_sum += la.item(); ls_sum += ls.item()
                n_kl += int(use_teacher)
                frames += codes.shape[0] * codes.shape[2]
            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scale_before = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if scaler.get_scale() >= scale_before:
                    sched.step()
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
            step += 1
            pbar.update(1)
            if step % a.log_every == 0:
                lt_v, la_v, ls_v = lt_sum / grad_accum, la_sum / grad_accum, ls_sum / grad_accum
                fps = frames / max(time.time() - tl, 1e-6)
                mode = "KL" if n_kl == grad_accum else ("CE" if n_kl == 0 else f"KL{n_kl}/{grad_accum}")
                pf = dict(text=f"{lt_v:.3f}", audio=f"{la_v:.3f}", fps=f"{fps:.0f}")
                src_s = f" src {ls_v:.4f}" if src_head is not None else ""
                if src_head is not None:
                    pf["src"] = f"{ls_v:.3f}"
                pbar.set_postfix(**pf)
                vram = f" {torch.cuda.max_memory_allocated(s_dev) / 1024**3:.1f}GB" if s_dev.type == "cuda" else ""
                tqdm.write(f"step {step} text {lt_v:.4f} audio {la_v:.4f}{src_s} {mode} "
                           f"lr {sched.get_last_lr()[0]:.2e} {fps:.0f} fr/s{vram}")
                frames, tl = 0, time.time()
            if a.save_every and step % a.save_every == 0:
                save()
            if a.eval_every and step % a.eval_every == 0:
                if evaluation():
                    tqdm.write(f"early stopping at step {step} (no val text improvement for {stale_evals} evals)")
                    break
    finally:
        pbar.close()
        if prefetcher is not None:
            prefetcher.close()
    save()
    if not (a.eval_every and step % a.eval_every == 0):
        evaluation()
    if a.export:
        import qat
        export_path = os.path.join(a.out, "student_int8.pt")
        torch.save(qat.export_int8(st), export_path)
        if backup_dir:
            try:
                os.makedirs(backup_dir, exist_ok=True)
                shutil.copy2(export_path, os.path.join(backup_dir, "student_int8.pt"))
            except Exception as e:
                tqdm.write(f"backup export failed: {type(e).__name__}: {e}")
    return st


def tiny_teacher(kv_repeat=1):
    from moshi.models import loaders
    kw = dict(kv_repeat=kv_repeat, depformer_kv_repeat=1, dim=64, text_card=N_TEXT, existing_text_padding_id=3, n_q=32, dep_q=16, card=2048, num_heads=4,
              num_layers=2, hidden_scale=4.125, causal=True, layer_scale=None, context=100, max_period=20000.0,
              gating="silu", norm="rms_norm_f32", positional_embedding="rope_concat", depformer_dim=32,
              depformer_num_heads=4, depformer_num_layers=1, depformer_dim_feedforward=None,
              depformer_multi_linear=True, depformer_norm="layer_norm", depformer_pos_emb="none",
              depformer_weights_per_step=True, depformer_weights_per_step_schedule=list(range(9)) + [8] * 7,
              delays=[0, 0] + [2] * 15 + [0] + [2] * 15, conditioners={},
              fuser={"cross_attention_pos_emb": False, "cross_attention_pos_emb_scale": 1, "sum": [], "prepend": [], "cross": []})
    return loaders.get_moshi_lm(None, lm_kwargs=kw, device="cpu", dtype=torch.float32).eval()


def synthetic_shard(path, table, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = []
    for i in range(n):
        en, vi = 30 + i, 40 + i
        T = max(en, vi) + 1
        c = torch.full((33, T), -1, dtype=torch.int32)
        c[0, :vi] = torch.tensor(table)[torch.randint(3, len(table), (vi,), generator=g)]
        c[0, vi] = 2
        c[1:17, :vi] = torch.randint(0, 2048, (16, vi), generator=g)
        c[17:, :en] = torch.randint(0, 2048, (16, en), generator=g)
        c[17:, en] = 2048
        s.append({"id": str(i), "codes": c, "en_frames": en, "vi_frames": vi, "text_vi": "x"})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"direction": "en-vi", "config": {"n_q": 32, "dep_q": 16}, "samples": s}, path)


def check():
    import json
    import tempfile
    import cache
    import evaluate
    import qat
    torch.manual_seed(0)
    d = tempfile.mkdtemp()
    table = list(range(4)) + list(range(100, 300))
    for split in ("train", "validation"):
        synthetic_shard(os.path.join(d, "cache", split, "shard_x-00000.pt"), table)
        cache.check_layout(cache.load(os.path.join(d, "cache", split, "shard_x-00000.pt")), split)
    json.dump({"teacher_ids": table}, open(os.path.join(d, "ids.json"), "w"))
    teacher = tiny_teacher()
    size = dict(dim=64, num_heads=4, num_layers=2, depformer_dim=32, depformer_num_heads=4, depformer_num_layers=1, context=50)
    base = dict(cache=os.path.join(d, "cache"), teacher="tiny", ids=os.path.join(d, "ids.json"), out=os.path.join(d, "out"),
                student_device="cpu", teacher_device="cpu", other=False, resume=None, qat=False, lr=3e-3, warmup=5,
                total_steps=60, batch=4, overfit=4, seed=0, steps=60, hours=1.0, ce_frac=0.0, text_weight=3.0,
                log_every=20, save_every=0, eval_every=0, val_n=4, tokenizer=None, fleurs=None, mimi=None,
                fleurs_n=0, push_repo=None, export=False, size=size, teacher_model=teacher, audio_heads="depformer")
    lut, table_t = make_lut(table), torch.tensor(table)
    codes = pad([x["codes"] for x in torch.load(os.path.join(d, "cache", "train", "shard_x-00000.pt"))["samples"][:4]])
    st0 = student.build(student.config(len(table), **size))
    kl0 = sum(losses(st0, teacher, codes, lut, table_t, False, True)).item()
    st = train(argparse.Namespace(**base))
    kl1 = sum(losses(st, teacher, codes, lut, table_t, False, True)).item()
    print(f"overfit KL {kl0:.3f} -> {kl1:.3f}")
    assert kl1 < 0.5 * kl0
    p = teacher_text_probs(torch.randn(5, N_TEXT), table_t, True)  # "other" bucket: still a distribution
    assert p.shape == (5, len(table) + 1) and torch.allclose(p.sum(-1), torch.ones(5), atol=1e-4)
    st2 = train(argparse.Namespace(**{**base, "resume": os.path.join(d, "out", "student.pt"), "qat": True,
                                       "lr": 1e-4, "steps": 10, "ce_frac": 0.5, "export": True}))
    assert type(st2.text_linear) is torch.nn.Linear and any(isinstance(m, qat.QATLinear) for m in st2.modules())
    assert os.path.exists(os.path.join(d, "out", "student_int8.pt"))
    cache.cut(argparse.Namespace(src=os.path.join(d, "cache"), out=os.path.join(d, "cut"), ids=os.path.join(d, "ids.json")))
    c17 = pad([x["codes"] for x in torch.load(os.path.join(d, "cut", "train", "shard_x-00000.pt"))["samples"][:4]])
    assert torch.equal(student_codes(c17, lut), student_codes(codes, lut)[:, :, :c17.shape[2]])
    train(argparse.Namespace(**{**base, "cache": os.path.join(d, "cut"), "teacher": None, "steps": 5,
                                "out": os.path.join(d, "out_ce")}))  # teacher-less CE on the int16 cut

    class FakeMimi:  # random codes of the right shape: tests the protocol, not the audio
        def __init__(self, k):
            self.k = k

        def encode(self, x):
            return torch.randint(0, 2048, (x.shape[0], self.k, math.ceil(x.shape[-1] / 1920)))

    st.eval()
    wavs = [torch.zeros(1, 24000), torch.zeros(1, 36000)]
    ids, _ = evaluate.translate(st, FakeMimi(8), wavs, evaluate.to_teacher_ids(table, False, "cpu"), tail_s=1.0)
    assert len(ids) == 2 and all(i in table for row in ids for i in row)
    ids, _ = evaluate.translate(teacher, FakeMimi(16), wavs, tail_s=1.0)
    assert len(ids) == 2

    # §5b parallel heads: KL against the delay-2 teacher (masks differ at the sequence end) must still overfit
    par = {**base, "audio_heads": "parallel", "out": os.path.join(d, "out_par")}
    st0 = student.build(student.config(len(table), "parallel", **size))
    kl0 = sum(losses(st0, teacher, codes, lut, table_t, False, True)).item()
    stp = train(argparse.Namespace(**par))
    assert isinstance(stp, student.ParallelLM) and stp.depformer is None
    kl1 = sum(losses(stp, teacher, codes, lut, table_t, False, True)).item()
    print(f"parallel overfit KL {kl0:.3f} -> {kl1:.3f}")
    assert math.isfinite(kl1) and kl1 < 0.5 * kl0
    stp2 = train(argparse.Namespace(**{**par, "resume": os.path.join(d, "out_par", "student.pt"), "steps": 2}))
    assert isinstance(stp2, student.ParallelLM)  # the checkpoint's config keeps the variant
    stp.eval()
    ids, _ = evaluate.translate(stp, FakeMimi(8), wavs, evaluate.to_teacher_ids(table, False, "cpu"), tail_s=1.0)
    assert len(ids) == 2 and all(i in table for row in ids for i in row)
    # streaming vs training: greedy ParallelLMGen tokens must be the argmax of the teacher-forced forward on the
    # same sequence, i.e. the staircase delays line up the same way in both paths
    for m in (st, stp):
        gen = student.make_gen(m, use_sampling=False)
        src = torch.randint(0, 2048, (1, student.N_CB, 24))
        outs = []
        with torch.no_grad(), gen.streaming(1):
            for t in range(src.shape[-1]):
                o = gen.step(src[:, :, t:t + 1])
                if o is not None:
                    outs.append(o[:, :1 + student.N_CB, 0])
        made = torch.stack(outs, -1)  # [1, 9, frames]
        n = made.shape[-1]
        o = m(torch.cat([made, src[:, :, 1:n + 1]], 1))  # LMGen reads the user stream one step earlier than forward
        assert (o.text_logits[0, 0].argmax(-1)[o.text_mask[0, 0]] == made[0, 0][o.text_mask[0, 0]]).all()
        assert o.mask.sum() > 0 and (o.logits.argmax(-1)[o.mask] == made[:, 1:][o.mask]).all()
    assert isinstance(gen, student.ParallelLMGen)
    # length-bucketed batching with max_frames cap
    raw = [torch.zeros((33, t), dtype=torch.int32) for t in [40, 120, 45, 115, 50, 110, 55, 105, 250]]
    gs = pack_batches(sorted(raw, key=lambda c: c.shape[1]), batch=4, key=lambda c: c.shape[1], max_frames=220)
    assert all(len(g) <= 4 and (len(g) == 1 or len(g) * max(c.shape[1] for c in g) <= 220) for g in gs)
    assert sum(len(g) for g in gs) == len(raw)
    # strict causality of auxiliary en_cb1 head: transformer_out[:, :t0+1] must NOT depend on c17[:, 9, t0]
    c_a = student_codes(codes, lut)
    c_b = c_a.clone()
    t0 = 10
    c_b[:, 1 + student.N_CB, t0] = (c_b[:, 1 + student.N_CB, t0] + 1) % 2048
    hs = []
    for c_in in (c_a, c_b):
        box = []
        hk = stp.out_norm.register_forward_hook(lambda m, i, o: box.append(o.detach()))
        with torch.no_grad():
            stp(c_in)
        hk.remove()
        hs.append(box[0])
    assert (hs[0][:, :t0 + 1] - hs[1][:, :t0 + 1]).abs().max().item() < 1e-5, "en_cb1 leaked into transformer_out"
    assert (hs[0][:, t0 + 1:] - hs[1][:, t0 + 1:]).abs().max().item() > 1e-4, "en_cb1 had no effect on future frames"
    # corrupt_target_inputs keeps -1 masks and English source stream untouched
    c_clean = student_codes(codes, lut)
    c_cor = corrupt_target_inputs(c_clean, 0.5, stp.text_card)
    assert torch.equal(c_cor[:, 1 + student.N_CB:], c_clean[:, 1 + student.N_CB:])
    assert torch.equal(c_cor < 0, c_clean < 0)
    assert not torch.equal(c_cor[:, :1 + student.N_CB], c_clean[:, :1 + student.N_CB])
    # weighted text KL + auxiliary en_cb1 source head + grad_accum + prefetch + backup_dir + corrupt_tgt
    bak = os.path.join(d, "drive_backup")
    aux = {**par, "word_weight": 3.0, "src_weight": 0.5, "corrupt_tgt": 0.25, "grad_accum": 2, "prefetch": 2,
           "overfit": 0, "bucket": 2, "backup_dir": bak, "out": os.path.join(d, "out_aux"), "steps": 6}
    st_aux = train(argparse.Namespace(**aux))
    st_re, ck_aux = student.load(os.path.join(d, "out_aux", "student.pt"), "cpu")
    assert "src_head" in ck_aux and isinstance(st_re, student.ParallelLM)
    assert os.path.exists(os.path.join(bak, "student.pt"))
    train(argparse.Namespace(**{**aux, "resume": os.path.join(d, "out_aux", "student.pt"), "steps": 8}))
    # source ablation helper in evaluate.py
    ce_all, w_real, w_rand, delta_en = evaluate.ablation(
        st_re.eval(), os.path.join(d, "cache", "validation", "shard_x-00000.pt"), lut=lut, n=4)
    assert all(math.isfinite(v) for v in (ce_all, w_real, w_rand, delta_en))
    print("distill check ok")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    t = sub.add_parser("train")
    t.add_argument("--cache", required=True); t.add_argument("--ids", required=True); t.add_argument("--out", default="out")
    t.add_argument("--teacher"); t.add_argument("--resume"); t.add_argument("--qat", action="store_true")
    t.add_argument("--other", action="store_true", help="G0: teacher text mass outside the table > 2%%")
    t.add_argument("--student-device", default="cuda:0")
    t.add_argument("--teacher-device", default="cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    t.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                   help="auto: bf16 on L4/A100/G4, fp16 on T4")
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--total-steps", type=int, default=200_000, help="cosine schedule length")
    t.add_argument("--reset-sched", action="store_true", help="reset LR schedule on resume while keeping AdamW state")
    t.add_argument("--batch", type=int, default=16); t.add_argument("--overfit", type=int, default=0)
    t.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    t.add_argument("--prefetch", type=int, default=4, help="background shard/batch prefetch queue size (0 disables)")
    t.add_argument("--bucket", type=int, default=32, help="batches per length-sorting bucket (1 disables)")
    t.add_argument("--max-frames", type=int, default=0, help="cap B*T per batch to prevent OOM on long clips (0 = off)")
    t.add_argument("--seed", type=int, default=0); t.add_argument("--steps", type=int, default=10**9)
    t.add_argument("--hours", type=float, default=10.5); t.add_argument("--ce-frac", type=float, default=0.0)
    t.add_argument("--text-weight", type=float, default=3.0, help="picked at G1")
    t.add_argument("--word-weight", type=float, default=1.0, help="extra weight on non-PAD text tokens (tgt != 3)")
    t.add_argument("--src-weight", type=float, default=0.0, help="auxiliary causal CE weight on next en_cb1 (0 = off)")
    t.add_argument("--corrupt-tgt", type=float, default=0.0, help="corrupt fraction of student Vietnamese input history (anti-exposure-bias)")
    t.add_argument("--cb1-weight", type=float, default=1.0, help="extra weight on semantic audio cb1 (2.0 = semantic-first)")
    t.add_argument("--dcmd-bridge", action="store_true", help="attach DCMD-Bridge cb1->cb2..8 adapter on ParallelLM")
    t.add_argument("--codebook-mixer", action="store_true", help="attach 1-layer Parallel Codebook Mixer on ParallelLM")
    t.add_argument("--mtp-weight", type=float, default=0.0, help="Multi-Token Prediction (t+2) auxiliary weight (0 ms inference)")
    t.add_argument("--log-every", type=int, default=50); t.add_argument("--save-every", type=int, default=2000)
    t.add_argument("--eval-every", type=int, default=0, help="0: only at the end (G2 wants 3 per session)")
    t.add_argument("--early-stop", type=int, default=0, help="stop if val text fails to improve for N evals (0 = off)")
    t.add_argument("--val-n", type=int, default=64); t.add_argument("--tokenizer"); t.add_argument("--mimi")
    t.add_argument("--fleurs", help="FLEURS en->vi manifest for free-running chrF"); t.add_argument("--fleurs-n", type=int, default=64)
    t.add_argument("--backup-dir", help="atomic copy target for checkpoints (e.g. Google Drive mount on Colab)")
    t.add_argument("--push-repo", help="private HF model repo for checkpoints"); t.add_argument("--export", action="store_true")
    t.add_argument("--audio-heads", choices=("depformer", "parallel"), default="depformer",
                   help="new model only; --resume keeps the checkpoint's (docs §5b)")
    a = p.parse_args()
    if a.cmd == "check":
        check()
    else:
        a.size = {}
        train(a)


if __name__ == "__main__":
    main()
