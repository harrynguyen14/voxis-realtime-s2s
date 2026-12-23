"""T-Mimi: Mimi decoder with no de-convolution (arXiv 2601.20094), for the P1 en->vi phone model.

codes [B, n_q, T] at 12.5 Hz
  -> Mimi quantizer.decode (frozen)                       [B, 512, T]
  -> upsample x2 as mul-add (exact copy of Mimi's depthwise ConvTranspose k=4 s=2)  [B, 512, 2T]
  -> 12 transformer layers, d=512, window 250 steps (10 s); layers 0-7 copied from Mimi, 8-11 new
     (streaming: ring KV-cache of 250 steps, so it runs on audio of any length)
  -> Linear(512, 2048) + GELU -> Linear(2048, 960, no bias) -> 960 samples per 25 Hz step, concatenated
QAT: layers 0-9 W8A8 fake-quant, layers 10-11 + both head linears full precision (paper Table 2 pick).

Runs on Kaggle (no torch on the dev PC):
  pip install --no-deps "moshi<0.3" einops
  python tmimi.py check                                    # self-checks, downloads Mimi (~370 MB)
  python tmimi.py train --dataset ORG/NAME --audio-col audio --stage full --hours 10.5 --push-repo ORG/ckpt
  python tmimi.py train ... --stage fm  --resume tmimi_full.pt   # paper stage 2: feature-matching only
  python tmimi.py train ... --stage qat --resume tmimi_fm.pt     # QAT, lr 1e-5
  python tmimi.py eval --resume tmimi_qat.pt --dataset ORG/NAME --audio-col audio
Private/gated datasets need HF_TOKEN in the environment.
"""
import argparse
import contextlib
import copy
import math
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F
from torch import nn

from qat import apply_w8a8_qat, export_int8
from student import resolve_dtype, setup_cuda

SR, HOP, SUB, DIM = 24000, 1920, 960, 512  # Mimi: 12.5 Hz codes; transformer runs at 25 Hz


def load_mimi(device, n_q):
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    path = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
    return loaders.get_mimi(path, device=device, num_codebooks=n_q).eval().requires_grad_(False)


class TMimi(nn.Module):
    def __init__(self, mimi, n_layers=12, head_dim=2048):
        super().__init__()
        from moshi.models import loaders
        from moshi.modules.transformer import ProjectedTransformer
        self.n_layers = n_layers
        self.quantizer = mimi.quantizer  # frozen by load_mimi
        self.up = nn.Parameter(mimi.upsample.convtr.convtr.convtr.weight.detach()[:, 0].clone())  # [512, 4]
        self.transformer = ProjectedTransformer(**{**loaders._transformer_kwargs, "num_layers": n_layers})
        missing, unexpected = self.transformer.load_state_dict(mimi.decoder_transformer.state_dict(), strict=False)
        new = lambda k: int(k.split(".layers.")[1].split(".")[0]) >= 8 if ".layers." in k else False
        assert not unexpected and all(new(k) for k in missing), (missing, unexpected)
        self.head = nn.Sequential(nn.Linear(DIM, head_dim), nn.GELU(), nn.Linear(head_dim, SUB, bias=False))
        self.prev = None  # last 12.5 Hz latent frame while streaming

    def keep_fp32(self, name):
        last = (self.n_layers - 2, self.n_layers - 1)
        return name.startswith("head") or any(f".layers.{i}." in name for i in last)

    def upsample(self, z):
        # Mimi's causal ConvTranspose1d(k=4, s=2, groups=512), right-trimmed by 2, written as mul-add:
        # y[2t] = w0*z[t] + w2*z[t-1],  y[2t+1] = w1*z[t] + w3*z[t-1]
        first = z.new_zeros(z.shape[0], DIM, 1) if self.prev is None else self.prev.to(z.dtype)
        prev = torch.cat([first, z[..., :-1]], -1)
        if self.prev is not None:
            self.prev = z[..., -1:]
        w = self.up.to(z.dtype)[..., None]
        even = w[:, 0] * z + w[:, 2] * prev
        odd = w[:, 1] * z + w[:, 3] * prev
        return torch.stack([even, odd], -1).flatten(-2)

    @contextlib.contextmanager
    def streaming(self, batch_size):
        self.prev = torch.zeros(batch_size, DIM, 1, device=self.up.device)
        try:
            with self.transformer.streaming(batch_size):
                yield
        finally:
            self.prev = None

    def forward(self, codes):  # [B, n_q, T] -> wav [B, 1, T*1920]
        z = self.upsample(self.quantizer.decode(codes))
        if self.prev is None:
            (h,) = self.transformer(z)
        else:
            # moshi's ring cache holds exactly `context` steps, so a 2-step chunk would drop the oldest key
            # of the first query; one step per call keeps streaming identical to the batch window.
            h = torch.cat([self.transformer(z[..., i:i + 1])[0] for i in range(z.shape[-1])], -1)
        return self.head(h.transpose(1, 2)).flatten(1)[:, None]


# ---------- losses (paper §3.2: 2*mel + 4*LSGAN + 4*feature matching + 0.1*L1) ----------

class MelLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import torchaudio
        self.mels = nn.ModuleList(torchaudio.transforms.MelSpectrogram(SR, n_fft=n, hop_length=n // 4, n_mels=m)
                                  for n, m in [(512, 40), (1024, 80), (2048, 160)])

    def forward(self, x, y):
        return sum(F.l1_loss(m(x).clamp(min=1e-5).log(), m(y).clamp(min=1e-5).log()) for m in self.mels) / 3


class STFTDisc(nn.Module):
    """One scale of the Encodec/DAC-style multi-scale STFT discriminator."""

    def __init__(self, n_fft, ch=32):
        super().__init__()
        self.n_fft = n_fft
        wn = nn.utils.parametrizations.weight_norm
        conv = lambda i, o, k=(3, 9), s=(1, 2), d=1: wn(nn.Conv2d(i, o, k, s, ((k[0] - 1) * d // 2, k[1] // 2), (d, 1)))
        self.convs = nn.ModuleList([conv(2, ch, s=(1, 1)), conv(ch, ch), conv(ch, ch, d=2), conv(ch, ch, d=4),
                                    conv(ch, ch, (3, 3), (1, 1))])
        self.out = conv(ch, 1, (3, 3), (1, 1))

    def forward(self, x):
        win = torch.hann_window(self.n_fft, device=x.device)
        s = torch.stft(x[:, 0], self.n_fft, self.n_fft // 4, window=win, return_complex=True)
        h = torch.stack([s.real, s.imag], 1).transpose(2, 3)  # [B, 2, time, freq]
        feats = []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.2)
            feats.append(h)
        return self.out(h), feats


def g_loss(D, mel, y, x, fm_only):
    adv = fm = 0.0
    for d in D:
        logit, feat_y = d(y)
        with torch.no_grad():
            _, feat_x = d(x)
        adv = adv + ((1 - logit) ** 2).mean()
        fm = fm + sum(F.l1_loss(a, b) for a, b in zip(feat_y, feat_x)) / len(feat_y)
    adv, fm = adv / len(D), fm / len(D)
    if fm_only:
        return 4 * fm, {"fm": fm.item()}
    m, l1 = mel(y, x), F.l1_loss(y, x)
    return 2 * m + 4 * adv + 4 * fm + 0.1 * l1, {"mel": m.item(), "adv": adv.item(), "fm": fm.item()}


# ---------- data ----------

def batches(args, seed=0):
    """Random clips of seg_frames*1920 samples from a (streamed) HF dataset; 10% get silence padding (§3.2)."""
    from datasets import Audio, load_dataset
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    ds = ds.cast_column(args.audio_col, Audio(sampling_rate=SR))
    seg, buf, epoch = args.seg_frames * HOP, [], seed
    while True:
        for ex in ds.shuffle(seed=epoch, buffer_size=1000):
            w = torch.as_tensor(ex[args.audio_col]["array"], dtype=torch.float32)
            if len(w) < seg:
                continue
            i = random.randrange(len(w) - seg + 1)
            w = w[i:i + seg]
            if random.random() < 0.1:
                cap = min(SR // 2, seg // 4)  # up to 0.5 s each side, never more than half the clip in total
                a, b = random.randrange(cap + 1), random.randrange(cap + 1)
                w = torch.cat([w.new_zeros(a), w[:seg - a - b], w.new_zeros(b)])
            buf.append(w)
            if len(buf) == args.batch:
                yield torch.stack(buf)[:, None]
                buf = []
        epoch += 1


# ---------- commands ----------

def build(args, dev):
    enc_dev = "cuda:1" if torch.cuda.device_count() > 1 else dev  # 2xT4: Mimi encoder on the 2nd GPU
    mimi = load_mimi(enc_dev, args.n_q)
    gen = TMimi(copy.deepcopy(mimi)).to(dev)
    ck = torch.load(args.resume, map_location=dev) if args.resume else None
    if ck:
        gen.load_state_dict(ck["gen"])
    if args.stage == "qat" or (ck and ck["stage"] == "qat"):
        apply_w8a8_qat(gen, keep=gen.keep_fp32)
    return mimi, enc_dev, gen, ck


def train(args):
    setup_cuda()
    dev = "cuda:0"
    amp_dtype = resolve_dtype(args.dtype, dev)
    use_amp = amp_dtype in (torch.float16, torch.bfloat16)
    use_scaler = amp_dtype == torch.float16
    mimi, enc_dev, gen, ck = build(args, dev)
    D = nn.ModuleList(STFTDisc(n) for n in (2048, 1024, 512)).to(dev)
    mel = MelLoss().to(dev)
    lr = args.lr or (1e-5 if args.stage == "qat" else 5e-4)
    og = torch.optim.Adam([p for p in gen.parameters() if p.requires_grad], lr, betas=(0.8, 0.99))
    od = torch.optim.Adam(D.parameters(), lr, betas=(0.8, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = 0
    if ck:
        D.load_state_dict(ck["disc"])
        if ck["stage"] == args.stage:  # same stage: continue the run, else start a fresh stage
            og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"])
            if use_scaler and ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
            step = ck["step"]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"tmimi_{args.stage}.pt")

    def save():
        torch.save({"gen": gen.state_dict(), "disc": D.state_dict(), "og": og.state_dict(), "od": od.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "stage": args.stage}, path + ".tmp")
        os.replace(path + ".tmp", path)
        if args.backup_dir:
            try:
                os.makedirs(args.backup_dir, exist_ok=True)
                dst = os.path.join(args.backup_dir, os.path.basename(path))
                shutil.copy2(path, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
            except Exception as e:
                print(f"backup copy failed: {type(e).__name__}: {e}", flush=True)
        if args.push_repo:
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path), repo_id=args.push_repo)
        print(f"saved {path} step {step}", flush=True)

    t0 = time.time()
    gen.train()
    for x in batches(args, seed=step):
        with torch.no_grad():
            codes = mimi.encode(x.to(enc_dev)).to(dev)
        x = x.to(dev)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            y = gen(codes)
        y = y.float()

        ld = sum(((1 - d(x)[0]) ** 2).mean() + (d(y.detach())[0] ** 2).mean() for d in D)
        od.zero_grad(set_to_none=True)
        ld.backward()
        od.step()

        lg, parts = g_loss(D, mel, y, x, args.stage == "fm")
        og.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(lg).backward()
            scaler.unscale_(og)
            nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            scaler.step(og)
            scaler.update()
        else:
            lg.backward()
            nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            og.step()
        step += 1

        if step % 50 == 0:
            print(step, f"{time.time() - t0:.0f}s d={ld.item():.3f} g={lg.item():.3f}", parts, flush=True)
        if step % args.save_every == 0:
            save()
        if step >= args.steps or time.time() - t0 > args.hours * 3600:
            break
    save()


@torch.no_grad()
def evaluate(args):
    """Mel-L1 to the real audio, T-Mimi vs original Mimi decoder, on n clips; writes 5 wav triples."""
    from scipy.io import wavfile
    dev = "cuda:0"
    mimi, enc_dev, gen, _ = build(args, dev)
    mel, ours, base = MelLoss().to(dev), [], []
    os.makedirs(args.out, exist_ok=True)
    for i, x in enumerate(batches(args, seed=12345)):
        if i * args.batch >= args.n:
            break
        codes = mimi.encode(x.to(enc_dev))
        x, y, ref = x.to(dev), gen.eval()(codes.to(dev)), mimi.decode(codes).to(dev)[..., :x.shape[-1]]
        ours.append(mel(y, x).item())
        base.append(mel(ref, x).item())
        if i == 0:
            for j in range(min(5, len(x))):
                for tag, w in (("real", x), ("tmimi", y), ("mimi", ref)):
                    wavfile.write(os.path.join(args.out, f"{j}_{tag}.wav"), SR, w[j, 0].float().cpu().numpy())
    o, b = sum(ours) / len(ours), sum(base) / len(base)
    size = sum(v.numel() * v.element_size() for k, v in export_int8(gen).items() if not k.startswith("quantizer."))
    print(f"mel-L1 tmimi {o:.4f}  mimi {b:.4f}  ratio {o / b:.2f}  decoder size {size / 2**20:.1f} MB")


@torch.no_grad()
def check(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mimi = load_mimi(dev, args.n_q)
    torch.manual_seed(0)
    m = TMimi(mimi).to(dev).eval()
    T = 300  # 24 s of codes = 600 transformer steps > 250-step window, so the ring cache wraps
    codes = torch.randint(0, 2048, (1, args.n_q, T), device=dev)
    z = mimi.quantizer.decode(codes)

    err = (m.upsample(z) - mimi.upsample(z)).abs().max().item()
    assert err < 1e-4, f"upsample differs from Mimi's ConvTranspose: {err}"

    full = m(codes)
    assert full.shape == (1, 1, T * HOP), full.shape
    with m.streaming(1):
        stream = torch.cat([m(codes[..., t:t + 1]) for t in range(T)], -1)
    err = (stream - full).abs().max().item()
    assert err < 1e-3, f"streaming (ring KV-cache) differs from batch: {err}"

    # real audio is the training target, so Mimi encode->decode must not shift it in time
    t = torch.arange(SR * 4, device=dev) / SR
    x = (0.3 * torch.sin(2 * math.pi * (200 + 300 * t) * t))[None, None]
    y = mimi.decode(mimi.encode(x))[0, 0, :x.shape[-1]]
    n = x.shape[-1]
    c = torch.fft.irfft(torch.fft.rfft(y, 2 * n) * torch.fft.rfft(x[0, 0], 2 * n).conj(), 2 * n)
    lag = torch.cat([c[-HOP:], c[:HOP + 1]]).argmax().item() - HOP
    assert abs(lag) < 48, f"Mimi round trip is shifted by {lag} samples: shift the target in train()"

    with torch.enable_grad():
        names = apply_w8a8_qat(m.train(), keep=m.keep_fp32)
        assert names and not any(m.keep_fp32(k) for k in names) and not any(k.startswith("quantizer") for k in names)
        m(codes[..., :8]).pow(2).mean().backward()
        assert m.transformer.transformer.layers[0].self_attn.in_projs[0].weight.grad is not None
    size = sum(v.numel() * v.element_size() for k, v in export_int8(m).items() if not k.startswith("quantizer."))
    params = sum(p.numel() for k, p in m.named_parameters() if not k.startswith("quantizer.")) / 1e6
    print(f"tmimi ok: {params:.1f}M params, {len(names)} int8 linears, decoder {size / 2**20:.1f} MB, lag {lag}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "train", "eval"])
    p.add_argument("--n-q", type=int, default=8, help="codebooks the LM emits (student 8, 3B 16)")
    p.add_argument("--dataset"), p.add_argument("--split", default="train"), p.add_argument("--audio-col", default="audio")
    p.add_argument("--stage", choices=["full", "fm", "qat"], default="full")
    p.add_argument("--resume"), p.add_argument("--push-repo"), p.add_argument("--backup-dir"), p.add_argument("--out", default=".")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--lr", type=float), p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seg-frames", type=int, default=32, help="clip length in 80 ms frames")
    p.add_argument("--steps", type=int, default=10**9), p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--save-every", type=int, default=2000), p.add_argument("--n", type=int, default=64)
    args = p.parse_args()
    {"check": check, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
