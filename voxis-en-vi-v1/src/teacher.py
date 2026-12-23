"""G0 teacher gate, teacher-forced part (docs/S2S_STUDENT_LM.md §4): run on one Kaggle T4.

  hf download huybik/hibiki-zero-vi-full-sft --include "release/twoway_grpo1400/*" --local-dir W
  python teacher.py W/release/twoway_grpo1400 SHARD.pt --ids text_ids.json   # SHARD = an original 33-row val shard

Prints: NaN check in fp16, teacher frames/s (forward only), text CE/accuracy against the cache labels
(sanity that the weights loaded right), and the mean teacher text probability outside the student id
table (> 2% -> add an "other" id). Free-running chrF on FLEURS-en is not in here (needs the streaming protocol).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from moshi.models import loaders
from tqdm import tqdm

from student import resolve_dtype, setup_cuda


def load_teacher(d, device, dtype="auto"):
    d = Path(d)
    dt = resolve_dtype(dtype, device)
    info = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/hibiki-zero-3b-pytorch-bf16", moshi_weights=d / "model.safetensors",
        mimi_weights=d / "mimi-pytorch-e351c8d8@125.safetensors",
        tokenizer=d / "tokenizer_spm_48k_multi6_2_vi6k.model", config_path=d / "config.json")
    return info.get_moshi(device=device, dtype=dt).eval()


def batches(path, batch):
    s = sorted(torch.load(path, weights_only=True)["samples"], key=lambda x: x["codes"].shape[1])
    for i in range(0, len(s), batch):
        c = [x["codes"] for x in s[i:i + batch]]
        out = torch.full((len(c), 33, max(x.shape[1] for x in c)), -1, dtype=torch.long)  # -1 = moshi zero token
        for j, x in enumerate(c):
            out[j, :, :x.shape[1]] = x
        yield out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights"); p.add_argument("shard"); p.add_argument("--ids", required=True)
    p.add_argument("--batch", type=int, default=8); p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    a = p.parse_args()
    setup_cuda()
    dt = resolve_dtype(a.dtype, a.device)
    lm = load_teacher(a.weights, a.device, dtype=dt)
    inside = torch.zeros(48000, dtype=torch.bool, device=a.device)
    inside[json.load(open(a.ids))["teacher_ids"]] = True
    frames = nan = n = correct = 0
    ce = out_mass = seconds = 0.0
    bs = list(batches(a.shard, a.batch))
    for i, codes in enumerate(tqdm(bs, desc="teacher G0", mininterval=2.0)):
        codes = codes.to(a.device)
        torch.cuda.synchronize(); t0 = time.time()
        o = lm(codes, condition_tensors={})  # config has an empty fuser: {} keeps forward's fuser path a no-op
        torch.cuda.synchronize()
        if i:  # first batch warms up
            seconds += time.time() - t0
            frames += codes.shape[0] * codes.shape[2]
        m = o.text_mask[:, 0]
        logits = o.text_logits[:, 0][m].float()
        nan += int(not torch.isfinite(logits).all()) + int(not torch.isfinite(o.logits[o.mask]).all())
        target = codes[:, 0][m]
        ce += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
        correct += (logits.argmax(-1) == target).sum().item()
        out_mass += logits.softmax(-1)[:, ~inside].sum().item()
        n += target.numel()
    print(f"batches with NaN/inf: {nan}")
    print(f"teacher frames/s ({str(dt).split('.')[-1]}, B={a.batch}): {frames / seconds:.0f}   (< 2000 -> §3 switch rule)")
    print(f"text CE {ce / n:.3f}, accuracy {correct / n:.3f} over {n} positions")
    print(f"text probability outside student ids: {out_mass / n:.4f}   (> 0.02 -> add an 'other' id)")


if __name__ == "__main__":
    main()
