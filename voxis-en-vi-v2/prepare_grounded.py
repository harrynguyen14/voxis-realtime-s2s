"""Chuẩn bị dữ liệu lớn từ `huybik/hibiki-zero-vi-full-sft` (`en-vi-grounded-v2`) cho Stage 2 & Distill.

Giải mã nhánh Mimi tiếng Anh (rows 17:25) -> 16 kHz -> FastConformer continuous [T, 512],
và giữ nguyên nhánh Mimi tiếng Việt (rows 1:9) làm target cho StreamingTalker.
"""
import argparse
import json
import os
import torch
import torchaudio
from huggingface_hub import HfApi, hf_hub_download
from moshi.models import loaders
from tqdm import tqdm

from audio_encoder import FastConformerEncoder

DATASET_REPO = "huybik/hibiki-zero-vi-full-sft"


def get_hf_token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            tok = ""
    return tok or None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validation"])
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=20, help="Số shard tải về xử lý (20 shards ~ 80-100h)")
    ap.add_argument("--out-dir", default="/tmp/grounded_cache")
    ap.add_argument("--max-samples", type=int, default=0, help="Giới hạn tổng số mẫu (0 = không giới hạn)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    token = get_hf_token()
    api = HfApi(token=token)

    prefix = f"en-vi/en-vi-grounded-v2/{args.split}"
    shard_files = sorted(
        f.path for f in api.list_repo_tree(DATASET_REPO, path_in_repo=prefix, repo_type="dataset")
        if f.path.endswith(".pt")
    )
    selected = shard_files[args.shard_start : args.shard_start + args.num_shards]
    print(f"[{args.split}] Found {len(shard_files)} shards, processing {len(selected)} shards...", flush=True)

    mimi_path = hf_hub_download(
        DATASET_REPO, "release/twoway_grpo1400/mimi-pytorch-e351c8d8@125.safetensors", token=token
    )
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mimi = loaders.get_mimi(mimi_path, device=dev)
    mimi.set_num_codebooks(8)
    mimi.eval()

    enc = FastConformerEncoder(num_threads=4)
    resampler = torchaudio.transforms.Resample(24000, 16000).to("cpu")

    manifest_path = os.path.join(args.out_dir, f"en_vi_grounded_{args.split}.jsonl")
    total = 0
    with open(manifest_path, "w", encoding="utf-8") as fw:
        for s_idx, rel_path in enumerate(selected):
            local_shard = hf_hub_download(DATASET_REPO, rel_path, repo_type="dataset", token=token)
            shard = torch.load(local_shard, map_location="cpu", weights_only=True)
            for item in tqdm(shard["samples"], desc=f"Shard {s_idx+1}/{len(selected)}"):
                if args.max_samples > 0 and total >= args.max_samples:
                    break
                en_frames = item["en_frames"]
                vi_frames = item["vi_frames"]
                if en_frames <= 0 or vi_frames <= 0 or not item.get("text_vi", "").strip():
                    continue

                feat_file = os.path.join(args.out_dir, f"{total:07d}_feat.pt")
                mimi_file = os.path.join(args.out_dir, f"{total:07d}_mimi.pt")

                if not os.path.exists(feat_file):
                    en_codes = item["codes"][17:25, :en_frames].unsqueeze(0).to(dev)
                    wav_24k = mimi.decode(en_codes).squeeze(0).cpu()  # [1, N]
                    wav_16k = resampler(wav_24k)
                    feats = enc.encode_wav_tensor(wav_16k)
                    torch.save(feats, feat_file)

                if not os.path.exists(mimi_file):
                    vi_codes = item["codes"][1:9, :vi_frames].to(torch.int16)
                    torch.save(vi_codes, mimi_file)

                fw.write(json.dumps({
                    "id": str(item["id"]),
                    "feat_path": feat_file,
                    "mimi_path": mimi_file,
                    "src_text": item.get("text_en", ""),
                    "vi_text": item["text_vi"].strip(),
                }, ensure_ascii=False) + "\n")
                total += 1
            if args.max_samples > 0 and total >= args.max_samples:
                break

    print(f"Done! Saved {total} samples -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
