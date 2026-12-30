"""Chuẩn bị dữ liệu lớn từ `huybik/hibiki-zero-vi-full-sft` (`en-vi-grounded-v2`) cho Stage 2 & Distill.

Tối ưu tốc độ:
- Batch Mimi decode + Resample 24k->16k trên GPU (nhanh hơn ~10x so với từng câu).
- Chạy FastConformerEncoder đa tiến trình (--workers 4) trên CPU.
"""
import argparse
import concurrent.futures
import json
import os
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import torch
import torchaudio
from huggingface_hub import HfApi, hf_hub_download
from moshi.models import loaders
from tqdm import tqdm

from audio_encoder import FastConformerEncoder, REPO_ID

DATASET_REPO = "huybik/hibiki-zero-vi-full-sft"
_WORKER_ENC = None


def get_hf_token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            tok = ""
    return tok or None


def _init_worker(onnx_path: str):
    global _WORKER_ENC
    torch.set_num_threads(1)
    _WORKER_ENC = FastConformerEncoder(onnx_path=onnx_path, num_threads=1)


def _encode_and_save(args):
    wav_16k, feat_file = args
    feats = _WORKER_ENC.encode_wav_tensor(wav_16k)
    torch.save(feats, feat_file)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validation"])
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=3, help="Mỗi shard ~4.5h audio (~1500 câu)")
    ap.add_argument("--out-dir", default="/tmp/grounded_cache")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--mimi-batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--manifest-prefix", default="", help="POSIX prefix for manifest paths (e.g. /tmp/grounded_cache)")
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
    import onnxruntime as ort
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_gpu_enc = dev.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
    if use_gpu_enc:
        onnx_path = hf_hub_download(
            repo_id="csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms",
            filename="encoder.onnx",
        )
    else:
        onnx_path = hf_hub_download(repo_id=REPO_ID, filename="encoder.int8.onnx")

    mimi = loaders.get_mimi(mimi_path, device=dev)
    mimi.set_num_codebooks(8)
    mimi.eval()
    resampler = torchaudio.transforms.Resample(24000, 16000).to(dev)

    manifest_path = os.path.join(args.out_dir, f"en_vi_grounded_{args.split}.jsonl")
    total = 0

    gpu_enc = FastConformerEncoder(onnx_path=onnx_path, num_threads=args.workers, use_gpu=True) if use_gpu_enc else None
    if gpu_enc is not None:
        print(f"[Encoder] Running batched FastConformer on {gpu_enc.active_provider}", flush=True)
    else:
        print(f"[Encoder] Running FastConformer on CPU ({args.workers} workers)", flush=True)

    ex = (
        concurrent.futures.ThreadPoolExecutor(max_workers=4)
        if gpu_enc is not None
        else concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(onnx_path,))
    )
    with ex, open(manifest_path, "w", encoding="utf-8") as fw:
        for s_idx, rel_path in enumerate(selected):
            local_shard = hf_hub_download(DATASET_REPO, rel_path, repo_type="dataset", token=token)
            shard = torch.load(local_shard, map_location="cpu", weights_only=True)
            valid = [
                x for x in shard["samples"]
                if x["en_frames"] > 0 and x["vi_frames"] > 0 and x.get("text_vi", "").strip()
            ]
            if args.max_samples > 0:
                valid = valid[: max(0, args.max_samples - total)]
            valid.sort(key=lambda x: x["en_frames"])

            for i in tqdm(range(0, len(valid), args.mimi_batch), desc=f"Shard {s_idx+1}/{len(selected)}"):
                batch = valid[i : i + args.mimi_batch]
                max_en = max(x["en_frames"] for x in batch)
                en_pad = torch.zeros(len(batch), 8, max_en, dtype=torch.long, device=dev)
                for j, x in enumerate(batch):
                    ef = x["en_frames"]
                    en_pad[j, :, :ef] = x["codes"][17:25, :ef].to(dev)

                wavs_24k = mimi.decode(en_pad)  # [B, 1, N_24k]
                wavs_16k = resampler(wavs_24k)  # [B, 1, N_16k] on dev

                if gpu_enc is not None:
                    n_16k_list = [int(round(x["en_frames"] * 16000 / 12.5)) for x in batch]
                    feats_list = gpu_enc.encode_wav_batch(wavs_16k.squeeze(1), n_16k_list)
                    save_futs = []
                    for j, x in enumerate(batch):
                        feat_name = f"{total:07d}_feat.pt"
                        mimi_name = f"{total:07d}_mimi.pt"
                        feat_file = os.path.join(args.out_dir, feat_name)
                        mimi_file = os.path.join(args.out_dir, mimi_name)
                        if not os.path.exists(feat_file):
                            save_futs.append(ex.submit(torch.save, feats_list[j], feat_file))
                        if not os.path.exists(mimi_file):
                            vi_codes = x["codes"][1:9, : x["vi_frames"]].to(torch.int16)
                            save_futs.append(ex.submit(torch.save, vi_codes, mimi_file))

                        m_prefix = (args.manifest_prefix or args.out_dir).replace("\\", "/").rstrip("/")
                        fw.write(json.dumps({
                            "id": str(x["id"]),
                            "feat_path": f"{m_prefix}/{feat_name}",
                            "mimi_path": f"{m_prefix}/{mimi_name}",
                            "src_text": x.get("text_en", ""),
                            "vi_text": x["text_vi"].strip(),
                        }, ensure_ascii=False) + "\n")
                        total += 1
                    for f in save_futs:
                        f.result()
                else:
                    wavs_16k_cpu = wavs_16k.cpu()
                    encode_jobs = []
                    for j, x in enumerate(batch):
                        feat_name = f"{total:07d}_feat.pt"
                        mimi_name = f"{total:07d}_mimi.pt"
                        feat_file = os.path.join(args.out_dir, feat_name)
                        mimi_file = os.path.join(args.out_dir, mimi_name)
                        n_16k = int(round(x["en_frames"] * 16000 / 12.5))
                        if not os.path.exists(feat_file):
                            encode_jobs.append((wavs_16k_cpu[j, :, :n_16k].clone(), feat_file))
                        if not os.path.exists(mimi_file):
                            vi_codes = x["codes"][1:9, : x["vi_frames"]].to(torch.int16)
                            torch.save(vi_codes, mimi_file)

                        m_prefix = (args.manifest_prefix or args.out_dir).replace("\\", "/").rstrip("/")
                        fw.write(json.dumps({
                            "id": str(x["id"]),
                            "feat_path": f"{m_prefix}/{feat_name}",
                            "mimi_path": f"{m_prefix}/{mimi_name}",
                            "src_text": x.get("text_en", ""),
                            "vi_text": x["text_vi"].strip(),
                        }, ensure_ascii=False) + "\n")
                        total += 1

                    if encode_jobs:
                        list(ex.map(_encode_and_save, encode_jobs))

            if args.max_samples > 0 and total >= args.max_samples:
                break

    print(f"Done! Saved {total} samples -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
