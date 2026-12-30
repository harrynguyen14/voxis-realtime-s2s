"""Chạy cuốn chiếu shard en-vi-grounded-v2 trên máy local (lưu ổ D:, đóng tar chuẩn Linux, tự đẩy HF).

Cách chạy:
    python -u run_local_shards.py --start 8 --end 1832 --batch-shards 10
"""
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=8, help="Shard bắt đầu (0..7 đã có trên HF)")
    ap.add_argument("--end", type=int, default=1832, help="Shard kết thúc (exclusive)")
    ap.add_argument("--batch-shards", type=int, default=10)
    ap.add_argument("--work-root", default=r"D:\voxis_shards")
    ap.add_argument("--hf-repo", default="harryrobert/voxis-grounded-cache")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mimi-batch", type=int, default=16)
    ap.add_argument("--keep-local-tar", action="store_true", help="Giữ lại file .tar trên D: sau khi upload HF")
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("Thiếu HF_TOKEN!")

    os.makedirs(args.work_root, exist_ok=True)
    hf_cache = os.path.join(args.work_root, "hf_cache")
    os.makedirs(hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["HF_TOKEN"] = args.hf_token

    api = HfApi(token=args.hf_token)
    api.create_repo(repo_id=args.hf_repo, repo_type="dataset", private=True, exist_ok=True)
    existing = {f.path for f in api.list_repo_tree(args.hf_repo, repo_type="dataset")}

    for s in range(args.start, args.end, args.batch_shards):
        n = min(args.batch_shards, args.end - s)
        tag = f"grounded_cache_s{s}_n{n}"
        tar_name = f"{tag}.tar"
        if tar_name in existing:
            print(f"[Skip] {tar_name} đã có trên HF.", flush=True)
            continue

        batch_dir = os.path.join(args.work_root, tag)
        tar_path = os.path.join(args.work_root, tar_name)
        manifest_prefix = f"/tmp/{tag}"

        print(f"\n=== Processing shards [{s} .. {s + n - 1}] -> {tar_name} ===", flush=True)
        cmd = [
            sys.executable, "-u", "prepare_grounded.py",
            "--split", "train",
            "--shard-start", str(s),
            "--num-shards", str(n),
            "--out-dir", batch_dir,
            "--manifest-prefix", manifest_prefix,
            "--mimi-batch", str(args.mimi_batch),
            "--workers", str(args.workers),
        ]
        subprocess.run(cmd, check=True)

        print(f"[Packing] {tar_path} ...", flush=True)
        with tarfile.open(tar_path, "w") as tf:
            tf.add(batch_dir, arcname=tag)

        print(f"[Uploading] {tar_name} -> {args.hf_repo} ...", flush=True)
        api.upload_file(
            path_or_fileobj=tar_path,
            path_in_repo=tar_name,
            repo_id=args.hf_repo,
            repo_type="dataset",
        )
        print(f"[Done] {tar_name} uploaded!", flush=True)

        shutil.rmtree(batch_dir, ignore_errors=True)
        if not args.keep_local_tar and os.path.exists(tar_path):
            os.remove(tar_path)
        # Dọn cache shard gốc trên D:\voxis_shards\hf_cache\hub\datasets--huybik... để giải phóng ổ D
        raw_ds_cache = os.path.join(hf_cache, "hub", "datasets--huybik--hibiki-zero-vi-full-sft", "snapshots")
        if os.path.exists(raw_ds_cache):
            for entry in os.listdir(raw_ds_cache):
                ep = os.path.join(raw_ds_cache, entry, "en-vi")
                if os.path.exists(ep):
                    shutil.rmtree(ep, ignore_errors=True)


if __name__ == "__main__":
    main()
