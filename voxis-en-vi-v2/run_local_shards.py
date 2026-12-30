"""Chạy cuốn chiếu shard en-vi-grounded-v2 trên máy local (lưu .tar thẳng trên D:, xong hết mới đẩy HF).

Cách chạy:
    python -u run_local_shards.py --start 8 --end 1832 --batch-shards 10 --defer-upload
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
from huggingface_hub import HfApi


def covered_shards_from_names(names) -> set[int]:
    done = set()
    for name in names:
        m = re.search(r"grounded_cache_s(\d+)_n(\d+)\.tar$", name)
        if m:
            s, n = int(m.group(1)), int(m.group(2))
            done.update(range(s, s + n))
    return done


def clean_raw_hf_cache(hf_cache: str):
    raw_ds_cache = os.path.join(hf_cache, "hub", "datasets--huybik--hibiki-zero-vi-full-sft", "snapshots")
    if os.path.exists(raw_ds_cache):
        for entry in os.listdir(raw_ds_cache):
            ep = os.path.join(raw_ds_cache, entry, "en-vi")
            if os.path.exists(ep):
                shutil.rmtree(ep, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=8, help="Shard bắt đầu (0..7 đã có trên HF)")
    ap.add_argument("--end", type=int, default=1832, help="Shard kết thúc (exclusive)")
    ap.add_argument("--batch-shards", type=int, default=1, help="Số shard mỗi file .tar (mặc định 1: xong shard nào lưu ngay shard đó)")
    ap.add_argument("--work-root", default=r"D:\voxis_shards")
    ap.add_argument("--hf-repo", default="harryrobert/voxis-grounded-cache")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mimi-batch", type=int, default=16)
    ap.add_argument("--defer-upload", action="store_true", help="Lưu toàn bộ .tar trên D:, xong hết mới upload lên HF")
    ap.add_argument("--upload-only", action="store_true", help="Chỉ upload các file .tar đang có trong D:\\voxis_shards\\tars lên HF")
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("Thiếu HF_TOKEN!")

    os.makedirs(args.work_root, exist_ok=True)
    tar_dir = os.path.join(args.work_root, "tars")
    hf_cache = os.path.join(args.work_root, "hf_cache")
    os.makedirs(tar_dir, exist_ok=True)
    os.makedirs(hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["HF_TOKEN"] = args.hf_token
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["NO_TORCH_COMPILE"] = "1"

    api = HfApi(token=args.hf_token)
    api.create_repo(repo_id=args.hf_repo, repo_type="dataset", private=True, exist_ok=True)
    existing_hf = {f.path for f in api.list_repo_tree(args.hf_repo, repo_type="dataset")}

    if not args.upload_only:
        local_names = [os.path.basename(p) for p in glob.glob(os.path.join(tar_dir, "*.tar"))]
        done_shards = covered_shards_from_names(existing_hf | set(local_names))
        for s in range(args.start, args.end, args.batch_shards):
            n = min(args.batch_shards, args.end - s)
            tag = f"grounded_cache_s{s}_n{n}"
            tar_name = f"{tag}.tar"
            tar_path = os.path.join(tar_dir, tar_name)

            if all(idx in done_shards for idx in range(s, s + n)) or tar_name in existing_hf or os.path.exists(tar_path):
                print(f"[Skip] {tar_name} đã có sẵn.", flush=True)
                continue

            batch_dir = os.path.join(args.work_root, tag)
            tmp_tar = tar_path + ".tmp"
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
            tar_exe = shutil.which("tar.exe")
            if tar_exe:
                subprocess.run([tar_exe, "-cf", tmp_tar, "-C", args.work_root, tag], check=True)
            else:
                with tarfile.open(tmp_tar, "w") as tf:
                    tf.add(batch_dir, arcname=tag)
            os.replace(tmp_tar, tar_path)
            shutil.rmtree(batch_dir, ignore_errors=True)
            clean_raw_hf_cache(hf_cache)

            if not args.defer_upload:
                print(f"[Uploading] {tar_name} -> {args.hf_repo} ...", flush=True)
                api.upload_file(path_or_fileobj=tar_path, path_in_repo=tar_name, repo_id=args.hf_repo, repo_type="dataset")
                existing_hf.add(tar_name)
                os.remove(tar_path)
                print(f"[Done] {tar_name} uploaded!", flush=True)
            else:
                size_gb = os.path.getsize(tar_path) / (1024 ** 3)
                print(f"[Saved Local] {tar_path} ({size_gb:.2f} GB)", flush=True)

    # Upload tất cả .tar còn lại trong D:\voxis_shards\tars lên HF
    local_tars = sorted(glob.glob(os.path.join(tar_dir, "*.tar")))
    for tar_path in local_tars:
        tar_name = os.path.basename(tar_path)
        if tar_name in existing_hf:
            continue
        print(f"[Final Upload] {tar_name} -> {args.hf_repo} ...", flush=True)
        api.upload_file(path_or_fileobj=tar_path, path_in_repo=tar_name, repo_id=args.hf_repo, repo_type="dataset")
        existing_hf.add(tar_name)
        print(f"[Uploaded] {tar_name}", flush=True)

    print("ALL SHARDS COMPLETED & UPLOADED!", flush=True)


if __name__ == "__main__":
    main()
