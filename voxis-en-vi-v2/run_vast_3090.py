"""Chạy trọn bộ Stage 3 (Distill) -> Eval 200 câu -> Export Edge -> Push HF trên Vast.ai (RTX 3090 24GB).

Cách chạy duy nhất trên terminal Vast.ai:
    HF_TOKEN=hf_... python -u run_vast_3090.py
"""
import argparse
import os
import random
import subprocess
import sys


def run(cmd: str):
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def ensure_deps():
    pkgs = ['"transformers>=4.51.0"', '"accelerate>=1.0.0"', '"peft>=0.14.0"', '"bitsandbytes>=0.45.0"', "sacrebleu", "onnx", "onnxruntime", "onnxscript"]
    run(f"{sys.executable} -m pip install -U " + " ".join(pkgs))
    run(f'{sys.executable} -m pip install --no-deps "moshi<0.3" einops')
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        import torch
        ver, _, cuda_tag = torch.__version__.partition("+")
        idx = f" --index-url https://download.pytorch.org/whl/{cuda_tag}" if cuda_tag else ""
        try:
            run(f'{sys.executable} -m pip install --no-deps "torchaudio=={ver}"{idx}')
        except subprocess.CalledProcessError:
            run(f"{sys.executable} -m pip install --no-deps torchaudio")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--hf-repo", default="harryrobert/voxis-v1")
    ap.add_argument("--cache-repo", default="harryrobert/voxis-grounded-cache")
    ap.add_argument("--out-root", default="./out_vast")
    ap.add_argument("--skip-deps", action="store_true")
    ap.add_argument("--boost-student", action="store_true", help="Resume từ student_distill_full: +3 Distill epochs (lr=5e-5, proj 2x, cosine)")
    ap.add_argument("--grpo", action="store_true", help="Chạy Stage 4 GRPO trên student_distill_v2 -> Eval -> Export -> Push HF")
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("Thiếu HF_TOKEN! Chạy: HF_TOKEN=hf_... python -u run_vast_3090.py")
    os.environ["HF_TOKEN"] = args.hf_token
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if not args.skip_deps:
        ensure_deps()

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    os.makedirs(args.out_root, exist_ok=True)
    fleurs_dir = os.path.join(args.out_root, "fleurs_manifests")
    fleurs_audio = os.path.join(args.out_root, "fleurs_en_audio")
    full_manifest = "/tmp/full_all.jsonl"

    # 1. Tải FLEURS test & khôi phục 3 gói cache từ HF
    if not os.path.exists(os.path.join(fleurs_dir, "en_vi_test.jsonl")):
        run(f"{sys.executable} -u prepare_fleurs.py --splits test --audio-dir {fleurs_audio} --out-dir {fleurs_dir}")

    if not os.path.exists(full_manifest):
        for fn in ["fleurs_train_cache.tar", "grounded_cache_s0_n3.tar", "grounded_cache_s3_n5.tar"]:
            tar_p = hf_hub_download(args.cache_repo, fn, repo_type="dataset", token=args.hf_token)
            run(f'tar -xf "{tar_p}" -C /tmp')
        run("cat /tmp/grounded_cache/en_vi_grounded_train.jsonl /tmp/grounded_cache_p2/en_vi_grounded_train.jsonl > /tmp/grounded_all8.jsonl")
        with open("/tmp/feat_cache_fleurs_train/en_vi_train.jsonl", encoding="utf-8") as f:
            f_rows = f.readlines()
        with open("/tmp/grounded_all8.jsonl", encoding="utf-8") as f:
            g_rows = f.readlines()
        all_rows = f_rows + g_rows
        random.seed(42)
        random.shuffle(all_rows)
        with open(full_manifest, "w", encoding="utf-8") as f:
            f.writelines(all_rows)
        print(f"Prepared {len(all_rows)} training samples -> {full_manifest}", flush=True)

    # 2. Tải đúng Teacher checkpoint mới nhất (chrF 46.91)
    api = HfApi(token=args.hf_token)
    items = [x for x in api.list_repo_tree(args.hf_repo, path_in_repo="teacher_s2", repo_type="model", expand=True) if "step_" in x.path]
    items.sort(key=lambda x: x.last_commit.date)
    latest_tag = items[-1].path
    hf_resume = os.path.join(args.out_root, "hf_resume")
    print("Downloading Teacher:", latest_tag, flush=True)
    snapshot_download(repo_id=args.hf_repo, token=args.hf_token, local_dir=hf_resume, allow_patterns=[f"{latest_tag}/*"])
    teacher_ckpt = os.path.join(hf_resume, latest_tag)

    # 3. Stage 3 / Stage 4 trên RTX 3090 24GB
    if args.grpo:
        v2_dir = os.path.join(args.out_root, "student_distill_v2")
        src_student = v2_dir if os.path.exists(os.path.join(v2_dir, "llm", "config.json")) else os.path.join(args.out_root, "student_distill_full")
        distill_dir = os.path.join(args.out_root, "student_grpo_v2")
        eval_jsonl = os.path.join(args.out_root, "eval_grpo_v2_200.jsonl")
        hf_student_sub = "student_grpo_v2"
        hf_edge_sub = "edge_bundle_grpo_v2"
        if not os.path.exists(os.path.join(distill_dir, "llm", "config.json")):
            run(
                f'{sys.executable} -u grpo.py --student-dir "{src_student}" '
                f'--manifest {full_manifest} --out-dir "{distill_dir}" --steps 400 --group-size 4 --lr 1e-5'
            )
        else:
            print(f"Found existing GRPO student at {distill_dir}, skipping GRPO.", flush=True)
    elif args.boost_student:
        base_student = os.path.join(args.out_root, "student_distill_full")
        distill_dir = os.path.join(args.out_root, "student_distill_v2")
        eval_jsonl = os.path.join(args.out_root, "eval_student_v2_200.jsonl")
        hf_student_sub = "student_distill_v2"
        hf_edge_sub = "edge_bundle_v2"
        if not os.path.exists(os.path.join(distill_dir, "llm", "config.json")):
            run(
                f'{sys.executable} -u prune_distill.py --teacher-ckpt "{teacher_ckpt}" '
                f'--init-student "{base_student}" --prune-layers 0 --manifest {full_manifest} --out-dir "{distill_dir}" '
                f'--warmup-asr 0 --epochs 3 --batch-size 4 --grad-accum 4 --lr 5e-5 --mix-asr 0.15'
            )
        else:
            print(f"Found existing boosted student at {distill_dir}, skipping training.", flush=True)
    else:
        distill_dir = os.path.join(args.out_root, "student_distill_full")
        eval_jsonl = os.path.join(args.out_root, "eval_student_200.jsonl")
        hf_student_sub = "student_distill_full"
        hf_edge_sub = "edge_bundle_v2"
        if not os.path.exists(os.path.join(distill_dir, "llm", "config.json")):
            run(
                f'{sys.executable} -u prune_distill.py --teacher-ckpt "{teacher_ckpt}" '
                f'--prune-layers 0 --manifest {full_manifest} --out-dir "{distill_dir}" '
                f'--warmup-asr 1 --epochs 2 --batch-size 4 --grad-accum 4 --lr 3e-5 --mix-asr 0.25'
            )
        else:
            print(f"Found existing distilled student at {distill_dir}, skipping training.", flush=True)

    # 4. Eval Student trên 200 câu FLEURS test
    if not os.path.exists(eval_jsonl):
        run(
            f'{sys.executable} -u evaluate.py --ckpt-dir "{distill_dir}" '
            f'--manifest "{os.path.join(fleurs_dir, "en_vi_test.jsonl")}" --n 200 --out-jsonl "{eval_jsonl}"'
        )
    run(f'head -n 5 "{eval_jsonl}"')

    # 5. Export Edge & Push lên Hugging Face
    edge_dir = os.path.join(args.out_root, hf_edge_sub)
    run(f'{sys.executable} -u export_edge.py --student-dir "{distill_dir}" --manifest {full_manifest} --out-dir "{edge_dir}" --max-vocab 32768')
    api.upload_folder(folder_path=distill_dir, path_in_repo=hf_student_sub, repo_id=args.hf_repo, repo_type="model")
    api.upload_folder(folder_path=edge_dir, path_in_repo=hf_edge_sub, repo_id=args.hf_repo, repo_type="model")
    print(f"ALL DONE on Vast.ai! Uploaded {hf_student_sub} & {hf_edge_sub} to HF.", flush=True)


if __name__ == "__main__":
    main()
