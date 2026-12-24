"""Tải & ghép cặp audio tiếng Anh + text tiếng Việt từ google/fleurs (train/dev) cho Stage 1."""
import argparse
import json
import os
import tarfile
from huggingface_hub import hf_hub_download


def load_tsv(lang: str, split: str) -> list[dict]:
    path = hf_hub_download("google/fleurs", f"data/{lang}/{split}.tsv", repo_type="dataset")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            rows.append({
                "id": parts[0],
                "file_name": parts[1],
                "text": parts[2].strip(),
                "text_norm": parts[3].strip(),
            })
    return rows


def prepare_split(split: str, audio_dir: str, out_dir: str):
    en_rows = load_tsv("en_us", split)
    vi_rows = load_tsv("vi_vn", split)
    vi_by_id = {r["id"]: r["text"] for r in vi_rows if r["text"]}

    tar_path = hf_hub_download("google/fleurs", f"data/en_us/audio/{split}.tar.gz", repo_type="dataset")
    split_audio_dir = os.path.join(audio_dir, split)
    os.makedirs(split_audio_dir, exist_ok=True)
    if not os.listdir(split_audio_dir):
        print(f"Extracting {split}.tar.gz -> {split_audio_dir} ...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(split_audio_dir)

    # Tìm thư mục thực tế chứa .wav (tar có thể giải nén ra split/ hoặc trực tiếp)
    wav_root = split_audio_dir
    if os.path.isdir(os.path.join(split_audio_dir, split)):
        wav_root = os.path.join(split_audio_dir, split)

    os.makedirs(out_dir, exist_ok=True)
    out_jsonl = os.path.join(out_dir, f"en_vi_{split}.jsonl")
    kept = 0
    with open(out_jsonl, "w", encoding="utf-8") as fw:
        for r in en_rows:
            vi_text = vi_by_id.get(r["id"])
            wav_path = os.path.join(wav_root, r["file_name"])
            if not vi_text or not os.path.exists(wav_path):
                continue
            fw.write(json.dumps({
                "id": r["id"],
                "audio": wav_path,
                "src_text": r["text"],
                "src_text_norm": r["text_norm"],
                "vi_text": vi_text,
            }, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[{split}] Paired {kept} samples -> {out_jsonl}", flush=True)
    return out_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--audio-dir", default="/tmp/fleurs_en_audio")
    ap.add_argument("--out-dir", default="/tmp/fleurs_manifests")
    args = ap.parse_args()

    for sp in args.splits:
        prepare_split(sp, args.audio_dir, args.out_dir)


if __name__ == "__main__":
    main()
