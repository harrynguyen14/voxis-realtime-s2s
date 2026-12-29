"""Đánh giá chuẩn chrF, empty, avg_len_ratio, RTF cho Teacher hoặc Student v3."""
import argparse
import json
import os
import time
import sacrebleu
import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--base-llm", default="", help="Nếu là Teacher LoRA thì truyền model_id gốc")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--task", default="translate", choices=["translate", "asr"])
    ap.add_argument("--out-jsonl", default="")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    llm_dir = os.path.join(args.ckpt_dir, "llm")
    if os.path.exists(llm_dir):
        tok = AutoTokenizer.from_pretrained(llm_dir)
        eval_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        llm = AutoModelForCausalLM.from_pretrained(llm_dir, dtype=eval_dtype, use_kernels=False).to(dev)
    else:
        tok = AutoTokenizer.from_pretrained(args.base_llm)
        llm = AutoModelForCausalLM.from_pretrained(args.base_llm, device_map="auto", use_kernels=False)
        lora_dir = os.path.join(args.ckpt_dir, "lora_adapter")
        if os.path.exists(lora_dir):
            llm = PeftModel.from_pretrained(llm, lora_dir)

    model = AsymmetricS2S(llm, d_enc=512, use_talker=False)
    proj_dev = llm.get_input_embeddings().weight.device
    model.projector.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "projector.pt"), map_location=proj_dev, weights_only=True))
    model.projector.to(proj_dev)
    model.eval()

    ds = S2SV3Dataset(args.manifest, args.root, max_samples=args.n)
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=make_collate_fn(tok, task=args.task))

    preds, refs = [], []
    t0 = time.perf_counter()
    for batch in tqdm(dl, desc="Evaluating v3"):
        out = model.generate_text(
            batch["audio_feats"], batch["audio_mask"], batch["prompt_ids"], tok,
            suffix_ids=batch.get("suffix_ids"),
        )
        preds.extend(out)
        refs.extend(batch["vi_texts"])
    elapsed = time.perf_counter() - t0

    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    empty = sum(1 for p in preds if not p.strip())
    len_ratio = sum(len(p) / max(len(r), 1) for p, r in zip(preds, refs)) / max(len(refs), 1)
    print(f"chrF: {chrf:.2f} | empty: {empty}/{len(refs)} | avg_len_ratio: {len_ratio:.2f} | total_time: {elapsed:.1f}s")

    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for p, r in zip(preds, refs):
                f.write(json.dumps({"ref": r, "pred": p}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
