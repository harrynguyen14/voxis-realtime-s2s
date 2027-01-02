"""Đánh giá toàn diện cho Teacher hoặc Student v3:
- translate: chrF, chrF++, BLEU, TER, empty, avg_len_ratio, length-bucket chrF, optional BERTScore
- asr: WER, CER (chuẩn hóa lowercase, bỏ dấu câu), empty, avg_len_ratio
- hỗ trợ --from-jsonl để chấm lại file kết quả có sẵn trong <1 giây.
"""
import argparse
import json
import os
import re
import time
import sacrebleu
import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def _norm_asr(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _levenshtein(a, b) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def compute_wer_cer(preds: list[str], refs: list[str]) -> tuple[float, float]:
    w_err = w_tot = c_err = c_tot = 0
    for p, r in zip(preds, refs):
        pn, rn = _norm_asr(p), _norm_asr(r)
        pw, rw = pn.split(), rn.split()
        w_err += _levenshtein(pw, rw)
        w_tot += max(len(rw), 1)
        c_err += _levenshtein(pn, rn)
        c_tot += max(len(rn), 1)
    return (100.0 * w_err / max(w_tot, 1)), (100.0 * c_err / max(c_tot, 1))


def print_metrics(preds: list[str], refs: list[str], task: str, elapsed: float = 0.0, use_bertscore: bool = False):
    empty = sum(1 for p in preds if not p.strip())
    len_ratio = sum(len(p) / max(len(r), 1) for p, r in zip(preds, refs)) / max(len(refs), 1)

    if task == "asr":
        wer, cer = compute_wer_cer(preds, refs)
        print(
            f"[ASR] WER: {wer:.2f}% | CER: {cer:.2f}% | "
            f"empty: {empty}/{len(refs)} | avg_len_ratio: {len_ratio:.2f} | total_time: {elapsed:.1f}s",
            flush=True,
        )
        return

    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    chrf_pp = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    ter = sacrebleu.corpus_ter(preds, [refs]).score
    print(
        f"[TRANS] chrF: {chrf:.2f} | chrF++: {chrf_pp:.2f} | BLEU: {bleu:.2f} | TER: {ter:.2f} | "
        f"empty: {empty}/{len(refs)} | avg_len_ratio: {len_ratio:.2f} | total_time: {elapsed:.1f}s",
        flush=True,
    )

    # Phân nhóm theo độ dài câu tham chiếu (ký tự)
    buckets = {"short (<80)": ([], []), "mid (80-140)": ([], []), "long (>140)": ([], [])}
    for p, r in zip(preds, refs):
        key = "short (<80)" if len(r) < 80 else ("mid (80-140)" if len(r) <= 140 else "long (>140)")
        buckets[key][0].append(p)
        buckets[key][1].append(r)
    parts = []
    for k, (bp, br) in buckets.items():
        if br:
            parts.append(f"{k}: n={len(br)} chrF={sacrebleu.corpus_chrf(bp, [br]).score:.2f}")
    print("[Buckets] " + " | ".join(parts), flush=True)

    # In 5 câu kém nhất để dễ chẩn đoán lỗi
    scored = [(sacrebleu.sentence_chrf(p, [r]).score, r, p) for p, r in zip(preds, refs)]
    scored.sort(key=lambda x: x[0])
    print("[Worst 5 samples]", flush=True)
    for sc, r, p in scored[:5]:
        print(f"  ({sc:.1f}) REF: {r}\n         PRD: {p}", flush=True)

    if use_bertscore:
        try:
            from bert_score import score as bs_score
            _, _, f1 = bs_score(preds, refs, lang="vi", verbose=False)
            print(f"[Semantic] BERTScore-F1 (vi): {f1.mean().item() * 100:.2f}", flush=True)
        except Exception as e:
            print(f"[Semantic] BERTScore skipped ({e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--base-llm", default="", help="Nếu là Teacher LoRA thì truyền model_id gốc")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--task", default="translate", choices=["translate", "asr"])
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--from-jsonl", default="", help="Chấm nhanh lại từ file jsonl có sẵn (không chạy GPU)")
    ap.add_argument("--bertscore", action="store_true", help="Tính thêm BERTScore-F1 tiếng Việt")
    args = ap.parse_args()

    if args.from_jsonl:
        with open(args.from_jsonl, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        print_metrics([r["pred"] for r in rows], [r["ref"] for r in rows], args.task, 0.0, args.bertscore)
        return

    if not args.ckpt_dir or not args.manifest:
        raise SystemExit("Cần truyền --ckpt-dir và --manifest (hoặc --from-jsonl).")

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
    for batch in tqdm(dl, desc=f"Evaluating ({args.task})"):
        out = model.generate_text(
            batch["audio_feats"], batch["audio_mask"], batch["prompt_ids"], tok,
            suffix_ids=batch.get("suffix_ids"),
        )
        preds.extend(out)
        refs.extend(batch["vi_texts"])
    elapsed = time.perf_counter() - t0

    print_metrics(preds, refs, args.task, elapsed, args.bertscore)

    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for p, r in zip(preds, refs):
                f.write(json.dumps({"ref": r, "pred": p}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
