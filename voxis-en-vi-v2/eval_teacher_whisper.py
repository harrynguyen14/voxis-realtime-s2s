"""Đánh giá Teacher Pro (Whisper-Large-v3-turbo Encoder + Gemma-3-4B) bằng bộ metric chuẩn."""
import argparse
import json
import os
import time
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel
from tqdm import tqdm

from audio_encoder import load_wav_16k
from evaluate import print_metrics
from train_teacher_whisper import ASR_PREFIX, PROMPT_SUFFIX, TRANS_PREFIX, WHISPER_ID, WhisperTeacher, encode_wavs_whisper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--base-llm", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--task", default="translate", choices=["translate", "asr"])
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--out-jsonl", default="")
    args = ap.parse_args()

    enc_dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    feat_ext = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.float16).encoder.to(enc_dev).eval()

    tok = AutoTokenizer.from_pretrained(args.base_llm)
    llm = AutoModelForCausalLM.from_pretrained(args.base_llm, device_map={"": 0}, use_kernels=False)
    lora_dir = os.path.join(args.ckpt_dir, "lora_adapter")
    if os.path.exists(lora_dir):
        llm = PeftModel.from_pretrained(llm, lora_dir)

    model = WhisperTeacher(llm, d_enc=1280)
    proj_dev = llm.get_input_embeddings().weight.device
    model.projector.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "projector.pt"), map_location=proj_dev, weights_only=True))
    model.projector.to(proj_dev)
    model.eval()

    with open(args.manifest, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()][: args.n]

    p_ids = tok(ASR_PREFIX if args.task == "asr" else TRANS_PREFIX, add_special_tokens=True).input_ids
    s_ids = tok(PROMPT_SUFFIX, add_special_tokens=False).input_ids
    prompt_t = torch.tensor(p_ids, dtype=torch.long).unsqueeze(0)
    suffix_t = torch.tensor(s_ids, dtype=torch.long).unsqueeze(0)

    preds, refs = [], []
    t0 = time.perf_counter()
    for r in tqdm(rows, desc=f"Eval WhisperTeacher ({args.task})"):
        wav = load_wav_16k(r["audio"]).squeeze(0)
        feats, fmask = encode_wavs_whisper(w_enc, feat_ext, [wav], enc_dev)
        out = model.generate_text(feats, fmask, prompt_t, suffix_t, tok)
        preds.extend(out)
        refs.append((r.get("src_text", "") if args.task == "asr" else r["vi_text"]).strip())
    elapsed = time.perf_counter() - t0

    print_metrics(preds, refs, args.task, elapsed, args.bertscore)
    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for p, r in zip(preds, refs):
                f.write(json.dumps({"ref": r, "pred": p}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
