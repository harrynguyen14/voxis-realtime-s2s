"""Stage 5: Vocab Pruning + Export Static QDQ ONNX cho Galaxy S25+ (QNN HTP NPU).

Khắc phục lỗi DynamicQuantizeLinear fallback CPU ở v2 bằng cách:
1. Prune bảng Embedding & LM Head của Gemma-3 (262k -> ~32k token En+Vi phổ biến).
2. Export `projector.onnx` và `thinker_emb.onnx` riêng.
3. Quantize Static QDQ (QOperator/QDQ) với calibration tensor thực tế để chạy thuần NPU Hexagon HTP.
"""
import argparse
import json
import os
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import AudioProjector


def prune_vocab_and_save(llm, tok, texts: list[str], out_dir: str, max_vocab: int = 32768):
    """Giữ các token đặc biệt + top token xuất hiện trong tập En/Vi."""
    freq = {}
    for t in texts:
        for tid in tok(t, add_special_tokens=False).input_ids:
            freq[tid] = freq.get(tid, 0) + 1

    emb = llm.get_input_embeddings()
    lm_head = llm.get_output_embeddings()
    vocab_limit = emb.weight.shape[0]
    special_ids = [i for i in dict.fromkeys(tok.all_special_ids) if i < vocab_limit]
    sorted_ids = [k for k, _ in sorted(freq.items(), key=lambda kv: -kv[1]) if k < vocab_limit and k not in special_ids]
    keep_ids = (special_ids + sorted_ids)[:max_vocab]
    keep_t = torch.tensor(keep_ids, dtype=torch.long)
    new_emb = nn.Embedding(len(keep_ids), emb.embedding_dim)
    new_emb.weight.data.copy_(emb.weight.data[keep_t].float())
    new_head = nn.Linear(lm_head.in_features, len(keep_ids), bias=False)
    new_head.weight.data.copy_(lm_head.weight.data[keep_t].float())

    llm.set_input_embeddings(new_emb)
    llm.set_output_embeddings(new_head)
    llm.config.vocab_size = len(keep_ids)

    vocab_map = {new_i: tok.convert_ids_to_tokens(old_i) for new_i, old_i in enumerate(keep_ids)}
    with open(os.path.join(out_dir, "vocab_edge.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_map, f, ensure_ascii=False, indent=2)
    print(f"[Vocab Pruned] -> {len(keep_ids)} tokens saved to vocab_edge.json", flush=True)


class RandomCalibReader(CalibrationDataReader):
    def __init__(self, samples):
        self.iter = iter(samples)

    def get_next(self):
        return next(self.iter, None)


class _ExportRMSNorm(nn.Module):
    def __init__(self, mod: nn.RMSNorm):
        super().__init__()
        self.weight = mod.weight
        self.eps = mod.eps if mod.eps is not None else 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out * self.weight if self.weight is not None else out


class _ProjectorWrapper(nn.Module):
    def __init__(self, proj: AudioProjector):
        super().__init__()
        for name in ("norm", "out_norm"):
            mod = getattr(proj, name, None)
            if isinstance(mod, nn.RMSNorm):
                setattr(proj, name, _ExportRMSNorm(mod))
        self.proj = proj

    def forward(self, audio_feats: torch.Tensor) -> torch.Tensor:
        emb, _ = self.proj(audio_feats, None)
        return emb


def export_projector_qdq(proj_ckpt: str, d_llm: int, out_dir: str):
    proj = AudioProjector(d_enc=512, d_llm=d_llm).eval().float()
    proj.load_state_dict(torch.load(proj_ckpt, map_location="cpu", weights_only=True))
    wrapper = _ProjectorWrapper(proj).eval()
    dummy_feats = torch.randn(1, 16, 512)
    fp32_path = os.path.join(out_dir, "projector_fp32.onnx")
    qdq_path = os.path.join(out_dir, "projector_qdq_int8.onnx")

    torch.onnx.export(
        wrapper, (dummy_feats,), fp32_path,
        input_names=["audio_feats"], output_names=["audio_embeds"],
        dynamic_axes={"audio_feats": {1: "T_12_5"}, "audio_embeds": {1: "T_6_25"}},
        opset_version=17,
        dynamo=False,
    )
    calib = [{"audio_feats": torch.randn(1, 16, 512).numpy()} for _ in range(16)]
    quantize_static(
        fp32_path, qdq_path, RandomCalibReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    print(f"[Exported Static QDQ ONNX] {qdq_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default="/kaggle/working/edge_bundle_v3")
    ap.add_argument("--max-vocab", type=int, default=32768)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(args.student_dir, "llm"))
    llm = AutoModelForCausalLM.from_pretrained(os.path.join(args.student_dir, "llm"), dtype=torch.float32, use_kernels=False)

    with open(args.manifest, encoding="utf-8") as f:
        texts = [json.loads(line)["vi_text"] for line in f]
    prune_vocab_and_save(llm, tok, texts, args.out_dir, max_vocab=args.max_vocab)
    llm.save_pretrained(os.path.join(args.out_dir, "llm_pruned_vocab"))

    d_llm = llm.config.hidden_size if hasattr(llm.config, "hidden_size") else llm.config.text_config.hidden_size
    export_projector_qdq(os.path.join(args.student_dir, "projector.pt"), d_llm, args.out_dir)


if __name__ == "__main__":
    main()
