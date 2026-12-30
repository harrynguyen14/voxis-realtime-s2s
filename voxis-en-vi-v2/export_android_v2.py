"""Đóng gói v2 (FastConformer + AudioProjector + Gemma-3-1B) sang ONNX INT8 cho Samsung Galaxy S25+."""
import argparse
import json
import math
import os
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import AudioProjector

TRANS_PREFIX = "<start_of_turn>user\nTranslate the following English speech into natural Vietnamese:\n"
PROMPT_SUFFIX = "<end_of_turn>\n<start_of_turn>model\n"
MAX_CTX = 256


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


def build_gemma3_vocab_keep_ids(tok, vocab_edge_path: str, vocab_limit: int, max_vocab: int = 16384):
    keep = []
    seen = set()

    def add_id(tid: int):
        if isinstance(tid, int) and 0 <= tid < vocab_limit and tid not in seen:
            seen.add(tid)
            keep.append(tid)

    # 1. Special & control tokens
    for tid in tok.all_special_ids:
        add_id(int(tid))
    for special_tok in ["<eos>", "<bos>", "<pad>", "<unk>", "<end_of_turn>", "<start_of_turn>"]:
        tid = tok.convert_tokens_to_ids(special_tok)
        if isinstance(tid, int):
            add_id(tid)

    # 2. Byte fallback tokens <0x00>.. <0xFF>
    for b in range(256):
        tid = tok.convert_tokens_to_ids(f"<0x{b:02X}>")
        if isinstance(tid, int):
            add_id(tid)

    # 3. Tokens from edge_bundle_v2/vocab_edge.json
    if os.path.exists(vocab_edge_path):
        with open(vocab_edge_path, encoding="utf-8") as f:
            ve = json.load(f)
        for piece in ve.values():
            tid = tok.convert_tokens_to_ids(piece)
            if isinstance(tid, int):
                add_id(tid)

    # 4. Additional Vietnamese / ASCII punctuation tokens from Gemma-3 vocab up to max_vocab
    vi_chars = set("àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
                   "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ")
    for tid in range(min(len(tok), vocab_limit)):
        if len(keep) >= max_vocab:
            break
        if tid in seen:
            continue
        piece = tok.convert_ids_to_tokens(tid)
        if piece and (any(c in vi_chars for c in piece) or (len(piece) <= 4 and piece.isascii())):
            add_id(tid)

    return keep[:max_vocab]


def _gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return out * (1.0 + weight)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class Gemma3StepONNX(nn.Module):
    """Single-step Gemma-3-1B wrapper with static KV cache [26, 1, 1, MAX_CTX, 256] for ONNX."""

    def __init__(self, llm):
        super().__init__()
        m = llm.model
        cfg = llm.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.attn_scale = cfg.query_pre_attn_scalar ** -0.5

        self.layers = m.layers
        self.norm_w = m.norm.weight
        self.lm_head = llm.lm_head

        # Precompute RoPE cos/sin tables [MAX_CTX, head_dim] for local (10k) and full (1M)
        pos = torch.arange(MAX_CTX, dtype=torch.float32)
        for name, theta in [("local", 10000.0), ("global", 1000000.0)]:
            inv_freq = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            freqs = torch.outer(pos, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer(f"cos_{name}", emb.cos(), persistent=False)
            self.register_buffer(f"sin_{name}", emb.sin(), persistent=False)

        self.is_global = [lt == "full_attention" for lt in cfg.layer_types]
        self.register_buffer("ctx_range", torch.arange(MAX_CTX, dtype=torch.int64), persistent=False)

    def forward(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pos: torch.Tensor):
        # x: [1, 1, 1152], k_cache/v_cache: [26, 1, 1, MAX_CTX, 256], pos: [1] (int64)
        mask_1d = (self.ctx_range <= pos[0]).to(torch.float32)
        attn_mask = (1.0 - mask_1d) * -1e4  # [MAX_CTX]
        attn_mask = attn_mask.view(1, 1, 1, MAX_CTX)
        write_mask = (self.ctx_range == pos[0]).to(torch.float32).view(1, 1, 1, MAX_CTX, 1)

        new_ks = []
        new_vs = []
        h = x
        for i in range(self.n_layers):
            layer = self.layers[i]
            residual = h
            h_norm = _gemma_rms_norm(h, layer.input_layernorm.weight, self.eps)

            attn = layer.self_attn
            q = attn.q_proj(h_norm).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(h_norm).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

            q = _gemma_rms_norm(q, attn.q_norm.weight, self.eps)
            k = _gemma_rms_norm(k, attn.k_norm.weight, self.eps)

            cos_tbl = self.cos_global if self.is_global[i] else self.cos_local
            sin_tbl = self.sin_global if self.is_global[i] else self.sin_local
            cos_p = cos_tbl[pos[0]].view(1, 1, 1, self.head_dim)
            sin_p = sin_tbl[pos[0]].view(1, 1, 1, self.head_dim)

            q = q * cos_p + _rotate_half(q) * sin_p
            k = k * cos_p + _rotate_half(k) * sin_p

            k_layer = k_cache[i : i + 1] * (1.0 - write_mask) + k.unsqueeze(0) * write_mask
            v_layer = v_cache[i : i + 1] * (1.0 - write_mask) + v.unsqueeze(0) * write_mask
            new_ks.append(k_layer)
            new_vs.append(v_layer)

            # Repeat KV for 4 heads (1 -> 4)
            k_full = k_layer.squeeze(0).expand(1, self.n_heads, MAX_CTX, self.head_dim)
            v_full = v_layer.squeeze(0).expand(1, self.n_heads, MAX_CTX, self.head_dim)

            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.attn_scale + attn_mask
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_full).transpose(1, 2).reshape(1, 1, self.n_heads * self.head_dim)
            attn_out = attn.o_proj(ctx)
            attn_out = _gemma_rms_norm(attn_out, layer.post_attention_layernorm.weight, self.eps)
            h = residual + attn_out

            residual = h
            h_ff = _gemma_rms_norm(h, layer.pre_feedforward_layernorm.weight, self.eps)
            mlp = layer.mlp
            gate = F.gelu(mlp.gate_proj(h_ff), approximate="tanh")
            up = mlp.up_proj(h_ff)
            mlp_out = mlp.down_proj(gate * up)
            mlp_out = _gemma_rms_norm(mlp_out, layer.post_feedforward_layernorm.weight, self.eps)
            h = residual + mlp_out

        h = _gemma_rms_norm(h, self.norm_w, self.eps)
        logits = self.lm_head(h)[:, 0, :]
        return logits, torch.cat(new_ks, dim=0), torch.cat(new_vs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-vocab", type=int, default=16384)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    student_dir = os.path.join(args.cache_dir, "student_distill_v2")
    llm_dir = os.path.join(student_dir, "llm")
    vocab_edge_path = os.path.join(args.cache_dir, "edge_bundle_v2", "vocab_edge.json")

    tok = AutoTokenizer.from_pretrained(llm_dir)
    llm = AutoModelForCausalLM.from_pretrained(llm_dir, dtype=torch.float32, use_kernels=False).eval()

    # 1. Precompute constant prefix & suffix embeddings from FULL Gemma-3 embedding table
    emb_layer = llm.get_input_embeddings()
    with torch.no_grad():
        pref_ids = tok(TRANS_PREFIX, return_tensors="pt", add_special_tokens=True).input_ids
        suff_ids = tok(PROMPT_SUFFIX, return_tensors="pt", add_special_tokens=False).input_ids
        pref_emb = emb_layer(pref_ids)[0].float().numpy()  # [N_p, 1152]
        suff_emb = emb_layer(suff_ids)[0].float().numpy()  # [N_s, 1152]
    pref_emb.tofile(os.path.join(args.out_dir, "prefix_emb.bin"))
    suff_emb.tofile(os.path.join(args.out_dir, "suffix_emb.bin"))
    print(f"Saved prefix_emb {pref_emb.shape}, suffix_emb {suff_emb.shape}")

    # 2. Verify numerical equivalence vs HF Gemma3ForCausalLM BEFORE pruning
    wrapper_test = Gemma3StepONNX(llm).eval()
    with torch.no_grad():
        test_in = emb_layer(pref_ids[:, :1]).float()
        hf_logits = llm(inputs_embeds=test_in, use_cache=False).logits[:, 0, :]
        k0 = torch.zeros(26, 1, 1, MAX_CTX, 256, dtype=torch.float32)
        v0 = torch.zeros(26, 1, 1, MAX_CTX, 256, dtype=torch.float32)
        w_logits, _, _ = wrapper_test(test_in, k0, v0, torch.tensor([0], dtype=torch.int64))
        max_diff = (hf_logits - w_logits).abs().max().item()
        print(f"[Equivalence Check] max |HF - Wrapper| = {max_diff:.6f}")
        assert max_diff < 1e-3, f"Mismatch too large: {max_diff}"

    # 3. Prune vocab & save embedding table fp16
    keep_ids = build_gemma3_vocab_keep_ids(tok, vocab_edge_path, vocab_limit=emb_layer.weight.shape[0], max_vocab=args.max_vocab)
    keep_t = torch.tensor(keep_ids, dtype=torch.long)
    with torch.no_grad():
        pruned_emb_scaled = emb_layer(keep_t).float()  # includes Gemma3 scale!
        new_head = nn.Linear(llm.lm_head.in_features, len(keep_ids), bias=False)
        new_head.weight.data.copy_(llm.lm_head.weight.data[keep_t].float())
        llm.lm_head = new_head
    pruned_emb_scaled.half().numpy().tofile(os.path.join(args.out_dir, "embed_fp16.bin"))

    pieces = [tok.convert_ids_to_tokens(i) for i in keep_ids]
    eos_indices = [idx for idx, old_id in enumerate(keep_ids) if old_id in (1, 106, tok.eos_token_id)]
    vocab_meta = {
        "vocab_size": len(keep_ids),
        "n_prefix": int(pref_emb.shape[0]),
        "n_suffix": int(suff_emb.shape[0]),
        "hidden_size": 1152,
        "eos_indices": eos_indices,
        "pieces": pieces,
    }
    with open(os.path.join(args.out_dir, "vocab_v2.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_meta, f, ensure_ascii=False)
    print(f"Saved vocab_v2.json ({len(keep_ids)} tokens, eos_indices={eos_indices})")

    # 4. Export Gemma-3-1B ONNX & quantize INT8
    wrapper = Gemma3StepONNX(llm).eval()
    tmp_dir = os.path.join(args.out_dir, "_tmp_gemma")
    os.makedirs(tmp_dir, exist_ok=True)
    fp32_onnx = os.path.join(tmp_dir, "gemma_v2_fp32.onnx")
    int8_onnx = os.path.join(args.out_dir, "gemma_v2_int8.onnx")

    dummy_x = torch.randn(1, 1, 1152, dtype=torch.float32)
    dummy_k = torch.zeros(26, 1, 1, MAX_CTX, 256, dtype=torch.float32)
    dummy_v = torch.zeros(26, 1, 1, MAX_CTX, 256, dtype=torch.float32)
    dummy_pos = torch.tensor([0], dtype=torch.int64)

    print("Exporting gemma_v2_fp32.onnx...")
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_k, dummy_v, dummy_pos),
        fp32_onnx,
        input_names=["x", "k_cache", "v_cache", "pos"],
        output_names=["logits", "new_k_cache", "new_v_cache"],
        opset_version=17,
        dynamo=False,
    )
    print("Quantizing to gemma_v2_int8.onnx...")
    quantize_dynamic(fp32_onnx, int8_onnx, weight_type=QuantType.QInt8)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 5. Export Projector FP32 ONNX (clean, fast on CPU/NPU) & copy encoder.int8.onnx
    proj = AudioProjector(d_enc=512, d_llm=1152).eval().float()
    proj.load_state_dict(torch.load(os.path.join(student_dir, "projector.pt"), map_location="cpu", weights_only=True))
    p_wrap = _ProjectorWrapper(proj).eval()
    torch.onnx.export(
        p_wrap,
        (torch.randn(1, 16, 512),),
        os.path.join(args.out_dir, "projector_v2.onnx"),
        input_names=["audio_feats"],
        output_names=["audio_embeds"],
        dynamic_axes={"audio_feats": {1: "T_12_5"}, "audio_embeds": {1: "T_6_25"}},
        opset_version=17,
        dynamo=False,
    )
    shutil.copy2(os.path.join(args.cache_dir, "encoder.int8.onnx"), os.path.join(args.out_dir, "encoder.int8.onnx"))
    print("DONE! Android v2 bundle saved to:", args.out_dir)


if __name__ == "__main__":
    main()
