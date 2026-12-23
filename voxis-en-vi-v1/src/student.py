"""EN->VI student LM (docs/S2S_STUDENT_LM.md §1): moshi LMModel, ~160M.

Streams: text (student ids, see cache.py `ids`), 8 Vietnamese target codebooks (predicted),
8 English source codebooks (input only). Same delays as the teacher so KL lines up token by token.
audio_heads="parallel" (§5b): no depformer, one linear head per target codebook on the temporal output, all 8
in one pass; target delays become a staircase 0..7 so codebook k-1 of a frame is already an input when k is made.
  python student.py   # builds both full-size variants on CPU, prints parameter counts, one forward each
"""
import json
import os

import torch
import torch.nn as nn
from moshi.models.lm import LMGen, LMModel
from moshi.utils.compile import CUDAGraphed
from moshi.utils.sampling import sample_token

N_CB = 8
DELAYS = [0] + [0] + [2] * (N_CB - 1) + [0] + [2] * (N_CB - 1)  # text, vi target, en source
PARALLEL_DELAYS = [0] + list(range(N_CB)) + [0] + [2] * (N_CB - 1)  # huybik student_heads14


def resolve_dtype(name="auto", device="cuda"):
    """Pick bf16 on Ampere+/Ada/Blackwell CUDA GPUs (A100/L4/G4), fp16 on T4, fp32 on CPU."""
    if isinstance(name, torch.dtype):
        return name
    dev = torch.device(device)
    if name == "auto":
        if dev.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def setup_cuda():
    """Enable TF32 matmul/cuDNN on Ampere+ GPUs (free speedup on Colab L4/A100/G4; no-op on T4/CPU)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class ParallelLM(LMModel):
    """LMModel without depformer: self.linears[k] (dim -> card) reads transformer_out directly.

    When dcmd_bridge=True (DCMD-Bridge, arXiv 2025/2026), a lightweight stateless single-frame
    adapter conditions cb2..cb8 on cb1's semantic embedding in one static forward pass.
    When codebook_mixer=True, upgrades that adapter to a 1-layer Transformer mixer (seq_len=8, d=512)
    so all 8 codebooks exchange context in one static pass (~0.5ms on mobile).
    """

    def __init__(self, dcmd_bridge=False, codebook_mixer=False, **kw):
        super().__init__(**{**kw, "depformer_dim": kw["dim"], "depformer_num_layers": 0,
                            "depformer_weights_per_step": False, "depformer_weights_per_step_schedule": None})
        self.depformer = self.depformer_in = self.depformer_emb = self.depformer_text_emb = self.depformer_norms = None
        self.dcmd_bridge = bool(dcmd_bridge)
        self.codebook_mixer = bool(codebook_mixer)
        dim = kw["dim"]
        dev, dt = kw.get("device", "cpu"), kw.get("dtype", torch.float32)
        if self.codebook_mixer:
            d_mix = 512
            self.bridge_emb = nn.Embedding(self.card + 1, d_mix, device=dev, dtype=dt)
            self.mixer_in = nn.Linear(dim, d_mix, device=dev, dtype=dt)
            self.mixer_slots = nn.Parameter(torch.zeros(N_CB, d_mix, device=dev, dtype=dt))
            nn.init.normal_(self.mixer_slots, std=0.02)
            self.mixer_layer = nn.TransformerEncoderLayer(
                d_model=d_mix, nhead=4, dim_feedforward=1024, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True, device=dev, dtype=dt,
            )
            self.mixer_out = nn.Linear(d_mix, dim, device=dev, dtype=dt)
            nn.init.zeros_(self.mixer_out.weight)
            nn.init.zeros_(self.mixer_out.bias)
        elif self.dcmd_bridge:
            self.bridge_emb = nn.Embedding(self.card + 1, 256, device=dev, dtype=dt)
            self.bridge_proj = nn.Sequential(
                nn.Linear(dim + 256, 512, device=dev, dtype=dt),
                nn.SiLU(),
                nn.Linear(512, (N_CB - 1) * dim, device=dev, dtype=dt),
            )
            nn.init.zeros_(self.bridge_proj[-1].weight)
            nn.init.zeros_(self.bridge_proj[-1].bias)

    def _bridge_rest_logits(self, transformer_out, cb1_emb):
        b, t, dim = transformer_out.shape
        if self.codebook_mixer:
            h0 = self.mixer_in(transformer_out)  # [B, T, 512]
            x = h0[:, :, None, :] + self.mixer_slots[None, None, :, :]  # [B, T, 8, 512]
            x = torch.cat([x[:, :, :1, :] + cb1_emb[:, :, None, :], x[:, :, 1:, :]], dim=2)
            y = self.mixer_layer(x.reshape(b * t, N_CB, -1)).view(b, t, N_CB, -1)
            delta = self.mixer_out(y[:, :, 1:, :])  # [B, T, 7, dim]
            return [self.linears[k](transformer_out + delta[:, :, k - 1]) for k in range(1, N_CB)]
        delta = self.bridge_proj(torch.cat([transformer_out, cb1_emb], -1)).view(b, t, N_CB - 1, dim)
        return [self.linears[k](transformer_out + delta[:, :, k - 1]) for k in range(1, N_CB)]

    def forward_depformer_training(self, sequence, transformer_out):
        cb1_logits = self.linears[0](transformer_out)
        if not (self.dcmd_bridge or self.codebook_mixer):
            return torch.stack([cb1_logits] + [lin(transformer_out) for lin in self.linears[1:]], 1)  # [B, K, T, card]
        cb1_probs = cb1_logits.float().softmax(-1).to(self.bridge_emb.weight.dtype)
        cb1_emb = cb1_probs @ self.bridge_emb.weight[:self.card]
        return torch.stack([cb1_logits] + self._bridge_rest_logits(transformer_out, cb1_emb), 1)


class ParallelLMGen(LMGen):
    """LMGen whose per-frame audio step samples the 8 parallel heads at once (no CFG)."""

    def _init_streaming_state(self, batch_size):
        assert self.cfg_coef == 1.0
        state = super()._init_streaming_state(batch_size)
        state.graphed_depth = CUDAGraphed(self.depformer_step, disable=self.lm_model.device.type != "cuda")
        return state

    def depformer_step(self, text_token, transformer_out):
        lm = self.lm_model
        if not (getattr(lm, "dcmd_bridge", False) or getattr(lm, "codebook_mixer", False)):
            logits = lm.forward_depformer_training(None, transformer_out)  # [B, K, 1, card]
            return sample_token(logits.float(), self.use_sampling, self.temp, self.top_k)[:, :, 0]
        cb1_logits = lm.linears[0](transformer_out)[:, None]  # [B, 1, 1, card]
        cb1_tok = sample_token(cb1_logits.float(), self.use_sampling, self.temp, self.top_k)[:, 0, 0]  # [B]
        cb1_emb = lm.bridge_emb(cb1_tok.clamp(0, lm.card))[:, None]  # [B, 1, 256]
        rest_logits = torch.stack(lm._bridge_rest_logits(transformer_out, cb1_emb), 1)  # [B, K-1, 1, card]
        rest_tok = sample_token(rest_logits.float(), self.use_sampling, self.temp, self.top_k)[:, :, 0]
        return torch.cat([cb1_tok[:, None], rest_tok], 1)


def make_gen(lm, **kw):
    return (ParallelLMGen if isinstance(lm, ParallelLM) else LMGen)(lm, **kw)


def config(text_card, audio_heads="depformer", **over):
    c = dict(
        delays=DELAYS, n_q=2 * N_CB, dep_q=N_CB, card=2048, text_card=text_card, existing_text_padding_id=3,
        dim=768, num_heads=6, kv_repeat=2, num_layers=12,  # head_dim 128 and kv_repeat 2 as the teacher (prune.py)
        hidden_scale=4.125, gating="silu", norm="rms_norm_f32",
        positional_embedding="rope_concat", max_period=20000.0, context=750, causal=True, layer_scale=None,
        depformer_dim=512, depformer_num_heads=8, depformer_num_layers=4, depformer_pos_emb="none",
        depformer_norm="layer_norm", depformer_multi_linear=False, depformer_kv_repeat=1,
        # one shared weight set; weights_per_step only gives the streaming depformer its 8-slot cache
        depformer_weights_per_step=True, depformer_weights_per_step_schedule=[0] * N_CB)
    assert audio_heads in ("depformer", "parallel"), audio_heads
    if audio_heads == "parallel":
        c.update(audio_heads="parallel", delays=PARALLEL_DELAYS)  # depformer_* keys are ignored by ParallelLM
    return {**c, **over}


def text_table(ids_path, other=False):
    """Student text vocabulary: the cache's teacher ids (+1 "other" bucket if G0 asked for it)."""
    table = json.load(open(ids_path))["teacher_ids"]
    return table, len(table) + int(other)


def build(cfg, device="cpu", dtype=torch.float32):
    cfg = dict(cfg)
    cls = ParallelLM if cfg.pop("audio_heads", "depformer") == "parallel" else LMModel
    if cls is LMModel:
        cfg.pop("dcmd_bridge", None)
        cfg.pop("codebook_mixer", None)
    return cls(**cfg, device=device, dtype=dtype)


def save(path, lm, cfg, **extra):
    torch.save({"config": cfg, "state": lm.state_dict(), **extra}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load(path, device="cpu", dtype=torch.float32, dcmd_bridge=False, codebook_mixer=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    upgrading = False
    if codebook_mixer and not cfg.get("codebook_mixer", False):
        cfg["codebook_mixer"] = True
        upgrading = True
    elif dcmd_bridge and not cfg.get("dcmd_bridge", False):
        cfg["dcmd_bridge"] = True
        upgrading = True
    if upgrading:
        ck["config"] = cfg
    lm = build(cfg, device, dtype)
    lm.load_state_dict(ck["state"], strict=not upgrading)
    return lm, ck


if __name__ == "__main__":
    codes = torch.randint(0, 2048, (1, 1 + 2 * N_CB, 20))
    codes[:, 0] = torch.randint(0, 5076, (20,))
    n = {}
    for heads in ("depformer", "parallel"):
        cfg = config(5076, heads)
        lm = build(cfg)
        n[heads] = sum(p.numel() for p in lm.parameters()) / 1e6
        out = lm(codes)
        assert out.logits.shape == (1, N_CB, 20, 2048) and out.text_logits.shape == (1, 1, 20, 5076)
        # cb k is predicted for frames t < 20 - delay_k only, at the frame (not step) position
        assert (out.mask[0].sum(-1) == 20 - torch.tensor(cfg["delays"][1:1 + N_CB])).all()
        print(f"student {heads} ok: {n[heads]:.1f}M params")
    assert 120 < n["parallel"] < 130 and all(not k.startswith("depformer") for k in lm.state_dict())
    cfg_mix = config(5076, "parallel", codebook_mixer=True)
    lm_mix = build(cfg_mix)
    out_mix = lm_mix(codes)
    assert out_mix.logits.shape == (1, N_CB, 20, 2048)
    print(f"student parallel+mixer ok: {sum(p.numel() for p in lm_mix.parameters()) / 1e6:.1f}M params")
