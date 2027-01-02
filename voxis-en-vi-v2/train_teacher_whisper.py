"""Teacher Pro (Hướng B): Whisper-Large-v3-turbo Encoder (frozen, FP16) + Gemma-3-4B QLoRA.

Dùng riêng cho Teacher trên GPU để kéo ASR WER từ 11.41% xuống ~3-5% và chrF lên 54-58+.
Hỗ trợ 2 nguồn dữ liệu audio:
1. FLEURS train (raw .wav trực tiếp).
2. en-vi-grounded-v2 shards từ huybik/hibiki-zero-vi-full-sft (decode Mimi GPU -> wav 16kHz).
"""
import argparse
import json
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel
from tqdm import tqdm

from audio_encoder import load_wav_16k

WHISPER_ID = "openai/whisper-large-v3-turbo"
ASR_PREFIX = "<start_of_turn>user\nTranscribe the following English speech:\n"
TRANS_PREFIX = "<start_of_turn>user\nTranslate the following English speech into natural Vietnamese:\n"
PROMPT_SUFFIX = "<end_of_turn>\n<start_of_turn>model\n"


class WhisperProjector(nn.Module):
    """Nén Whisper 50 Hz (d=1280) -> 12.5 Hz (4x downsample) rồi chiếu sang d_llm=2560."""

    def __init__(self, d_enc: int = 1280, d_llm: int = 2560):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d_enc, d_enc, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(d_enc, d_enc, kernel_size=3, stride=2, padding=1),
        )
        self.norm = nn.RMSNorm(d_enc)
        self.fc1 = nn.Linear(d_enc, d_llm, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_llm, d_llm, bias=False)
        self.out_norm = nn.RMSNorm(d_llm)

    def forward(self, feats: torch.Tensor, mask: torch.Tensor | None = None):
        x = self.conv(feats.float().transpose(1, 2)).transpose(1, 2)
        x = self.out_norm(self.fc2(self.act(self.fc1(self.norm(x)))))
        if mask is not None:
            m = F.avg_pool1d(mask.float().unsqueeze(1), kernel_size=4, stride=4, ceil_mode=True).squeeze(1)
            m = (m > 0).long()[:, : x.shape[1]]
            if m.shape[1] < x.shape[1]:
                m = F.pad(m, (0, x.shape[1] - m.shape[1]))
        else:
            m = torch.ones(x.shape[0], x.shape[1], dtype=torch.long, device=x.device)
        return x, m


class WhisperTeacher(nn.Module):
    def __init__(self, llm, d_enc: int = 1280):
        super().__init__()
        self.llm = llm
        d_llm = llm.config.hidden_size if hasattr(llm.config, "hidden_size") else llm.config.text_config.hidden_size
        self.projector = WhisperProjector(d_enc=d_enc, d_llm=d_llm)

    def build_inputs(self, feats, feat_mask, prompt_ids, suffix_ids, target_ids=None, target_labels=None):
        emb = self.llm.get_input_embeddings()
        dev = emb.weight.device
        dtype = emb.weight.dtype

        aud_emb, aud_mask = self.projector(feats.to(dev), feat_mask.to(dev))
        aud_emb = aud_emb.to(dtype)

        prm_emb = emb(prompt_ids.to(dev))
        suf_emb = emb(suffix_ids.to(dev))
        parts_e = [prm_emb, aud_emb, suf_emb]
        parts_m = [torch.ones_like(prompt_ids, device=dev), aud_mask, torch.ones_like(suffix_ids, device=dev)]
        prefix_len = sum(p.shape[1] for p in parts_e)

        if target_ids is not None:
            parts_e.append(emb(target_ids.to(dev)))
            parts_m.append((target_labels.to(dev) != -100).long())

        inputs_embeds = torch.cat(parts_e, dim=1)
        attn_mask = torch.cat(parts_m, dim=1)
        labels = None
        if target_labels is not None:
            ignore_p = torch.full((feats.shape[0], prefix_len), -100, dtype=torch.long, device=dev)
            labels = torch.cat([ignore_p, target_labels.to(dev)], dim=1)
        return inputs_embeds, attn_mask, labels

    def forward(self, feats, feat_mask, prompt_ids, suffix_ids, target_ids, target_labels):
        ie, am, lb = self.build_inputs(feats, feat_mask, prompt_ids, suffix_ids, target_ids, target_labels)
        return self.llm(inputs_embeds=ie, attention_mask=am, labels=lb, use_cache=False)

    @torch.no_grad()
    def generate_text(self, feats, feat_mask, prompt_ids, suffix_ids, tok, max_new_tokens: int = 160):
        ie, am, _ = self.build_inputs(feats, feat_mask, prompt_ids, suffix_ids)
        out_ids = self.llm.generate(
            inputs_embeds=ie,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            eos_token_id=[tok.eos_token_id, 106],
        )
        return [tok.decode(seq, skip_special_tokens=True).strip() for seq in out_ids]


@torch.no_grad()
def encode_wavs_whisper(w_enc, feat_ext, wavs_16k: list[torch.Tensor], dev: torch.device):
    """wavs_16k: list of 1D float32 tensors on CPU -> feats [B, T_50, 1280], mask [B, T_50]."""
    arrs = [w.numpy() for w in wavs_16k]
    t_50s = [min(1500, max(1, int(round(len(a) / 16000.0 * 50)))) for a in arrs]
    t_max = max(t_50s)
    inp = feat_ext(arrs, sampling_rate=16000, return_tensors="pt").input_features.to(dev, dtype=torch.float16)
    hidden = w_enc(inp).last_hidden_state[:, :t_max, :].float()  # [B, t_max, 1280]
    mask = torch.zeros(len(arrs), t_max, dtype=torch.long)
    for i, tl in enumerate(t_50s):
        mask[i, :tl] = 1
    return hidden.cpu(), mask


def upload_ckpt_hf(step_dir: str, hf_repo: str, sub: str):
    if not hf_repo:
        return
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        return
    try:
        api = HfApi(token=tok)
        api.upload_folder(
            folder_path=step_dir,
            path_in_repo=f"{sub}/{os.path.basename(step_dir)}",
            repo_id=hf_repo,
            repo_type="model",
        )
        print(f"[HF Uploaded] {step_dir} -> {hf_repo}/{sub}/{os.path.basename(step_dir)}", flush=True)
    except Exception as e:
        print(f"[HF Upload WARN] {e}", flush=True)


def save_ckpt(model, out_dir: str, step: int, hf_repo: str, stage: int):
    step_dir = os.path.join(out_dir, f"step_{step}")
    os.makedirs(step_dir, exist_ok=True)
    torch.save(model.projector.state_dict(), os.path.join(step_dir, "projector.pt"))
    if isinstance(model.llm, PeftModel):
        model.llm.save_pretrained(os.path.join(step_dir, "lora_adapter"))
    print(f"[Saved] {step_dir}", flush=True)
    upload_ckpt_hf(step_dir, hf_repo, f"teacher_whisper_s{stage}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSONL có 'audio', 'src_text', 'vi_text'")
    ap.add_argument("--base-llm", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--out-dir", default="/kaggle/working/teacher_whisper")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--init-dir", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--mix-asr", type=float, default=0.25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--hf-repo", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    enc_dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")

    feat_ext = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.float16).encoder.to(enc_dev).eval()
    for p in w_enc.parameters():
        p.requires_grad = False
    print(f"[Whisper Encoder] loaded on {enc_dev}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_llm)
    llm = AutoModelForCausalLM.from_pretrained(args.base_llm, device_map={"": 0}, use_kernels=False)
    if args.stage == 1:
        for p in llm.parameters():
            p.requires_grad = False
        llm.gradient_checkpointing_enable()
        llm.enable_input_require_grads()
    else:
        llm.gradient_checkpointing_enable()
        llm.enable_input_require_grads()
        lora_dir = os.path.join(args.init_dir, "lora_adapter") if args.init_dir else ""
        if lora_dir and os.path.exists(lora_dir):
            llm = PeftModel.from_pretrained(llm, lora_dir, is_trainable=True)
            print(f"[Resumed LoRA] {lora_dir}", flush=True)
        else:
            cfg = LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            llm = get_peft_model(llm, cfg)

    model = WhisperTeacher(llm, d_enc=1280)
    proj_dev = llm.get_input_embeddings().weight.device
    if args.init_dir and os.path.exists(os.path.join(args.init_dir, "projector.pt")):
        model.projector.load_state_dict(torch.load(os.path.join(args.init_dir, "projector.pt"), map_location=proj_dev, weights_only=True))
        print(f"[Loaded Projector] {args.init_dir}/projector.pt", flush=True)
    model.projector.to(proj_dev)

    with open(args.manifest, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    suff_ids = tok(PROMPT_SUFFIX, add_special_tokens=False).input_ids
    trans_p_ids = tok(TRANS_PREFIX, add_special_tokens=True).input_ids
    asr_p_ids = tok(ASR_PREFIX, add_special_tokens=True).input_ids

    g_step = 0
    opt.zero_grad()
    for ep in range(args.epochs):
        random.shuffle(rows)
        pbar = tqdm(range(0, len(rows), args.batch_size), desc=f"WhisperTeacher S{args.stage} Ep{ep+1}")
        for step_i, start in enumerate(pbar, 1):
            batch = rows[start : start + args.batch_size]
            wavs = [load_wav_16k(r["audio"]).squeeze(0) for r in batch]
            feats, fmask = encode_wavs_whisper(w_enc, feat_ext, wavs, enc_dev)

            use_asr = (args.stage == 1) or (args.mix_asr > 0 and random.random() < args.mix_asr)
            if use_asr and all(r.get("src_text", "").strip() for r in batch):
                p_ids = trans_p_ids if False else asr_p_ids
                tgts = [r["src_text"].strip() for r in batch]
            else:
                p_ids = trans_p_ids
                tgts = [r["vi_text"].strip() for r in batch]

            seqs = [tok(t, add_special_tokens=False).input_ids[:159] + [eos_id] for t in tgts]
            l_max = max(len(s) for s in seqs)
            tgt_ids = torch.full((len(batch), l_max), pad_id, dtype=torch.long)
            tgt_lbs = torch.full((len(batch), l_max), -100, dtype=torch.long)
            for j, seq in enumerate(seqs):
                tgt_ids[j, : len(seq)] = torch.tensor(seq)
                tgt_lbs[j, : len(seq)] = torch.tensor(seq)

            prompt_t = torch.tensor(p_ids, dtype=torch.long).unsqueeze(0).expand(len(batch), -1)
            suffix_t = torch.tensor(suff_ids, dtype=torch.long).unsqueeze(0).expand(len(batch), -1)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(feats, fmask, prompt_t, suffix_t, tgt_ids, tgt_lbs)
                loss = out.loss / args.grad_accum

            scaler.scale(loss).backward()
            if step_i % args.grad_accum == 0 or step_i == len(pbar):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                g_step += 1
                pbar.set_postfix(loss=f"{loss.item() * args.grad_accum:.3f}")
                if args.save_every > 0 and g_step % args.save_every == 0:
                    save_ckpt(model, args.out_dir, g_step, args.hf_repo, args.stage)

    save_ckpt(model, args.out_dir, g_step, args.hf_repo, args.stage)


if __name__ == "__main__":
    main()
