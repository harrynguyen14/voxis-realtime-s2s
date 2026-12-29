"""Stage 3: Structured Pruning + Multi-level Knowledge Distillation (Teacher 4B -> Student 1B/Pruned).

Tối ưu cho Kaggle 2x T4:
- GPU 0 (cuda:0): Teacher Gemma-3-4B-IT (4-bit, frozen)
- GPU 1 (cuda:1): Student Gemma-3-1B-IT (hoặc bản prune layer), nếu chỉ có 1 GPU thì tự fallback cuda:0.
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def prune_student_layers(llm, keep_layers: int):
    """Cắt tỉa đều các Transformer layers của Student (giữ lớp đầu & cuối để bảo toàn biểu diễn)."""
    layers = llm.model.layers if hasattr(llm, "model") and hasattr(llm.model, "layers") else llm.language_model.model.layers
    total = len(layers)
    if keep_layers <= 0 or keep_layers >= total:
        return llm
    indices = torch.linspace(0, total - 1, steps=keep_layers).round().long().tolist()
    pruned = nn.ModuleList([layers[i] for i in indices])
    for new_idx, layer in enumerate(pruned):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
    if hasattr(llm, "model") and hasattr(llm.model, "layers"):
        llm.model.layers = pruned
    else:
        llm.language_model.model.layers = pruned
    llm.config.num_hidden_layers = keep_layers
    if hasattr(llm.config, "layer_types") and llm.config.layer_types is not None:
        llm.config.layer_types = [llm.config.layer_types[i] for i in indices]
    print(f"[Pruned Student] {total} layers -> {keep_layers} layers (indices={indices})", flush=True)
    return llm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--teacher-ckpt", required=True, help="Thư mục checkpoint Teacher (có projector.pt + lora_adapter)")
    ap.add_argument("--student-id", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--prune-layers", type=int, default=18, help="Số layer giữ lại (0 = không cắt, 26 gốc -> 18 ~ 700M)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="/kaggle/working/student_v3_distill")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_dev = torch.device("cuda:0")
    s_dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    print(f"Teacher on {t_dev} | Student on {s_dev}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.student_id)

    # 1. Load Teacher (frozen 4-bit)
    t_llm = AutoModelForCausalLM.from_pretrained(args.teacher_id, device_map={"": 0}, use_kernels=False)
    lora_dir = os.path.join(args.teacher_ckpt, "lora_adapter")
    if os.path.exists(lora_dir):
        t_llm = PeftModel.from_pretrained(t_llm, lora_dir)
    teacher = AsymmetricS2S(t_llm, d_enc=512, use_talker=False)
    teacher.projector.load_state_dict(torch.load(os.path.join(args.teacher_ckpt, "projector.pt"), map_location=t_dev, weights_only=True))
    teacher.projector.to(t_dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # 2. Load & Prune Student (FP32 master weights cho GradScaler + autocast FP16, bật gradient checkpointing)
    s_llm = AutoModelForCausalLM.from_pretrained(args.student_id, dtype=torch.float32, use_kernels=False).to(s_dev)
    if args.prune_layers > 0:
        s_llm = prune_student_layers(s_llm, args.prune_layers)
    s_llm.gradient_checkpointing_enable()
    s_llm.enable_input_require_grads()
    student = AsymmetricS2S(s_llm, d_enc=512, use_talker=True).to(s_dev)

    ds = S2SV3Dataset(args.manifest, args.root, max_samples=args.max_samples)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate_fn(tok, task="translate", mix_asr=0.25))

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(student.parameters(), lr=args.lr, weight_decay=0.01)
        print("[Optimizer] Using bnb.optim.AdamW8bit", flush=True)
    except Exception:
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    T = args.temp

    opt.zero_grad()
    for ep in range(args.epochs):
        pbar = tqdm(dl, desc=f"Distill Epoch {ep+1}")
        for step, batch in enumerate(pbar, 1):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                t_out = teacher(
                    batch["audio_feats"], batch["audio_mask"],
                    batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                    suffix_ids=batch.get("suffix_ids"),
                )
                t_logits = t_out["logits"][:, t_out["prefix_len"] - 1 : -1, :].to(s_dev)
                del t_out

            with torch.amp.autocast("cuda", dtype=torch.float16):
                s_out = student(
                    batch["audio_feats"], batch["audio_mask"],
                    batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                    mimi_codes=batch["mimi_codes"],
                    suffix_ids=batch.get("suffix_ids"),
                )
                ce_loss = s_out["loss"]
                s_logits = s_out["logits"][:, s_out["prefix_len"] - 1 : -1, :]

                mask_2d = batch["target_labels"].to(s_dev) != -100
                v_min = min(s_logits.shape[-1], t_logits.shape[-1])
                s_valid = s_logits[..., :v_min][mask_2d]
                t_valid = t_logits[..., :v_min][mask_2d]
                del t_logits, s_logits
                if s_valid.numel() > 0:
                    s_logp = F.log_softmax(s_valid / T, dim=-1)
                    t_prob = F.softmax(t_valid / T, dim=-1)
                    kl_loss = F.kl_div(s_logp, t_prob, reduction="batchmean") * (T * T)
                else:
                    kl_loss = ce_loss.new_zeros(())

                loss = ((1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kl_loss) / args.grad_accum

            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                pbar.set_postfix(ce=f"{ce_loss.item():.3f}", kl=f"{kl_loss.item():.3f}")

    # Save Student
    student.llm.save_pretrained(os.path.join(args.out_dir, "llm"))
    tok.save_pretrained(os.path.join(args.out_dir, "llm"))
    torch.save(student.projector.state_dict(), os.path.join(args.out_dir, "projector.pt"))
    if student.talker is not None:
        torch.save(student.talker.state_dict(), os.path.join(args.out_dir, "talker.pt"))
    print(f"[Saved Distilled Student] {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
