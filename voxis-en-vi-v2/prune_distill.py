"""Stage 3: Structured Pruning + ASR Warmup + Knowledge Distillation (Teacher 4B -> Student 1B).

Tự động tối ưu theo phần cứng:
- 1 GPU (Colab L4/T4): Cache top-64 logits của Teacher ra /tmp rồi giải phóng Teacher VRAM.
- Bước 1 (--warmup-asr): Đóng băng Student LLM, chỉ train AudioProjector trên English ASR để căn chỉnh không gian.
- Bước 2 (Distill): Mở khóa Student với mix_asr=0.25 (25% ASR chống quên audio + 75% Translate CE + Teacher KL).
"""
import argparse
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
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


def build_teacher(teacher_id: str, teacher_ckpt: str, dev: torch.device):
    t_llm = AutoModelForCausalLM.from_pretrained(teacher_id, device_map={"": dev.index or 0}, use_kernels=False)
    lora_dir = os.path.join(teacher_ckpt, "lora_adapter")
    if os.path.exists(lora_dir):
        t_llm = PeftModel.from_pretrained(t_llm, lora_dir)
    teacher = AsymmetricS2S(t_llm, d_enc=512, use_talker=False)
    teacher.projector.load_state_dict(torch.load(os.path.join(teacher_ckpt, "projector.pt"), map_location=dev, weights_only=True))
    teacher.projector.to(dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


@torch.no_grad()
def cache_teacher_topk(teacher, ds, tok, cache_dir: str, topk: int = 64):
    """Lưu top-K logits của Teacher cho từng mẫu để giải phóng 3.5 GB VRAM trên 1 GPU."""
    os.makedirs(cache_dir, exist_ok=True)
    collate_fn = make_collate_fn(tok, task="translate", mix_asr=0.0)
    for idx in tqdm(range(len(ds)), desc="Caching Teacher top-64 logits"):
        out_path = os.path.join(cache_dir, f"{idx:06d}.pt")
        if os.path.exists(out_path):
            continue
        batch = collate_fn([ds[idx]])
        with torch.amp.autocast("cuda", dtype=torch.float16):
            t_out = teacher(
                batch["audio_feats"], batch["audio_mask"],
                batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                suffix_ids=batch.get("suffix_ids"),
            )
            logits = t_out["logits"][0, t_out["prefix_len"] - 1 : -1, :]
            vals, inds = logits.topk(topk, dim=-1)
        torch.save({"vals": vals.half().cpu(), "inds": inds.to(torch.int32).cpu()}, out_path)


def make_adamw8bit(params, lr: float):
    try:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--student-id", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--prune-layers", type=int, default=0, help="0 = giữ nguyên 26 layers của 1B (~550MB INT4)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/voxis-v2/student_distill")
    ap.add_argument("--warmup-asr", type=int, default=1, help="Số epoch warmup Projector ASR (đóng băng LLM)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mix-asr", type=float, default=0.25)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--kd-cache-dir", default="/tmp/teacher_kd_cache")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    single_gpu = n_gpus <= 1
    t_dev = torch.device("cuda:0")
    s_dev = torch.device("cuda:1" if not single_gpu else "cuda:0")

    tok = AutoTokenizer.from_pretrained(args.student_id)
    ds = S2SV3Dataset(args.manifest, args.root, max_samples=args.max_samples)

    teacher = None
    if single_gpu:
        print("[1-GPU Mode] Caching Teacher top-64 logits first, then freeing Teacher VRAM...", flush=True)
        teacher = build_teacher(args.teacher_id, args.teacher_ckpt, t_dev)
        cache_teacher_topk(teacher, ds, tok, args.kd_cache_dir, topk=64)
        del teacher
        teacher = None
        torch.cuda.empty_cache()
    else:
        print(f"[2-GPU Mode] Teacher on {t_dev} | Student on {s_dev}", flush=True)
        teacher = build_teacher(args.teacher_id, args.teacher_ckpt, t_dev)

    s_llm = AutoModelForCausalLM.from_pretrained(args.student_id, dtype=torch.float32, use_kernels=False).to(s_dev)
    if args.prune_layers > 0:
        s_llm = prune_student_layers(s_llm, args.prune_layers)
    s_llm.gradient_checkpointing_enable()
    s_llm.enable_input_require_grads()
    student = AsymmetricS2S(s_llm, d_enc=512, use_talker=True).to(s_dev)

    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    T = args.temp
    indices = list(range(len(ds)))

    # --- Bước 1: Warmup AudioProjector trên ASR (đóng băng Student LLM) ---
    if args.warmup_asr > 0:
        for p in student.llm.parameters():
            p.requires_grad = False
        asr_collate = make_collate_fn(tok, task="asr", mix_asr=0.0)
        w_opt = make_adamw8bit(student.projector.parameters(), lr=2e-4)
        w_opt.zero_grad()
        for ep in range(args.warmup_asr):
            perm = torch.randperm(len(indices)).tolist()
            pbar = tqdm(range(0, len(perm), args.batch_size), desc=f"ASR Warmup Epoch {ep+1}")
            for step_idx, start in enumerate(pbar, 1):
                batch = asr_collate([ds[i] for i in perm[start : start + args.batch_size]])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_out = student(
                        batch["audio_feats"], batch["audio_mask"],
                        batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                        suffix_ids=batch.get("suffix_ids"),
                    )
                    loss = s_out["loss"] / args.grad_accum
                scaler.scale(loss).backward()
                if step_idx % args.grad_accum == 0 or step_idx == len(pbar):
                    scaler.unscale_(w_opt)
                    torch.nn.utils.clip_grad_norm_(student.projector.parameters(), 1.0)
                    scaler.step(w_opt)
                    scaler.update()
                    w_opt.zero_grad()
                    pbar.set_postfix(asr_loss=f"{loss.item() * args.grad_accum:.3f}")
        for p in student.llm.parameters():
            p.requires_grad = True
        del w_opt
        torch.cuda.empty_cache()

    # --- Bước 2: Distill + Multi-task (mix_asr=0.25 chống quên audio) ---
    opt = make_adamw8bit(student.parameters(), lr=args.lr)
    asr_collate = make_collate_fn(tok, task="asr", mix_asr=0.0)
    trans_collate = make_collate_fn(tok, task="translate", mix_asr=0.0)
    opt.zero_grad()

    for ep in range(args.epochs):
        perm = torch.randperm(len(indices)).tolist()
        pbar = tqdm(range(0, len(perm), args.batch_size), desc=f"Distill Epoch {ep+1}")
        for step_idx, start in enumerate(pbar, 1):
            b_idx = perm[start : start + args.batch_size]
            is_asr = args.mix_asr > 0 and random.random() < args.mix_asr

            if is_asr:
                batch = asr_collate([ds[i] for i in b_idx])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_out = student(
                        batch["audio_feats"], batch["audio_mask"],
                        batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                        suffix_ids=batch.get("suffix_ids"),
                    )
                    ce_loss = s_out["loss"]
                    kl_loss = ce_loss.new_zeros(())
                    loss = ce_loss / args.grad_accum
            else:
                batch = trans_collate([ds[i] for i in b_idx])
                if single_gpu:
                    kd_items = [torch.load(os.path.join(args.kd_cache_dir, f"{i:06d}.pt"), map_location="cpu", weights_only=True) for i in b_idx]
                    l_max = batch["target_ids"].shape[1]
                    t_vals = torch.zeros(len(b_idx), l_max, 64, device=s_dev, dtype=torch.float16)
                    t_inds = torch.zeros(len(b_idx), l_max, 64, device=s_dev, dtype=torch.long)
                    for j, kd in enumerate(kd_items):
                        ll = min(l_max, kd["vals"].shape[0])
                        t_vals[j, :ll] = kd["vals"][:ll].to(s_dev)
                        t_inds[j, :ll] = kd["inds"][:ll].long().to(s_dev)

                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_out = student(
                            batch["audio_feats"], batch["audio_mask"],
                            batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                            mimi_codes=batch["mimi_codes"], suffix_ids=batch.get("suffix_ids"),
                        )
                        ce_loss = s_out["loss"]
                        s_logits = s_out["logits"][:, s_out["prefix_len"] - 1 : -1, :]
                        mask_2d = batch["target_labels"].to(s_dev) != -100
                        s_gathered = s_logits.gather(-1, t_inds)[mask_2d]
                        t_sel = t_vals[mask_2d]
                        del s_logits, t_vals, t_inds
                        if s_gathered.numel() > 0:
                            kl_loss = F.kl_div(F.log_softmax(s_gathered / T, dim=-1), F.softmax(t_sel / T, dim=-1), reduction="batchmean") * (T * T)
                        else:
                            kl_loss = ce_loss.new_zeros(())
                        loss = ((1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kl_loss) / args.grad_accum
                else:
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
                            mimi_codes=batch["mimi_codes"], suffix_ids=batch.get("suffix_ids"),
                        )
                        ce_loss = s_out["loss"]
                        s_logits = s_out["logits"][:, s_out["prefix_len"] - 1 : -1, :]
                        mask_2d = batch["target_labels"].to(s_dev) != -100
                        v_min = min(s_logits.shape[-1], t_logits.shape[-1])
                        s_valid = s_logits[..., :v_min][mask_2d]
                        t_valid = t_logits[..., :v_min][mask_2d]
                        del t_logits, s_logits
                        if s_valid.numel() > 0:
                            kl_loss = F.kl_div(F.log_softmax(s_valid / T, dim=-1), F.softmax(t_valid / T, dim=-1), reduction="batchmean") * (T * T)
                        else:
                            kl_loss = ce_loss.new_zeros(())
                        loss = ((1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kl_loss) / args.grad_accum

            scaler.scale(loss).backward()
            if step_idx % args.grad_accum == 0 or step_idx == len(pbar):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                pbar.set_postfix(ce=f"{ce_loss.item():.3f}", kl=f"{kl_loss.item():.3f}")

    student.llm.save_pretrained(os.path.join(args.out_dir, "llm"))
    tok.save_pretrained(os.path.join(args.out_dir, "llm"))
    torch.save(student.projector.state_dict(), os.path.join(args.out_dir, "projector.pt"))
    if student.talker is not None:
        torch.save(student.talker.state_dict(), os.path.join(args.out_dir, "talker.pt"))
    print(f"[Saved Distilled Student] {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
