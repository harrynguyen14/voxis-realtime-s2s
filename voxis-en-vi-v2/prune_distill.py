"""Stage 3: Structured Pruning + ASR Warmup + LoRA Knowledge Distillation (Teacher 4B -> Student 1B).

Dùng LoRA (r=32) trên Student 1B để bảo toàn tri thức dịch En->Vi gốc (44.18 chrF),
tránh catastrophic forgetting như full-parameter fine-tuning. Cuối cùng merge_and_unload() thành model chuẩn.
"""
import argparse
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def prune_student_layers(llm, keep_layers: int):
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
    print(f"[Pruned Student] {total} layers -> {keep_layers} layers", flush=True)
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
def cache_teacher_topk(teacher, ds, tok, cache_dir: str, topk: int = 64, batch_size: int = 16):
    os.makedirs(cache_dir, exist_ok=True)
    todo = [i for i in range(len(ds)) if not os.path.exists(os.path.join(cache_dir, f"{i:06d}.pt"))]
    if not todo:
        return
    collate_fn = make_collate_fn(tok, task="translate", mix_asr=0.0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pbar = tqdm(range(0, len(todo), batch_size), desc=f"Caching Teacher top-{topk} (bs={batch_size})")
    for start in pbar:
        b_idx = todo[start : start + batch_size]
        batch = collate_fn([ds[i] for i in b_idx])
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            t_out = teacher(
                batch["audio_feats"], batch["audio_mask"],
                batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                suffix_ids=batch.get("suffix_ids"),
            )
            logits = t_out["logits"][:, t_out["prefix_len"] - 1 : -1, :]
            vals, inds = logits.topk(topk, dim=-1)
        vals_cpu = vals.half().cpu()
        inds_cpu = inds.to(torch.int32).cpu()
        valid_lens = (batch["target_labels"] != -100).sum(dim=1).tolist()
        for j, idx in enumerate(b_idx):
            vl = valid_lens[j]
            torch.save(
                {"vals": vals_cpu[j, :vl].clone(), "inds": inds_cpu[j, :vl].clone()},
                os.path.join(cache_dir, f"{idx:06d}.pt"),
            )


def save_student(student, tok, out_dir: str, tag: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    if hasattr(student.llm, "peft_config"):
        student.llm.save_pretrained(os.path.join(out_dir, "lora_adapter"))
    torch.save(student.projector.state_dict(), os.path.join(out_dir, "projector.pt"))
    if student.talker is not None:
        torch.save(student.talker.state_dict(), os.path.join(out_dir, "talker.pt"))
    print(f"[Saved Student Checkpoint{f' ({tag})' if tag else ''}] {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--student-id", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--prune-layers", type=int, default=0)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="./out/student_distill")
    ap.add_argument("--warmup-asr", type=int, default=1, help="Số epoch warmup Projector ASR (đóng băng LLM)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mix-asr", type=float, default=0.25)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha-kd", type=float, default=0.5)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--kd-cache-dir", default="/tmp/teacher_kd_cache")
    ap.add_argument("--init-student", default="", help="Resume từ thư mục Student đã có lora_adapter/ + projector.pt")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    single_gpu = n_gpus <= 1
    t_dev = torch.device("cuda:0")
    s_dev = torch.device("cuda:1" if not single_gpu else "cuda:0")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.student_id)
    ds = S2SV3Dataset(args.manifest, args.root, max_samples=args.max_samples)

    teacher = None
    if single_gpu:
        print("[1-GPU Mode] Caching Teacher top-64 logits first...", flush=True)
        teacher = build_teacher(args.teacher_id, args.teacher_ckpt, t_dev)
        cache_teacher_topk(teacher, ds, tok, args.kd_cache_dir, topk=64)
        del teacher
        teacher = None
        torch.cuda.empty_cache()
    else:
        teacher = build_teacher(args.teacher_id, args.teacher_ckpt, t_dev)

    # Load Student ở BF16 (nếu L4) hoặc FP32+GradScaler (nếu T4), gắn LoRA r=32 chống quên
    s_llm = AutoModelForCausalLM.from_pretrained(
        args.student_id, dtype=torch.bfloat16 if use_bf16 else torch.float32, use_kernels=False
    ).to(s_dev)
    if args.prune_layers > 0:
        s_llm = prune_student_layers(s_llm, args.prune_layers)
    s_llm.gradient_checkpointing_enable()
    s_llm.enable_input_require_grads()
    init_lora = os.path.join(args.init_student, "lora_adapter") if args.init_student else ""
    if init_lora and os.path.exists(init_lora):
        s_llm = PeftModel.from_pretrained(s_llm, init_lora, is_trainable=True)
        print(f"[Resumed LoRA] {init_lora}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        s_llm = get_peft_model(s_llm, lora_cfg)
    student = AsymmetricS2S(s_llm, d_enc=512, use_talker=True).to(s_dev)
    if args.init_student:
        p_ckpt = os.path.join(args.init_student, "projector.pt")
        t_ckpt = os.path.join(args.init_student, "talker.pt")
        if os.path.exists(p_ckpt):
            student.projector.load_state_dict(torch.load(p_ckpt, map_location=s_dev, weights_only=True))
            print(f"[Resumed Projector] {p_ckpt}", flush=True)
        if student.talker is not None and os.path.exists(t_ckpt):
            student.talker.load_state_dict(torch.load(t_ckpt, map_location=s_dev, weights_only=True))

    scaler = None if use_bf16 else torch.amp.GradScaler("cuda", init_scale=1024.0)
    T = args.temp
    indices = list(range(len(ds)))

    def step_backward_opt(loss_val, opt_obj, params_list, do_step: bool):
        if scaler is not None:
            scaler.scale(loss_val).backward()
            if do_step:
                scaler.unscale_(opt_obj)
                torch.nn.utils.clip_grad_norm_(params_list, 1.0)
                scaler.step(opt_obj)
                scaler.update()
                opt_obj.zero_grad()
        else:
            loss_val.backward()
            if do_step:
                torch.nn.utils.clip_grad_norm_(params_list, 1.0)
                opt_obj.step()
                opt_obj.zero_grad()

    # --- Bước 1: Warmup AudioProjector trên ASR (đóng băng toàn bộ LoRA & LLM) ---
    if args.warmup_asr > 0:
        for p in student.llm.parameters():
            p.requires_grad = False
        asr_collate = make_collate_fn(tok, task="asr", mix_asr=0.0)
        proj_params = list(student.projector.parameters())
        w_opt = torch.optim.AdamW(proj_params, lr=2e-4, weight_decay=0.01)
        w_opt.zero_grad()
        for ep in range(args.warmup_asr):
            perm = torch.randperm(len(indices)).tolist()
            pbar = tqdm(range(0, len(perm), args.batch_size), desc=f"ASR Warmup Epoch {ep+1}")
            for step_idx, start in enumerate(pbar, 1):
                batch = asr_collate([ds[i] for i in perm[start : start + args.batch_size]])
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    s_out = student(
                        batch["audio_feats"], batch["audio_mask"],
                        batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                        suffix_ids=batch.get("suffix_ids"),
                    )
                    loss = s_out["loss"] / args.grad_accum
                do_step = (step_idx % args.grad_accum == 0 or step_idx == len(pbar))
                step_backward_opt(loss, w_opt, proj_params, do_step)
                if do_step:
                    pbar.set_postfix(asr_loss=f"{loss.item() * args.grad_accum:.3f}")
        for name, p in student.llm.named_parameters():
            if "lora_" in name:
                p.requires_grad = True
        del w_opt
        torch.cuda.empty_cache()
        save_student(student, tok, args.out_dir, tag="after_asr_warmup")

    # --- Bước 2: LoRA Distill + Multi-task (Projector LR 2x + Cosine Decay) ---
    proj_params = [p for p in student.projector.parameters() if p.requires_grad]
    other_params = [p for n, p in student.named_parameters() if p.requires_grad and not n.startswith("projector.")]
    trainable = proj_params + other_params
    opt = torch.optim.AdamW(
        [{"params": proj_params, "lr": args.lr * 2.0}, {"params": other_params, "lr": args.lr}],
        weight_decay=0.01,
    )
    total_opt_steps = max(1, (len(indices) // args.batch_size // args.grad_accum) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=args.lr * 0.1)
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
                with torch.amp.autocast("cuda", dtype=amp_dtype):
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
                    t_vals = torch.zeros(len(b_idx), l_max, 64, device=s_dev, dtype=amp_dtype)
                    t_inds = torch.zeros(len(b_idx), l_max, 64, device=s_dev, dtype=torch.long)
                    for j, kd in enumerate(kd_items):
                        ll = min(l_max, kd["vals"].shape[0])
                        t_vals[j, :ll] = kd["vals"][:ll].to(s_dev, amp_dtype)
                        t_inds[j, :ll] = kd["inds"][:ll].long().to(s_dev)

                    with torch.amp.autocast("cuda", dtype=amp_dtype):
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
                        kl_loss = F.kl_div(F.log_softmax(s_gathered / T, dim=-1), F.softmax(t_sel / T, dim=-1), reduction="batchmean") * (T * T) if s_gathered.numel() > 0 else ce_loss.new_zeros(())
                        loss = ((1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kl_loss) / args.grad_accum
                else:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        t_out = teacher(
                            batch["audio_feats"], batch["audio_mask"],
                            batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                            suffix_ids=batch.get("suffix_ids"),
                        )
                        t_logits = t_out["logits"][:, t_out["prefix_len"] - 1 : -1, :].to(s_dev)
                        del t_out

                    with torch.amp.autocast("cuda", dtype=amp_dtype):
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
                        kl_loss = F.kl_div(F.log_softmax(s_valid / T, dim=-1), F.softmax(t_valid / T, dim=-1), reduction="batchmean") * (T * T) if s_valid.numel() > 0 else ce_loss.new_zeros(())
                        loss = ((1.0 - args.alpha_kd) * ce_loss + args.alpha_kd * kl_loss) / args.grad_accum

            do_step = (step_idx % args.grad_accum == 0 or step_idx == len(pbar))
            step_backward_opt(loss, opt, trainable, do_step)
            if do_step:
                sched.step()
                pbar.set_postfix(ce=f"{ce_loss.item():.3f}", kl=f"{kl_loss.item():.3f}")

        save_student(student, tok, args.out_dir, tag=f"epoch_{ep+1}")

    # Merge LoRA thành model chuẩn trước khi lưu
    merged_llm = student.llm.merge_and_unload()
    merged_llm.save_pretrained(os.path.join(args.out_dir, "llm"))
    tok.save_pretrained(os.path.join(args.out_dir, "llm"))
    torch.save(student.projector.state_dict(), os.path.join(args.out_dir, "projector.pt"))
    if student.talker is not None:
        torch.save(student.talker.state_dict(), os.path.join(args.out_dir, "talker.pt"))
    print(f"[Saved Merged LoRA Student] {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
