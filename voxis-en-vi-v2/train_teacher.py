"""Stage 1 (Projector Alignment) & Stage 2 (QLoRA SFT + Talker) trên Kaggle 2x T4."""
import argparse
import glob
import os
import shutil
import torch
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def get_hf_token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            tok = ""
    return tok


def upload_ckpt_hf(step_dir: str, hf_repo: str, stage: int):
    if not hf_repo:
        return
    token = get_hf_token()
    if not token:
        print("[HF Upload skipped] HF_TOKEN not found in env or Kaggle Secrets.", flush=True)
        return
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=step_dir,
        path_in_repo=f"teacher_s{stage}/{os.path.basename(step_dir)}",
        repo_id=hf_repo,
        repo_type="model",
    )
    print(f"[HF Uploaded] {step_dir} -> {hf_repo}", flush=True)


def cleanup_old_ckpts(out_dir: str, keep_ckpts: int):
    if keep_ckpts <= 0:
        return
    ckpts = sorted(glob.glob(os.path.join(out_dir, "step_*")), key=lambda p: int(p.split("_")[-1]))
    for old_dir in ckpts[:-keep_ckpts]:
        shutil.rmtree(old_dir, ignore_errors=True)
        print(f"[Cleaned old checkpoint] {old_dir}", flush=True)


def save_ckpt(model: AsymmetricS2S, opt, scaler, out_dir: str, step: int, epoch: int, hf_repo: str = "", stage: int = 1, keep_ckpts: int = 2):
    step_dir = os.path.join(out_dir, f"step_{step}")
    os.makedirs(step_dir, exist_ok=True)
    torch.save(model.projector.state_dict(), os.path.join(step_dir, "projector.pt"))
    if model.talker is not None:
        torch.save(model.talker.state_dict(), os.path.join(step_dir, "talker.pt"))
    if isinstance(model.llm, PeftModel):
        model.llm.save_pretrained(os.path.join(step_dir, "lora_adapter"))
    torch.save(
        {"step": step, "epoch": epoch, "opt": opt.state_dict(), "scaler": scaler.state_dict()},
        os.path.join(step_dir, "trainer_state.pt"),
    )
    print(f"[Saved checkpoint] {step_dir}", flush=True)
    upload_ckpt_hf(step_dir, hf_repo, stage)
    cleanup_old_ckpts(out_dir, keep_ckpts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-id", default="unsloth/gemma-3-4b-it-bnb-4bit")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="/kaggle/working/teacher_v3")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--init-dir", default="", help="Load projector/lora từ Stage 1 hoặc checkpoint cũ để resume")
    ap.add_argument("--resume", action="store_true", help="Khôi phục cả optimizer/scaler/step/epoch từ --init-dir")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--keep-ckpts", type=int, default=2, help="Giữ tối đa N checkpoint mới nhất trên ổ đĩa tránh tràn 19.5GB")
    ap.add_argument("--mix-asr", type=float, default=0.25, help="Tỷ lệ trộn ASR ở Stage 2 để LLM không quên audio")
    ap.add_argument("--hf-repo", default="", help="Tự động đẩy mỗi checkpoint lên HF (vd: harryrobert/voxis-v1)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_id)
    llm = AutoModelForCausalLM.from_pretrained(
        args.teacher_id, device_map="auto", use_kernels=False
    )

    if args.stage == 1:
        for p in llm.parameters():
            p.requires_grad = False
        use_talker = False
    else:
        llm = prepare_model_for_kbit_training(llm, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        if args.init_dir and os.path.exists(os.path.join(args.init_dir, "lora_adapter")):
            llm = PeftModel.from_pretrained(llm, os.path.join(args.init_dir, "lora_adapter"), is_trainable=True)
        else:
            llm = get_peft_model(llm, lora_cfg)
        use_talker = True

    model = AsymmetricS2S(llm, d_enc=512, use_talker=use_talker)
    dev = llm.get_input_embeddings().weight.device
    model.projector.to(dev)
    if model.talker is not None:
        model.talker.to(dev)

    if args.init_dir and os.path.exists(os.path.join(args.init_dir, "projector.pt")):
        model.projector.load_state_dict(torch.load(os.path.join(args.init_dir, "projector.pt"), map_location=dev, weights_only=True))
    if model.talker is not None and args.init_dir and os.path.exists(os.path.join(args.init_dir, "talker.pt")):
        model.talker.load_state_dict(torch.load(os.path.join(args.init_dir, "talker.pt"), map_location=dev, weights_only=True))

    ds = S2SV3Dataset(args.manifest, args.root, max_samples=args.max_samples)
    task = "asr" if args.stage == 1 else "translate"
    mix_asr = 0.0 if args.stage == 1 else args.mix_asr
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate_fn(tok, task=task, mix_asr=mix_asr))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    global_step, start_epoch = 0, 0
    if args.resume and args.init_dir:
        state_path = os.path.join(args.init_dir, "trainer_state.pt")
        if os.path.exists(state_path):
            st = torch.load(state_path, map_location="cpu", weights_only=True)
            opt.load_state_dict(st["opt"])
            scaler.load_state_dict(st["scaler"])
            global_step = st.get("step", 0)
            start_epoch = st.get("epoch", 0)
            print(f"[Resumed] from {args.init_dir} (epoch={start_epoch}, global_step={global_step})", flush=True)

    opt.zero_grad()
    for ep in range(start_epoch, args.epochs):
        pbar = tqdm(dl, desc=f"Stage {args.stage} Epoch {ep+1}")
        for step, batch in enumerate(pbar, 1):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(
                    batch["audio_feats"], batch["audio_mask"],
                    batch["prompt_ids"], batch["target_ids"], batch["target_labels"],
                    mimi_codes=batch["mimi_codes"],
                    suffix_ids=batch.get("suffix_ids"),
                )
                loss = out["loss"] / args.grad_accum
            scaler.scale(loss).backward()

            if step % args.grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item() * args.grad_accum:.4f}")
                if global_step % args.save_every == 0:
                    save_ckpt(model, opt, scaler, args.out_dir, global_step, ep, args.hf_repo, args.stage, args.keep_ckpts)

    save_ckpt(model, opt, scaler, args.out_dir, global_step, args.epochs, args.hf_repo, args.stage, args.keep_ckpts)


if __name__ == "__main__":
    main()
