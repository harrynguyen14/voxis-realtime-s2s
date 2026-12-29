"""Stage 4: GRPO / SegRPO cho Student v3 — tối ưu trực tiếp chrF, EOS, len_ratio."""
import argparse
import os
import sacrebleu
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from dataset import S2SV3Dataset, make_collate_fn
from model import AsymmetricS2S


def compute_reward(pred: str, ref: str, reached_eos: bool) -> float:
    if not pred.strip():
        return -1.0
    chrf = sacrebleu.sentence_chrf(pred, [ref]).score / 100.0
    len_ratio = len(pred) / max(len(ref), 1)
    len_pen = abs(len_ratio - 1.0) * 0.25
    eos_bonus = 0.1 if reached_eos else -0.3
    return chrf - len_pen + eos_bonus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="/kaggle/working/student_v3_grpo")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temp", type=float, default=0.7)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(os.path.join(args.student_dir, "llm"))
    llm = AutoModelForCausalLM.from_pretrained(
        os.path.join(args.student_dir, "llm"),
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
        use_kernels=False,
    ).to(dev)
    llm.gradient_checkpointing_enable()
    llm.enable_input_require_grads()
    student = AsymmetricS2S(llm, d_enc=512, use_talker=False).to(dev)
    student.projector.load_state_dict(torch.load(os.path.join(args.student_dir, "projector.pt"), map_location=dev, weights_only=True))

    ds = S2SV3Dataset(args.manifest, args.root)
    dl = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=make_collate_fn(tok, task="translate"))
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(student.parameters(), lr=args.lr)
    except Exception:
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr)
    scaler = None if use_bf16 else torch.amp.GradScaler("cuda", init_scale=1024.0)

    step = 0
    pbar = tqdm(total=args.steps, desc="GRPO v3")
    while step < args.steps:
        for batch in dl:
            if step >= args.steps:
                break
            student.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                inputs_embeds, attn_mask, _, _ = student.build_inputs(
                    batch["audio_feats"], batch["audio_mask"], batch["prompt_ids"],
                    suffix_ids=batch.get("suffix_ids"),
                )
                rep_embeds = inputs_embeds.expand(args.group_size, -1, -1)
                rep_mask = attn_mask.expand(args.group_size, -1)
                gen_ids = student.llm.generate(
                    inputs_embeds=rep_embeds,
                    attention_mask=rep_mask,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=args.temp,
                    top_k=50,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )

            ref = batch["vi_texts"][0]
            rewards = []
            for seq in gen_ids:
                eos_hit = (seq == tok.eos_token_id).any().item()
                txt = tok.decode(seq, skip_special_tokens=True).strip()
                rewards.append(compute_reward(txt, ref, eos_hit))

            r_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-4)

            student.train()
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                tgt_labels = gen_ids.clone()
                tgt_labels[tgt_labels == tok.pad_token_id] = -100
                out = student(
                    batch["audio_feats"].expand(args.group_size, -1, -1),
                    batch["audio_mask"].expand(args.group_size, -1),
                    batch["prompt_ids"].expand(args.group_size, -1),
                    gen_ids,
                    tgt_labels,
                    suffix_ids=batch["suffix_ids"].expand(args.group_size, -1) if batch.get("suffix_ids") is not None else None,
                )
                logits = out["logits"][:, out["prefix_len"] - 1 : -1, :]
                logp = F.log_softmax(logits, dim=-1)
                tok_logp = logp.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
                valid = (tgt_labels != -100).float()
                seq_logp = (tok_logp * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1)
                pg_loss = -(adv * seq_logp).mean()

            opt.zero_grad()
            if scaler is not None:
                scaler.scale(pg_loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                pg_loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

            step += 1
            pbar.update(1)
            pbar.set_postfix(reward=f"{r_t.mean().item():.3f}", loss=f"{pg_loss.item():.4f}")

    student.llm.save_pretrained(os.path.join(args.out_dir, "llm"))
    tok.save_pretrained(os.path.join(args.out_dir, "llm"))
    torch.save(student.projector.state_dict(), os.path.join(args.out_dir, "projector.pt"))
    print(f"[Saved GRPO Student] {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
