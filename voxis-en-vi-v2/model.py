"""Kiến trúc Kiểu 3: AudioProjector (12.5Hz -> 6.25Hz) + Gemma-3 Thinker + StreamingTalker (Mimi 8cb)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CB = 8
MIMI_CARD = 2049  # 2048 codes + 1 pad/eos


class AudioProjector(nn.Module):
    """Nén 12.5 Hz (FastConformer 512d) -> 6.25 Hz (160ms/token) và chiếu sang d_llm."""

    def __init__(self, d_enc: int = 512, d_llm: int = 2560):
        super().__init__()
        self.subsample = nn.Conv1d(d_enc, d_enc, kernel_size=3, stride=2, padding=1)
        self.norm = nn.RMSNorm(d_enc)
        self.fc1 = nn.Linear(d_enc, d_llm, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_llm, d_llm, bias=False)
        self.out_norm = nn.RMSNorm(d_llm)

    def forward(self, audio_feats: torch.Tensor, audio_mask: torch.Tensor | None = None):
        # audio_feats: [B, T_12.5, 512] -> [B, T_6.25, d_llm]
        p_dtype = self.subsample.weight.dtype
        x = self.subsample(audio_feats.to(p_dtype).transpose(1, 2)).transpose(1, 2)
        x = self.out_norm(self.fc2(self.act(self.fc1(self.norm(x)))))
        if audio_mask is None:
            return x, None
        sub_mask = audio_mask[:, ::2][:, : x.shape[1]]
        return x, sub_mask


class StreamingTalker(nn.Module):
    """Talker nhẹ (4-layer causal Transformer + Codebook Mixer) sinh 8 Mimi codebooks từ Thinker hidden state."""

    def __init__(self, d_llm: int, d_talker: int = 512, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(d_llm, d_talker, bias=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_talker, nhead=n_heads, dim_feedforward=d_talker * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        # 1-Layer Codebook Mixer dự đoán song song 8 codebooks
        self.cb_heads = nn.ModuleList([nn.Linear(d_talker, MIMI_CARD, bias=False) for _ in range(N_CB)])

    def forward(self, hidden_states: torch.Tensor):
        h = self.in_proj(hidden_states.to(self.in_proj.weight.dtype))
        seq_len = h.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.trunk(h, mask=causal_mask)
        # Trả về [B, T, N_CB, MIMI_CARD]
        return torch.stack([head(h) for head in self.cb_heads], dim=2)


class AsymmetricS2S(nn.Module):
    """Kết nối AudioProjector + Gemma-3 Thinker + StreamingTalker."""

    def __init__(self, llm, d_enc: int = 512, use_talker: bool = True):
        super().__init__()
        self.llm = llm
        d_llm = llm.config.hidden_size if hasattr(llm.config, "hidden_size") else llm.config.text_config.hidden_size
        self.d_llm = d_llm
        self.projector = AudioProjector(d_enc=d_enc, d_llm=d_llm)
        self.talker = StreamingTalker(d_llm=d_llm) if use_talker else None

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def build_inputs(self, audio_feats, audio_mask, prompt_ids, target_ids=None, target_labels=None, suffix_ids=None):
        emb_layer = self.get_input_embeddings()
        dev = emb_layer.weight.device
        dtype = emb_layer.weight.dtype

        aud_emb, aud_mask = self.projector(audio_feats.to(dev), audio_mask.to(dev))
        # Gemma3TextScaledWordEmbedding scales token embeddings by sqrt(d_model) (~50.6 for 4B, ~34 for 1B).
        # Passing inputs_embeds bypasses embed_tokens, so audio embeddings MUST match this scale.
        scale = getattr(emb_layer, "embed_scale", None)
        if scale is not None:
            aud_emb = aud_emb * scale.to(dev, aud_emb.dtype)
        aud_emb = aud_emb.to(dtype)

        prm_emb = emb_layer(prompt_ids.to(dev))
        prm_mask = torch.ones_like(prompt_ids, device=dev)

        parts_emb = [prm_emb, aud_emb]
        parts_mask = [prm_mask, aud_mask]
        if suffix_ids is not None:
            suf_emb = emb_layer(suffix_ids.to(dev))
            suf_mask = torch.ones_like(suffix_ids, device=dev)
            parts_emb.append(suf_emb)
            parts_mask.append(suf_mask)

        prefix_len = sum(p.shape[1] for p in parts_emb)

        if target_ids is not None:
            tgt_emb = emb_layer(target_ids.to(dev))
            tgt_mask = (target_labels.to(dev) != -100).long()
            parts_emb.append(tgt_emb)
            parts_mask.append(tgt_mask)

        inputs_embeds = torch.cat(parts_emb, dim=1)
        attention_mask = torch.cat(parts_mask, dim=1)

        labels = None
        if target_labels is not None:
            ignore_prefix = torch.full((audio_feats.shape[0], prefix_len), -100, dtype=torch.long, device=dev)
            labels = torch.cat([ignore_prefix, target_labels.to(dev)], dim=1)

        return inputs_embeds, attention_mask, labels, prefix_len

    def forward(self, audio_feats, audio_mask, prompt_ids, target_ids, target_labels, mimi_codes=None, suffix_ids=None):
        inputs_embeds, attention_mask, labels, prefix_len = self.build_inputs(
            audio_feats, audio_mask, prompt_ids, target_ids, target_labels, suffix_ids=suffix_ids
        )
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        loss = out.loss
        talker_loss = None
        if self.talker is not None and mimi_codes is not None:
            talker_dev = next(self.talker.parameters()).device
            tgt_hidden = out.hidden_states[-1][:, prefix_len:, :].to(talker_dev)
            cb_logits = self.talker(tgt_hidden)  # [B, L_t, 8, MIMI_CARD]
            t_min = min(cb_logits.shape[1], mimi_codes.shape[2])
            tgt_codes = mimi_codes[:, :, :t_min].permute(0, 2, 1).to(cb_logits.device)  # [B, t_min, 8]
            talker_loss = F.cross_entropy(cb_logits[:, :t_min].reshape(-1, MIMI_CARD), tgt_codes.reshape(-1))
            loss = loss + 0.5 * talker_loss
        return {"loss": loss, "text_loss": out.loss, "talker_loss": talker_loss, "logits": out.logits, "hidden_states": out.hidden_states, "prefix_len": prefix_len}

    @torch.no_grad()
    def generate_text(self, audio_feats, audio_mask, prompt_ids, tokenizer, max_new_tokens: int = 128, suffix_ids=None):
        inputs_embeds, attention_mask, _, _ = self.build_inputs(
            audio_feats, audio_mask, prompt_ids, suffix_ids=suffix_ids
        )
        emb_layer = self.get_input_embeddings()
        dev = inputs_embeds.device
        b_size = inputs_embeds.shape[0]

        stop_ids = {tokenizer.eos_token_id}
        eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot_id, int) and eot_id >= 0:
            stop_ids.add(eot_id)

        # Prefill với KV-cache (tránh lỗi Gemma3ForConditionalGeneration.generate không nhận inputs_embeds)
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        generated = [[] for _ in range(b_size)]
        finished = [False] * b_size
        cur_mask = attention_mask

        for _ in range(max_new_tokens):
            tok_list = next_tok.squeeze(-1).tolist()
            for i, tid in enumerate(tok_list):
                if not finished[i]:
                    if tid in stop_ids:
                        finished[i] = True
                    else:
                        generated[i].append(tid)
            if all(finished):
                break

            next_emb = emb_layer(next_tok.to(dev))
            cur_mask = torch.cat([cur_mask, torch.ones((b_size, 1), dtype=cur_mask.dtype, device=dev)], dim=1)
            out = self.llm(
                inputs_embeds=next_emb,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        return [tokenizer.decode(seq, skip_special_tokens=True).strip() for seq in generated]
