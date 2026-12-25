"""Dataset & Collate cho S2S En->Vi v2 (Kiểu 3: FastConformer continuous + ASR/Translate + Mimi codes)."""
import json
import os
import random
import torch
from torch.utils.data import Dataset

from audio_encoder import FastConformerEncoder

ASR_PREFIX = "<start_of_turn>user\nTranscribe the following English speech:\n"
TRANS_PREFIX = "<start_of_turn>user\nTranslate the following English speech into natural Vietnamese:\n"
PROMPT_SUFFIX = "<end_of_turn>\n<start_of_turn>model\n"


class S2SV3Dataset(Dataset):
    def __init__(self, manifest_path: str, root_dir: str = ".", max_samples: int = 0):
        self.root_dir = root_dir
        with open(manifest_path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f]
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        self._enc = None

    def _get_enc(self):
        if self._enc is None:
            self._enc = FastConformerEncoder(num_threads=2)
        return self._enc

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        if "feat_path" in r and os.path.exists(r["feat_path"]):
            audio_feats = torch.load(r["feat_path"], map_location="cpu", weights_only=True)
        else:
            wav_path = r["audio"] if os.path.isabs(r["audio"]) else os.path.join(self.root_dir, r["audio"])
            audio_feats = self._get_enc().encode_utterance(wav_path)

        mimi_codes = None
        if "mimi_path" in r and os.path.exists(r["mimi_path"]):
            mimi_codes = torch.load(r["mimi_path"], map_location="cpu", weights_only=True)

        return {
            "id": r.get("id", str(idx)),
            "audio_feats": audio_feats.float(),  # [T_12.5Hz, 512]
            "src_text": r.get("src_text", "").strip(),
            "vi_text": r["vi_text"].strip(),
            "mimi_codes": mimi_codes,            # optional [8, T_mimi]
        }


def make_collate_fn(tokenizer, max_audio_frames: int = 375, max_text_len: int = 160, task: str = "translate", mix_asr: float = 0.0):
    """Đóng gói batch: task='asr' (Stage 1), 'translate' (Eval/Stage 2), hoặc mix_asr > 0 để chống quên audio."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    def collate(batch):
        b_size = len(batch)
        t_max = min(max(x["audio_feats"].shape[0] for x in batch), max_audio_frames)
        audio_feats = torch.zeros(b_size, t_max, 512, dtype=torch.float32)
        audio_mask = torch.zeros(b_size, t_max, dtype=torch.long)

        use_asr = (task == "asr") or (mix_asr > 0 and random.random() < mix_asr)
        if use_asr and all(x["src_text"] for x in batch):
            prefix_str = ASR_PREFIX
            targets = [x["src_text"] for x in batch]
            is_asr_batch = True
        else:
            prefix_str = TRANS_PREFIX
            targets = [x["vi_text"] for x in batch]
            is_asr_batch = False

        prompt_ids = tokenizer(prefix_str, add_special_tokens=True).input_ids
        prompt_len = len(prompt_ids)
        suffix_ids = tokenizer(PROMPT_SUFFIX, add_special_tokens=False).input_ids
        suffix_len = len(suffix_ids)

        text_seqs = []
        for i, item in enumerate(batch):
            af = item["audio_feats"][:t_max]
            audio_feats[i, : af.shape[0]] = af
            audio_mask[i, : af.shape[0]] = 1
            tgt_ids = tokenizer(targets[i], add_special_tokens=False).input_ids[: max_text_len - 1]
            text_seqs.append(tgt_ids + [eos_id])

        l_max = max(len(s) for s in text_seqs)
        target_ids = torch.full((b_size, l_max), pad_id, dtype=torch.long)
        target_labels = torch.full((b_size, l_max), -100, dtype=torch.long)
        for i, seq in enumerate(text_seqs):
            target_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            target_labels[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        has_mimi = (not is_asr_batch) and all(x["mimi_codes"] is not None for x in batch)
        mimi_codes = None
        if has_mimi:
            m_max = max(x["mimi_codes"].shape[1] for x in batch)
            mimi_codes = torch.zeros(b_size, 8, m_max, dtype=torch.long)
            for i, x in enumerate(batch):
                mc = x["mimi_codes"]
                mimi_codes[i, :, : mc.shape[1]] = mc

        return {
            "audio_feats": audio_feats,
            "audio_mask": audio_mask,
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).expand(b_size, prompt_len),
            "suffix_ids": torch.tensor(suffix_ids, dtype=torch.long).unsqueeze(0).expand(b_size, suffix_len),
            "target_ids": target_ids,
            "target_labels": target_labels,
            "vi_texts": targets,
            "mimi_codes": mimi_codes,
        }

    return collate
