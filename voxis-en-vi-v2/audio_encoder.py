"""Continuous Streaming Audio Encoder (FastConformer Cache-Aware 80ms, 12.5 Hz, d=512).

Sử dụng `encoder.int8.onnx` từ `csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8`
để trích continuous hidden states [B, T_12.5Hz, 512] thay vì discrete tokens của Mimi.
Hỗ trợ đa tiến trình (--workers 4) để tăng tốc precompute trên Kaggle CPU.
"""
import argparse
import concurrent.futures
import json
import os
import struct
import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO_ID = "csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"
SAMPLE_RATE = 16000
N_MELS = 80
CHUNK_MEL_FRAMES = 16
HOP_SAMPLES = 160

_MEL_TRANSFORM = None
_WORKER_ENC = None


def _get_mel_transform():
    global _MEL_TRANSFORM
    if _MEL_TRANSFORM is None:
        _MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=512,
            win_length=400,
            hop_length=HOP_SAMPLES,
            n_mels=N_MELS,
            f_min=0.0,
            f_max=8000.0,
            power=2.0,
        )
    return _MEL_TRANSFORM


def load_wav_16k(path: str) -> torch.Tensor:
    """Đọc audio (PCM16/Float32 wav hoặc format khác) về mono 16kHz float32 [1, N]."""
    try:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        return wav.float()
    except Exception:
        with open(path, "rb") as f:
            data = f.read()
        pos, fmt_tag, ch, sr, bits, audio_bytes = 12, 1, 1, 16000, 16, b""
        while pos < len(data):
            cid = data[pos : pos + 4]
            csz = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
            cdata = data[pos + 8 : pos + 8 + csz]
            if cid == b"fmt ":
                fmt_tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", cdata[:16])
            elif cid == b"data":
                audio_bytes = cdata
                break
            pos += 8 + csz + (csz & 1)
        if fmt_tag == 3 and bits == 32:
            arr = np.frombuffer(audio_bytes, dtype=np.float32).copy()
        else:
            arr = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        wav = torch.from_numpy(arr).view(-1, ch).mean(dim=1).unsqueeze(0)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        return wav


def compute_log_mel(wav: torch.Tensor) -> np.ndarray:
    """Tính 80-dim log-Mel filterbank chuẩn NeMo [80, T_mel]."""
    mel_spec = _get_mel_transform()(wav)
    log_mel = torch.log(mel_spec.clamp(min=1e-5))
    mean = log_mel.mean(dim=-1, keepdim=True)
    std = log_mel.std(dim=-1, keepdim=True).clamp(min=1e-5)
    norm_mel = (log_mel - mean) / std
    return norm_mel.squeeze(0).numpy().astype(np.float32)


class FastConformerEncoder:
    """Wrapper Cache-Aware Streaming cho FastConformer Encoder (output 512-dim @ 12.5 Hz)."""

    def __init__(self, onnx_path: str | None = None, num_threads: int = 4):
        if onnx_path is None:
            onnx_path = hf_hub_download(repo_id=REPO_ID, filename="encoder.int8.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])

    def init_state(self, batch_size: int = 1):
        cache_ch = np.zeros((batch_size, 17, 70, 512), dtype=np.float32)
        cache_tm = np.zeros((batch_size, 17, 512, 8), dtype=np.float32)
        cache_len = np.zeros((batch_size,), dtype=np.int64)
        return cache_ch, cache_tm, cache_len

    def encode_chunk(self, mel_chunk: np.ndarray, state):
        cache_ch, cache_tm, cache_len = state
        length = np.full((mel_chunk.shape[0],), mel_chunk.shape[2], dtype=np.int64)
        feeds = {
            "audio_signal": mel_chunk,
            "length": length,
            "cache_last_channel": cache_ch,
            "cache_last_time": cache_tm,
            "cache_last_channel_len": cache_len,
        }
        outs = self.sess.run(None, feeds)
        enc_out = np.transpose(outs[0], (0, 2, 1))
        return enc_out, (outs[2], outs[3], outs[4])

    def encode_wav_tensor(self, wav: torch.Tensor, chunk_frames: int = 16) -> torch.Tensor:
        """Trích continuous hidden states [T_12.5Hz, 512] trực tiếp từ tensor 16kHz [1, N]."""
        mel = compute_log_mel(wav)
        t_total = mel.shape[1]
        pad = (chunk_frames - (t_total % chunk_frames)) % chunk_frames
        if pad > 0:
            mel = np.pad(mel, ((0, 0), (0, pad)), mode="constant")

        state = self.init_state(batch_size=1)
        chunks = []
        for s in range(0, mel.shape[1], chunk_frames):
            chunk = mel[:, s : s + chunk_frames][None, :, :]
            enc_out, state = self.encode_chunk(chunk, state)
            chunks.append(enc_out[0])
        feats = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float32)
        return torch.from_numpy(feats).to(torch.float16)

    def encode_utterance(self, wav_path: str, chunk_frames: int = 16) -> torch.Tensor:
        return self.encode_wav_tensor(load_wav_16k(wav_path), chunk_frames=chunk_frames)


def _init_worker(onnx_path: str):
    global _WORKER_ENC
    torch.set_num_threads(1)
    _WORKER_ENC = FastConformerEncoder(onnx_path=onnx_path, num_threads=1)


def _process_one(args):
    idx, wav_path, feat_file = args
    if not os.path.exists(feat_file):
        feats = _WORKER_ENC.encode_utterance(wav_path)
        torch.save(feats, feat_file)
    return idx


def precompute_manifest(manifest_path: str, root_dir: str, out_dir: str, limit: int = 0, workers: int = 4):
    """Cache trước FastConformer features ra .pt bằng đa tiến trình."""
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = hf_hub_download(repo_id=REPO_ID, filename="encoder.int8.onnx")

    with open(manifest_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if limit > 0:
        rows = rows[:limit]

    tasks = []
    for idx, r in enumerate(rows):
        wav_path = r["audio"] if os.path.isabs(r["audio"]) else os.path.join(root_dir, r["audio"])
        feat_file = os.path.join(out_dir, f"{idx:06d}.pt")
        r["feat_path"] = feat_file
        tasks.append((idx, wav_path, feat_file))

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(onnx_path,)
        ) as ex:
            list(tqdm(ex.map(_process_one, tasks, chunksize=8), total=len(tasks), desc=f"Caching ({workers}w)"))
    else:
        _init_worker(onnx_path)
        for t in tqdm(tasks, desc="Caching (1w)"):
            _process_one(t)

    out_manifest = os.path.join(out_dir, os.path.basename(manifest_path))
    with open(out_manifest, "w", encoding="utf-8") as fw:
        for r in rows:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} cached features to {out_manifest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    precompute_manifest(args.manifest, args.root, args.out_dir, args.limit, args.workers)
