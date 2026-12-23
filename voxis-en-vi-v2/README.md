# S2S En→Vi Edge v3 (Asymmetric E2E: FastConformer + Gemma-3-4B Teacher → Pruned Student)

Pipeline **Kiểu 3 (Asymmetric End-to-End Speech-to-Speech)** được thiết kế tối ưu cho **Kaggle 2× T4 (16 GB × 2)** khi huấn luyện và **Samsung Galaxy S25+ (Snapdragon 8 Elite / QNN HTP NPU)** khi triển khai Edge.

## Kiến trúc tổng thể
1. **Audio Encoder (`audio_encoder.py`):** `FastConformer Transducer 80ms INT8` (cache-aware streaming, 12.5 Hz, `d_enc=512`, không qua bước discrete token của Mimi).
2. **Projector (`model_v3.py`):** `Conv1D(stride=2)` nén `12.5 Hz → 6.25 Hz` (160 ms/token) + `RMSNorm` + `SwiGLU MLP` chiếu sang không gian embedding của Gemma-3.
3. **Thinker (`Gemma-3`):**
   - **Teacher:** `unsloth/gemma-3-4b-it` (đã kiểm chứng đạt `chrF 49.19` trên audio FastConformer-80ms và `53.81` trên text chuẩn).
   - **Student:** `unsloth/gemma-3-1b-it` (hoặc bản prune cấu trúc `~500–600M` cắt layer/FFN từ `1B`/`4B`), distill đa tầng từ Teacher.
4. **Talker + Decoder (`model_v3.py`):** `StreamingTalker` (Transformer nhẹ + Codebook Mixer) dự đoán 8 codebooks Mimi tiếng Việt song song với text → `Mimi Decoder` (~50M, 24 kHz).

## Thứ tự chạy trên Kaggle 2× T4
1. **Cache Audio Features:** chạy `audio_encoder.py` để trích sẵn hidden states `12.5 Hz` (`[T, 512]`) cho tập train/val.
2. **Train Teacher (`train_teacher.py`):**
   - Stage 1: Freeze `Gemma-3-4B` (4-bit), train `AudioProjector`.
   - Stage 2: QLoRA `Gemma-3-4B` + train `StreamingTalker`.
3. **Prune & Distill (`prune_distill.py`):** truyền tri thức từ Teacher `4B` sang Student (`1B` hoặc bản pruned `~500–600M`) bằng `KL-divergence + Hidden-State Cosine + CE`.
4. **GRPO (`grpo_v3.py`):** tối ưu trực tiếp `chrF`, `EOS`, `len_ratio` trên Student.
5. **Eval & Export Edge (`evaluate_v3.py`, `export_edge.py`):** lọc vocab (`~32k` En+Vi) và export **Static QDQ ONNX** cho QNN HTP NPU (loại bỏ `DynamicQuantizeLinear`).
