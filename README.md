# Voxis En→Vi — Real-Time Edge Speech-to-Speech Translation

Dự án nghiên cứu và triển khai hệ thống **dịch nói đồng thời Anh → Việt (Speech-to-Speech Translation)** tối ưu cho thiết bị di động (mục tiêu: **dịch cabin thời gian thực** trên **Samsung Galaxy S25+ / Snapdragon 8 Elite**).

Dự án được chia thành **2 thế hệ kiến trúc tách biệt**:

---

## 1. `voxis-en-vi-v1/` — Kiến trúc đối xứng (Symmetric Discrete Mimi S2S)

### Kiến trúc
* **Audio Codec (2 chiều):** **Mimi** (`12.5 Hz`, `1.1 kbps`, `8` codebooks).
* **Backbone (Student):** Transformer song song **`par 1536×20L`** + **1-Layer Codebook Mixer** + **MTP (Multi-Token Prediction)** + từ điển tiếng Việt (`vocab_vi.json`, `29,013` tokens).
* **Luồng xử lý:** `Audio En → Mimi Encoder (Discrete Tokens) → Student LM (1536×20L) → Text Vi + Mimi Audio Tokens`.

### Dữ liệu & Phương pháp Training
* **Dữ liệu:** Tập song ngữ Anh → Việt **`~8,500 giờ`** audio (`en-vi-grounded-v2`), đánh giá trên **FLEURS En→Vi**.
* **Phương pháp:**
  1. **Structured Pruning & Knowledge Distillation (S1):** Cắt tỉa từ Teacher 3B (`twoway_grpo1400`) xuống `1536×20L` và chưng cất KL-divergence.
  2. **SegRPO / GRPO:** Tối ưu trực tiếp `chrF`, tỷ lệ `EOS` và độ dài câu dịch.
  3. **QAT (Quantization-Aware Training):** 5,000 steps chuẩn bị cho lượng tử hóa INT8.

### Kết quả thực nghiệm (v1)
* **Chất lượng dịch (FLEURS-en, 200 câu, `temp=0.5`, `top_k=100`):**
  * Sau **S1** (step 85,000): `val text 0.2573`.
  * Sau **GRPO** (step 900, 64 câu): `chrF 23.31` | `EOS 100%` | `empty 0`.
  * Sau **QAT** (5,000 steps, 200 câu): **`chrF 23.58`** | `empty 0/200` | `avg_len_ratio 1.06` | `Delta_EN +0.7671`.
* **Triển khai Edge trên Samsung Galaxy S25+ (SM8750):**
  * Export ONNX INT8: `mimi_enc_10s.onnx` (`165 MB`), `student_1536_20L_int8.onnx` (`668 MB`).
  * Test thực tế trên **TED Talk 190.1s** (CPU Oryon 6 threads): **`RTF 1.0496`** (`~91.73 ms/frame`, `~10.9 fr/s`), Native RAM `1,563 MB`, Thermal `Moderate`.
  * **NPU (QNN HTP):** Lượng tử hóa `quantize_dynamic` sinh node `DynamicQuantizeLinear` bị fallback về CPU (`~260 ms/frame`).
* **Giới hạn rút ra từ v1:**
  1. Đầu vào dùng discrete token Mimi (`1.1 kbps`) làm mất chi tiết ngữ âm/tên riêng, tạo trần `chrF` thấp (`23.58`).
  2. Tốc độ `~91.7 ms/frame` (`RTF > 1.0`) chưa đạt ngưỡng dịch cabin (`< 35 ms/frame`).

---

## 2. `voxis-en-vi-v2/` — Kiến trúc bất đối xứng (Asymmetric E2E: Continuous-in → Codec-out)

### Kiến trúc
* **Audio Encoder (Đầu vào):** **FastConformer Cache-Aware Streaming** (`80 ms`, `12.5 Hz`, `d=512`, `encoder.int8.onnx`) — giữ nguyên biểu diễn vector liên tục, bỏ nút thắt nén discrete của Mimi ở đầu vào.
* **Projector:** `Conv1d(stride=2)` nén `12.5 Hz → 6.25 Hz` (`160 ms/token`) + `RMSNorm` + `MLP`.
* **Thinker (Dịch đồng thời):**
  * **Teacher:** `Gemma-3-4B-IT` (4-bit).
  * **Student:** `Gemma-3-1B-IT` hoặc bản Pruned (`~18` layers, `~700M`), lọc vocab còn `~32k` token En+Vi khi đóng gói Edge.
* **Talker & Decoder (Đầu ra):** `StreamingTalker` (4-layer causal Transformer + 8 codebook heads) sinh Mimi codebooks tiếng Việt song song với text → `Mimi Decoder` (`24 kHz`).

### Dữ liệu & Phương pháp Training (Kaggle 2× T4)
* **Dữ liệu:** Tập song ngữ Anh → Việt **`~8,500 giờ`** audio (kế thừa từ hệ dữ liệu v1, precompute feature `12.5 Hz`).
* **Phương pháp:**
  1. **Stage 1 (Alignment):** Đóng băng `Gemma-3-4B`, train `AudioProjector`.
  2. **Stage 2 (QLoRA SFT + Talker):** Fine-tune LoRA trên Teacher `4B` + train `StreamingTalker`.
  3. **Stage 3 (Prune & Multi-level KD):** Cắt tỉa cấu trúc và chưng cất từ Teacher `4B` (GPU 0) sang Student `1B`/Pruned (GPU 1).
  4. **Stage 4 (GRPO):** Tối ưu trực tiếp `chrF`, `EOS`, `len_ratio` trên Student.
  5. **Stage 5 (Edge Export):** Prune vocab + lượng tử hóa **Static QDQ INT8 ONNX** để chạy thuần **QNN HTP NPU** trên Galaxy S25+.

### Kết quả thực nghiệm (v2)
* *Chưa cập nhật (đang triển khai pipeline huấn luyện trên Kaggle 2× T4).*

---

## Cấu trúc thư mục
```text
├── voxis-en-vi-v1/   # Code, notebooks và tài liệu kiến trúc v1 (Mimi-in -> 1536x20L)
├── voxis-en-vi-v2/   # Code và notebook Kaggle 2x T4 cho kiến trúc v2 (FastConformer + Gemma-3)
├── data/             # Manifest đánh giá (.jsonl); audio nặng được ignore trong .gitignore
└── .gitignore        # Bỏ qua checkpoints, ONNX, audio wav/mp4 và cache
```
