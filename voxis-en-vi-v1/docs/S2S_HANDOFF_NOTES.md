# S2S EN→VI Student LM — Handoff & Experiment Notes

Cập nhật: 2026-12-17. File này tổng hợp toàn bộ trạng thái dự án, các mốc thực nghiệm đã đo, thay đổi code, và bước tiếp theo để chuyển sang máy mới làm việc liền mạch.

---

## 1. Phạm vi & Mục tiêu dự án
- **Thư mục hoạt động duy nhất:** `src/s2s-en-vi/` và tài liệu thiết kế [S2S_STUDENT_LM.md](S2S_STUDENT_LM.md) (tham khảo nền: [HIBIKI_ZERO_NOTES.md](HIBIKI_ZERO_NOTES.md)).
  - Toàn bộ `scripts/`, `src/s2st/`, `docs/P1_TRAIN_PLAN.md` là code cũ — **không đụng vào**.
- **Mục tiêu:** Chưng cất KL từ thầy 3B `twoway_grpo1400` (`huybik/hibiki-zero-vi-full-sft`) sang student streaming EN→VI chạy trên điện thoại (Galaxy S25+ / máy tầm trung) bằng Kaggle 2×T4, sau đó S2 W8 QAT (`qat.py`) và T-Mimi (`tmimi.py`).
- **Các cổng đánh giá (Gates):**
  - **G0 (Teacher gate):** 0 NaN fp16 trên T4, FLEURS-en chrF ≥ 36, tốc độ ≥ 2000 fr/s, xác suất ngoài `text_ids.json` ≤ 2%. → **ĐẠT.**
  - **G1 (Overfit gate):** 32 mẫu, 400 bước, `val text < 0.1` và đọc lại đúng câu. → **ĐẠT.**
  - **G2 (1–2 phiên S1):** `val KL` giảm và free-running FLEURS `chrF` tăng. → **Đang chạy trên `par 1536×8L`.**
  - **G3 (Cuối):** FLEURS-en chrF ≥ 30, speech-vs-text WER ≤ 20%, LM ≤ 25 ms/khung trên S25+.
- **Quy tắc riêng tư:** Mọi repo HF / Kaggle Dataset sinh từ cache của huybik / PhoST / Common Voice phải để **PRIVATE**.

---

## 2. Nguồn dữ liệu, Kaggle Datasets & File hiện có

### Hugging Face
- **Teacher 3B + Mimi + Tokenizer:** `huybik/hibiki-zero-vi-full-sft` → `release/twoway_grpo1400/*`
  - `model.safetensors`, `config.json`, `mimi-pytorch-e351c8d8@125.safetensors`, `tokenizer_spm_48k_multi6_2_vi6k.model`
- **Cache EN→VI (1,836 shards, ~8,500 giờ, ~382M khung):** `huybik/hibiki-zero-vi-full-sft` (`repo_type="dataset"`) → `en-vi/en-vi-grounded-v2/{train,validation}/*`
- **FLEURS-en test audio:** `google/fleurs` (`repo_type="dataset"`) → `data/en_us/audio/test.tar.gz` (giải nén vào `/tmp/fleurs_en`, symlink `data/fleurs/audio/en -> /tmp/fleurs_en`).

### Kaggle Datasets (tài khoản `harrynguyen36`)
- Code mới nhất (8 file `.py`): `/kaggle/input/datasets/harrynguyen36/s2s-en-vi/s2s-en-vi`
- `text_ids.json` + bảng `importance` 128 batch (trong `out_par/student_pruned.pt`): `/kaggle/input/datasets/harrynguyen36/s2s-pruned`
- Manifest FLEURS-en (không kèm `.wav`): `/kaggle/input/datasets/harrynguyen36/fleurs-en-vi/en_vi_test.jsonl`
- Checkpoint resume: `/kaggle/input/datasets/harrynguyen36/resume-ckp`

### Checkpoint quan trọng đã tải về máy cũ (`C:\Users\minhn\Downloads\`)
- **`par1536_resume_ckpt.zip`** (**CHÍNH — cần mang theo / đã up lên `resume-ckp`**):
  - `out_par1536/student.pt` (4,350.68 MB, `stage=s1`, `step=59,275`, `d=1536, L=8, audio_heads=parallel`, có `src_head`)
  - `prune_par1536.log`, `g1_par1536.log`, `s1_par1536.log`, `eval_par1536_200.log`, `preds_par1536_200.jsonl`
- `s1_resume_ckpt(1).zip` (lưu trữ tham khảo — bản `depformer 144M` đã dừng ở `step=93,791`).

---

## 3. Thay đổi code đã hoàn thành trong `src/s2s-en-vi/`
Tất cả 8 file đã qua `python -m py_compile` và self-check trên Kaggle (`prune.py check`, `distill.py check`):
- `prune.py`:
  - `sample_codes()` (lấy mẫu đều các shard không thiên lệch độ dài) + `length_batches()` (xếp dài trước giảm padding `-1`).
  - Thêm cờ `--dim`, `--num-heads`, `--num-layers`, `--hidden-scale`, và `--importance` (tái dùng bảng `importance` có sẵn → tỉa chỉ mất ~15 giây; tự giải phóng Teacher 3B khỏi VRAM trước bước eval CE).
- `distill.py`:
  - `pack_batches()` + length-bucketed dynamic batching (`--bucket`, `--max-frames`).
  - Giữ overlap bất đồng bộ 2×T4 trong `losses()` (`student` chạy async trên `cuda:0` song song với `teacher` trên `cuda:1`).
  - Thêm **`--word-weight`** (nhân trọng số cho mọi vị trí `tgt != 3`, tức từ thật + `EOS`, tránh 70% `PAD` loãng gradient).
  - Thêm **`--src-weight`** (linear head phụ dự đoán nhân quả mã semantic tiếng Anh kế tiếp `en_cb1` từ `transformer_out`, tính sau bước launch teacher; lưu/resume trong `ck["src_head"]`, bỏ qua hoàn toàn khi eval/export → **0 ms overhead** trên điện thoại).
  - Bổ sung unit test nhân quả chặt chẽ `en_cb1` + test train/save/load/resume trong `distill.py check`.
  - Thêm `tqdm` (`mininterval=2.0`) và `tqdm.write()`.
- `evaluate.py`:
  - `resolve_audio()` cho nhiều cấu trúc thư mục trên Kaggle.
  - Chuẩn hóa RMS `load_wav(path, target_rms=0.08)` — **cực kỳ quan trọng** vì 149/200 file wav nữ FLEURS-en quá nhỏ tiếng (`peak < 0.05`); nhờ sửa này Teacher 3B tăng từ `chrF 27.59 → 39.48`.
- `teacher.py`, `cache.py`: thêm `tqdm(..., mininterval=2.0)`.

---

## 4. Tổng hợp toàn bộ kết quả thực nghiệm

### 4.1. G0 — Teacher 3B (`twoway_grpo1400`)
- fp16 trên T4: **0 NaN/inf**, tốc độ **`2,183 fr/s`** (> 2000 → giữ `--ce-frac 0.0`).
- Teacher-forced trên `val`: `text CE = 0.866`, `acc = 0.842`, xác suất ngoài `text_ids.json` = **`1.30%`** (< 2% → không cần `--other`).
- Free-running 200 câu FLEURS-en (với RMS `0.08`): **`chrF = 39.48`**, **`EOS = 76%`**.
- Source Ablation (64 mẫu `val`, `Real EN` vs thay toàn bộ `en_audio` bằng mã ngẫu nhiên):
  - **`CE_all = 0.863 | Word_Real = 2.782 | Word_Rand = 3.876 | Delta_EN = +1.094`**.

### 4.2. Thử nghiệm 1 — `depformer 768×12L` (144.2M) — **ĐÃ DỪNG (TRƯỢT G2)**
- Train 2 phiên (~20h trên 2×T4): `0 → 42,500 → 93,791` steps (`~100M` khung, `--batch 8 --max-frames 1280 --lr 3e-4 --total-steps 200000`).
- Kết quả cuối (`step 93,791`):
  - `val text KL = 0.4266`, `val audio KL = 0.7571`, FLEURS-200 **`chrF = 17.61`**, **`EOS = 11%`** (đi ngang `15.3–18.2` suốt 50k step cuối).
  - Source Ablation: **`Word_Real = 3.764 | Word_Rand = 4.148 | Delta_EN = +0.384`** (chỉ đạt 35% của thầy).
  - Chẩn đoán: bịa tiểu thuyết tiếng Việt (Libriheavy), greedy ra 61/64 câu rỗng do tỉa quá sâu chiều rộng (`2048 → 768`, mất 62.5% width) + đường tắt teacher-forcing không có source loss.

### 4.3. Benchmark tỉa `step 0` (`bench_prune.py`, 64 mẫu `val`, `parallel` heads)
| Cấu hình | Params | `CE_all` | `Word_Real` | `Word_Rand` | **`Delta_EN`** |
|---|---:|---:|---:|---:|---:|
| Teacher 3B (`2048×28L`) | 3000M | 0.863 | 2.782 | 3.876 | **+1.094** |
| `par 768×12L` (37.5% w) | 162.0M | 4.550 | 9.629 | 9.355 | −0.275 |
| `par 1024×12L` (50% w) | 251.4M | 3.295 | 12.727 | 11.011 | −1.716 |
| **`par 1536×8L` (75% w)** | **377.0M** | 5.027 | **9.185** | 9.735 | **+0.550** |
| `par 2048×4L` (100% w) | 408.3M | 5.555 | 9.294 | 9.180 | −0.115 |
| `par 2048×6L` (100% w) | 502.7M | 4.170 | 13.886 | 13.047 | −0.839 |
| `par 2048×8L` (100% w) | 597.1M | 3.303 | 13.679 | 14.340 | +0.661 |
| `par 2048×6L` (0.5 FFN) | 398.9M | 4.375 | 15.623 | 15.608 | −0.016 |
| `par 2048×8L` (0.5 FFN) | 458.6M | 4.195 | 17.628 | 17.703 | +0.075 |

**Kết luận chọn kiến trúc:** Chọn **`par 1536×8L` (377.0M)** vì là cỡ nhỏ duy nhất giữ được vốn pretrain tiếng Anh ngay tại `step 0` (`Delta_EN = +0.550`, `Word_Real = 9.185` tốt nhất bảng), vừa gọn T4 15 GB (~6.0 GB model+AdamW), vừa gọn điện thoại (~380 MB w8, 1 lượt gọi/khung, dự kiến ~15–20 ms/khung trên S25+).

### 4.4. Thử nghiệm 2 (ĐANG CHẠY) — `par 1536×8L` (377.0M)
- Lớp giữ lại: `[0, 1, 2, 15, 24, 25, 26, 27]`, `audio_heads="parallel"`, pre-distill CE `4.647` (random `9.802`).
- G1 overfit (32 mẫu, 400 bước): **PASS** (`val text 0.0162, audio 0.4683, src 0.0139`).
- **Phiên 1 (`0 → 59,275` steps, 10.0h trên 2×T4, `~1,520 fr/s` → `~55M` khung ≈ 14% của 1 epoch):**
  - Tham số: `--batch 8 --max-frames 1024 --bucket 32 --lr 2e-4 --warmup 1000 --total-steps 150000 --word-weight 3.0 --src-weight 0.5`.
  - Tiến triển:
    - `step 2,500`: `val text 0.8171 | audio 2.1404 | chrF 16.50`
    - `step 20,000`: `val text 0.5738 | audio 1.7001 | chrF 17.62`
    - `step 40,000`: `val text 0.5017 | audio 1.5523 | chrF 18.10`
    - `step 59,275` (`lr = 1.40e-4`): **`val text 0.4409 | audio 1.4833 | train src CE 3.25`** (vẫn đang giảm đều!).
  - Eval 200 câu FLEURS-en: `chrF = 16.13`, `EOS = 9%`, `empty = 0/200`, `avg_len_ratio = 1.22` (chưa vượt ngưỡng chuyển pha free-running do mới đi 14% của 1 epoch và `Word_Real` còn `3.75`).
  - **Source Ablation tại `step 59,275` (`55M` khung):**
    - **`CE_all = 1.1294 | Word_Real = 3.7477 | Word_Rand = 4.2828 | Delta_EN = +0.5351`**
    - **So sánh then chốt:** Chỉ bằng **1/2 lượng khung** của `depformer 144M` (`55M` vs `100M`), `par 1536×8L` đã **thắng `Word_Real` (`3.748` vs `3.764`)** và có **`Delta_EN` cao hơn +40% (`+0.535` vs `+0.384`, đạt 49% của thầy `+1.094`)**!

---

## 5. Bước tiếp theo ngay trên máy mới

1. **Đảm bảo Kaggle Dataset đã cập nhật:**
   - `s2s-en-vi`: có 8 file `.py` mới nhất từ `src/s2s-en-vi/` (đặc biệt `prune.py` và `distill.py` mới).
   - `resume-ckp`: đã cập nhật `par1536_resume_ckpt.zip` (`out_par1536/student.pt` tại `step=59,275`).
2. **Chạy Phiên 2 S1 (`step 59,275 → ~120,000`, 10.5h trên 2×T4):**
   - Giữ đúng cờ: `--batch 8 --max-frames 1024 --bucket 32 --lr 2e-4 --warmup 1000 --total-steps 150000 --word-weight 3.0 --src-weight 0.5 --eval-every 5000 --save-every 2500 --hours 10.5`.
   - LR sẽ hạ dần theo cosine từ `1.40e-4 → ~3.7e-5`, tổng khung lên `~115M`.
   - Cuối phiên đo cả **200 câu FLEURS-en** và **`Delta_EN`** (kỳ vọng `val text KL` xuống `~0.33–0.37`, `Delta_EN` lên `+0.65–0.75`, và `chrF` bắt đầu thoát khỏi sàn `17–18`).
3. **Các mốc sau Phiên 2:**
   - Tiếp tục S1 (có thể thêm `--grad-accum 4` nếu cần batch hiệu dụng lớn hơn ~3,700 khung/bước) cho tới khi `val text KL < 0.25` và FLEURS `chrF` tiến tới G3 (≥ 30).
   - S2 W8 QAT (`distill.py train --resume ... --qat --lr 1e-5 --export`).
   - Bổ sung đo speech-vs-text WER + End Offset vào `evaluate.py`.
   - Train T-Mimi (`tmimi.py`).

---

## 6. Lưu ý vận hành & tồn đọng
- **Kaggle:** chỉ chạy 1 cell/lần; giới hạn `/kaggle/working` ~19.5 GB (`student.pt` bản 377M nặng ~4.35 GB, lúc lưu tạm cần ~9 GB → luôn mở session sạch `/kaggle/working`). Luôn dùng `python -u ... 2>&1 | tee ...` để log không bị buffer/dính dòng tqdm. Khi zip nhớ gom `out_*/student.pt`, `preds_*.jsonl`, và `*.log` (dùng `ZIP_STORED`).
- **Tồn đọng `review-impl`:** Trên máy cũ chưa chạy được `review-impl` cho các sửa đổi trong `src/s2s-en-vi/` do `codex` chưa cài và `claude` CLI chưa đăng nhập (`/login`). Trên máy mới nếu đã login `claude` (hoặc cài `codex`) thì chạy `review-impl` cho `src/s2s-en-vi/`.
