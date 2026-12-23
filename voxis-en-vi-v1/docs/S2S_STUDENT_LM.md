# Thiết kế LM student Anh → Việt (~160M)

Ngày 11/12/2026. Code đặt trong `src/s2s-en-vi/`. Nguồn số liệu: [HIBIKI_ZERO_NOTES.md](HIBIKI_ZERO_NOTES.md) và repo [huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx).
Nhãn: **[ĐÃ KIỂM]** đã đọc tận nơi · **[TÍNH]** tự tính · **[CHƯA KIỂM]** chưa xác minh.

## 0. Mục tiêu và cách đo

- **Việc của model:** nghe tiếng Anh (mã Mimi), cùng lúc nói tiếng Việt (mã Mimi) và chữ Việt, giống Hibiki-Zero nhưng nhỏ để chạy trên máy tầm trung.
- **Thầy:** `twoway_grpo1400` (3B, huybik). Anh → Việt trên FLEURS-en test đạt chrF 38,2; student 1,39B của họ đạt 34,5 **[ĐÃ KIỂM]**.
- **Đạt khi:**
  - chrF chữ Việt trên FLEURS-en test ≥ **30**;
  - WER của tiếng nói ra so với chữ của chính nó ≤ **20%** (thầy 14%);
  - LM ≤ **25 ms/khung** trên S25+ (ngân sách cả hệ thống 80 ms).
  - Chưa có mốc nào cho máy tầm trung **[CHƯA KIỂM]**.

## 1. Kiến trúc (thư viện `moshi`, `LMModel`)

Giữ nguyên "ngôn ngữ token" của thầy để chưng cất được từng token: cùng thứ tự luồng, cùng delay, cùng mã chữ.

| Phần | Student | Thầy (3B) | Ghi chú |
|---|---|---|---|
| Temporal | d = 768, **12 lớp**, 6 head × 128 (kv_repeat 2), FFN gated SiLU (hidden_scale 4,125), RMSNorm, RoPE | d = 2048, 28 lớp, 16 head | Cùng loại lớp như paper §3.1 **[ĐÃ KIỂM]** |
| Ngữ cảnh | **750 khung (60 s)**, KV-cache vòng (trượt), chạy được bài dài | 3.000 (4 phút) | Bộ đệm vòng của moshi; streaming từng khung một |
| Depformer | d = 512, 4 lớp, **một bộ trọng số dùng chung cho mọi codebook** | d = 1024, 6 lớp | Paper §4.1 cũng chia sẻ trọng số khi chưng cất **[ĐÃ KIỂM]** |
| Codebook ra | **8** (semantic + 7 acoustic) | 16 | 8 codebook mất ~0,07–0,09 speaker sim (Hibiki-M) **[ĐÃ KIỂM]** |
| Codebook nguồn (vào) | 8, **chỉ làm đầu vào**, không dự đoán | 16, dự đoán khi train | Bớt nửa số bước depformer. Paper tính loss cả luồng nguồn: rủi ro, đo ở G2 |
| Delay | chữ 0, semantic 0, acoustic 2 | như student | Phải giống thầy thì KL mới đúng chỗ |
| Chữ | Tokenizer `vi6k` của thầy, **chỉ giữ các id tiếng Việt thật sự dùng** (đếm trên cache), qua bảng id; dự kiến ≤ 8k | 48k (slot vi6k) | 4,7 token/s < 12,5 khung/s **[ĐÃ KIỂM, theo huybik]** |
| **Tổng** | **~160M** | 3B | Bảng tham số ở NOTES §10.2 **[TÍNH]** |

**Khởi tạo (sửa 11/12/2026): tỉa từ thầy theo độ quan trọng (kiểu Minitron), `prune.py`**, thay cho khởi tạo ngẫu nhiên và pretrain chữ:
- Đo trên activation của thầy (chạy ép theo cache, ~128 batch): giữ 768/2048 kênh d, 6/16 head (giữ nguyên cặp kv, head_dim 128), ~2.100/8.192 neuron FFN, 12/28 lớp (block importance). Depformer lấy bộ trọng số bước 0: 512/1024 kênh, 8/16 head, 4/6 lớp.
- Embedding chữ và head chữ lấy đúng các hàng trong bảng id, nên có sẵn vốn chữ tiếng Việt.
- Để giữ head_dim 128 như thầy, temporal đổi từ 12 head × 64 sang **6 head × 128, kv_repeat 2** cho khớp thầy; tổng **144,2M**.
- Đã kiểm trên CPU: student sau khi tỉa cho kết quả giống hệt thầy đã che (zero) các phần bị bỏ, sai số 7e-7. Mức tỉa ~20 lần chưa ai thử **[CHƯA KIỂM]**: ở G1/G2 so với khởi tạo ngẫu nhiên cùng ngân sách.

## 2. Dữ liệu

- **Cache Anh → Việt công khai:** [huybik/hibiki-zero-vi-full-sft](https://huggingface.co/datasets/huybik/hibiki-zero-vi-full-sft), thư mục `en-vi/en-vi-grounded-v2/` (train + validation) **[ĐÃ KIỂM]**.
  - Shard `.pt`, mỗi shard `{'samples': [{'id', 'codes': [33, T] int32, ...}]}`. Thứ tự hàng theo **vai trò, không theo ngôn ngữ**: chữ, **16 mã đích, 16 mã nguồn**. Với `en-vi` thì hàng 1–16 là tiếng **Việt** (đích), 17–32 là tiếng **Anh** (nguồn), chữ là tiếng Việt **[ĐÃ KIỂM theo README dataset và `two-way.md`; chưa mở shard thật]**.
  - `cache.py check` phải mở 1 shard validation, giải mã hàng chữ (phải ra tiếng Việt) và giải mã Mimi 2–3 s của mỗi khối 16 hàng để nghe (1–16 tiếng Việt, 17–32 tiếng Anh), trước khi cắt.
  - Đã chèn im lặng (trễ đích ~U[0; 0,5 × độ dài nguồn]) **[ĐÃ KIỂM]**.
- **Cắt cho student:** giữ 17 hàng: `[0, 1:9, 17:25]` = chữ + 8 mã Việt (đích) + 8 mã Anh (nguồn), int16. ~8.500 giờ ≈ **~13 GB** **[TÍNH]**. Đưa lên Kaggle dưới dạng dataset private.
- **Sửa 11/12/2026 khi viết code:** thầy cần đủ 33 hàng làm đầu vào, nên S1 (`distill.py`) đọc **shard gốc** (~50 GB **[TÍNH]**) và cắt 17 hàng ngay lúc chạy. Bản cắt int16 chỉ dùng khi train không có thầy (CE). Shard thật: hàng chữ có EOS (2) ở `vi_frames`, -1 sau đó **[ĐÃ KIỂM trên 1.702 mẫu]**.
- **Giấy phép:** cache không ghi giấy phép, phần Common Voice cấm đăng lại → **chỉ để private**, chỉ dùng cho nghiên cứu **[CHƯA KIỂM: điều khoản]**.

## 3. Cách train (Kaggle 2×T4, fp16, phiên ≤ 11 giờ)

| Giai đoạn | Làm gì | Loss | Ước lượng |
|---|---|---|---|
| S0. Cổng thầy | Thầy chạy fp16 trên T4: có NaN không, bao nhiêu khung/s, chrF FLEURS-en | — | 1 phiên |
| S1. Chưng cất KL | Thầy fp16 ở **cuda:1**, ép theo đích của cache (teacher forcing, **không sinh**), cho logits của chữ + 8 codebook đầu. Student ở **cuda:0** học KL(thầy ‖ student). Logits chữ của thầy cắt về đúng các id student giữ rồi chuẩn hoá lại; nếu G0 thấy xác suất ngoài bảng > 2% thì gom phần đó vào một id "khác" và **không** chuẩn hoá lại | KL chữ + KL audio, trọng số chữ lớn hơn (c₀ = 100 như paper là cho RL; ở đây chọn ở G1) | 4–8 tuần Kaggle **[TÍNH]**, tuỳ tốc độ thầy |
| S2. QAT W8 | `qat.py`, chỉ lượng tử trọng số (`quant_act=False`, cho w8a16 trên NPU), giữ embedding và đầu ra chữ ở fp16; LR nhỏ | Như S1 | 1–2 phiên |
| S3. RL (tuỳ chọn) | GRPO thưởng chrF/BLEU chữ, **có KL neo về thầy** | | Để sau |

Lý do chọn KL chứ không SFT: student của huybik học SFT thường kém ~14 chrF sau 100K bước, còn 300 bước chưng cất được nhiều hơn 32.000 bước SFT cuối **[ĐÃ KIỂM, theo huybik]**.

Lý do S3 phải có KL neo: GRPO thường làm student của huybik sụp **[ĐÃ KIỂM, theo phone-student.md]**.

**Nút thắt là thầy [TÍNH, CHƯA KIỂM]:**
- Student mỗi khung chạy temporal (~87M) + depformer **8 bước** (chỉ mã đích, ~14M mỗi bước) ≈ ~200–230M tham số → ~1,3 GFLOP train/khung → ~9.000–10.000 khung/s trên một T4 (giả định ~12 TFLOPS thực mỗi T4). Số cũ ở NOTES §10.2 tính 16 bước depformer nên quá bi quan.
- Thầy chỉ forward: ~2 × 3B ≈ 6 GFLOP/khung → **~2.000–4.000 khung/s** trên T4 còn lại. Vậy thầy quyết định tốc độ: 30 giờ/tuần ≈ **0,2–0,4 tỉ khung/tuần**.
- Ngân sách S1: **1–2 tỉ khung (≈ 3–5 lượt trên cache), 4–8 tuần**. Để so: huybik fine-tune 3B hai chiều dùng ~2,4 tỉ khung **[TÍNH]**.
- **Luật đổi (đặt ở G0):** nếu thầy < 2.000 khung/s thì chỉ chạy thầy trên **1/2 số batch** (KL), các batch còn lại học CE theo nhãn của cache. Trước khi dùng luật này, ở G1 chạy 1 shard theo cả hai cách (KL toàn phần vs nửa KL nửa CE) và so loss val. Không tính sẵn logits: cách đó vẫn tốn đúng chừng ấy lượt chạy thầy, lại cần ~220 GB.

## 4. Cổng (dừng hoặc đổi hướng)

| Cổng | Điều kiện qua | Nếu trượt |
|---|---|---|
| G0 thầy | fp16 trên T4 không NaN; chrF FLEURS-en ≥ 36 (bản gốc 38,2). Đo thêm: khung/s (cho luật đổi ở §3), và **phần xác suất chữ của thầy nằm ngoài bảng id của student** (trung bình mỗi vị trí) | NaN/chrF thấp: chạy thầy fp32 (chậm ~2×). Xác suất ngoài bảng > 2%: thêm một id "khác" gom phần đó, không chuẩn hoá lại |
| G1 overfit | 1 shard: loss chữ < 0,1 và đọc lại ra đúng câu. Nếu G0 bật luật đổi ở §3: chạy thêm shard đó theo cách nửa KL nửa CE và so loss val với KL toàn phần | Sửa code; không train tiếp |
| G2 sau 1 phiên | Loss KL val giảm, và chrF val (chạy tự do, đo 3 lần trong phiên) tăng ở 2 lần đo cuối. Không đặt ngưỡng số vì chưa có đường học nào để so | Thử d = 1024 (~250M) hoặc thêm loss luồng nguồn |
| G3 cuối | chrF ≥ 30, WER ≤ 20%, LM ≤ 25 ms/khung trên S25+ | Tăng cỡ hoặc giữ 16 codebook |

## 5. Code sẽ viết (`src/s2s-en-vi/`)

- `student.py`: cấu hình `LMModel` của student và bảng id chữ.
- `cache.py`: đọc shard của huybik, cắt 17 hàng, ghi int16.
- `distill.py`: vòng train KL thầy → student trên 2×T4, có lệnh `check` (overfit 1 shard), lưu/tiếp checkpoint, đẩy HF private.
- Dùng lại `qat.py` cho S2.
- Đã viết (11/12/2026): `cache.py`, `teacher.py` (G0 ép theo đích), `evaluate.py` (chrF chạy tự do, G0/G2/G3), `student.py` (144,2M tham số), `prune.py` (khởi tạo bằng cách tỉa thầy), `distill.py` (S1, S2, G1, `check` trên CPU). Chưa đo WER của tiếng nói ra (cần ASR) và ms/khung trên máy.

## 5b. Tuỳ chọn bỏ depformer: head song song (11/12/2026)

**Vì sao:** depformer bắt điện thoại chạy 8 bước tuần tự mỗi khung (mỗi bước một lượt gọi nhỏ, khó tận dụng NPU). Muốn sinh 8 codebook trong **một** lượt.

**huybik đã thử [ĐÃ KIỂM, `weights/student_heads14/config.json` và `archive/student_heads_coreml6/README.md` trên HF]:**
- Student 1,28B, 14 lớp, `audio_heads: parallel` = một lớp linear cho mỗi codebook đích, thay depformer. **Delay đích dạng bậc thang `[0, 1, 2, …, 7]`** (thầy: `[0, 2, …, 2]`), luồng nguồn giữ `[0, 2, …, 2]`.
- Kết quả trên FLEURS (chỉ chữ): Anh → Việt **chrF 38,04** so với 34,53 của student depformer; Việt → Anh 39,80 so với 35,65. Trung bình 11 bộ test: 42,48 so với 39,48. Đổi lại **xong muộn hơn ~0,8–0,9 s** (End Offset 2,1 s so với 1,18 s).
- Trên iPhone 13 Pro Max: 53 ms/khung, LM chạy trên Neural Engine thành 2 lượt gọi; RAM 541 MB so với 1,8 GB của bản depformer.
- Đã chuyển vào `archive/` ngày 05/12/2026, README chỉ ghi "để app không liệt kê nữa", **không nói lý do** **[CHƯA KIỂM]**. README ghi "16 codebook" nhưng config là 8 đích + 8 nguồn; tin config.

**Chọn: head song song + delay bậc thang** (cách (a) ở dạng đơn giản nhất, giống huybik). Lý do:
- Với delay bậc thang, ở mỗi bước codebook k là của khung âm thanh t − k, còn codebook k − 1 của cùng khung đó đã sinh ở bước trước và đã vào temporal làm đầu vào. Vậy phụ thuộc giữa các codebook **vẫn giữ được, không tốn thêm phép tính** (kiểu MusicGen). Đây chính là "điều kiện nhẹ giữa codebook" của VocalNet-M2, chỉ là đi qua thời gian.
- Là cách duy nhất có số đo thật trên đúng bài toán này, và chất lượng còn **tăng**.
- Không chọn (b) local transformer gom khung: vẫn là một mạng nhỏ chạy thêm mỗi khung, nhiều code hơn, chưa ai đo trên Hibiki. Không chọn (c) depformer 1 lớp: vẫn 8 bước tuần tự, không giải được vấn đề độ trễ. (c) để làm phương án lùi nếu tiếng nói ra kém.

**Compute mỗi khung [TÍNH, đếm tham số của `student.py`, bỏ qua phần attention theo ngữ cảnh]:**

| | Depformer (hiện tại) | Head song song |
|---|---|---|
| Temporal + head chữ | ~84M MAC (+ ~14M attention khi đủ 750 khung) | như cũ |
| Sinh 8 codebook | 8 bước × ~14,3M = **~114M MAC**, 8 lượt tuần tự | 8 × 768 × 2048 = **~12,6M MAC**, 1 lượt |
| Tổng | ~200M MAC, 9 lượt gọi | **~97M MAC (−50%), 1 lượt gọi** |
| Tham số | 144,2M | **~125M** |

**Cái giá:** codebook cuối trễ 7 khung thay vì 2, nên tiếng Việt phát ra **muộn thêm 5 khung = 400 ms** **[TÍNH]**: đây là phần do delay, chắc chắn có. `LMGen` của moshi trả **cả chữ** trễ `max_delay = max(delays)` bước, nên chữ cũng chậm thêm 0,4 s y như vậy (trên máy có thể hiện chữ sớm qua `on_text_hook`, tiếng thì không). Số ~0,9 s của huybik **[ĐÃ KIỂM]** vì thế gồm ~0,4 s do delay và ~0,5 s còn lại không tách được (hai student khác cỡ, khác quá trình train) **[TÍNH]**. Dự trù **0,4 s chắc chắn, có thể tới ~0,9 s**; lần so Kaggle mới cho số thật (`evaluate.py` hiện chưa ghi End Offset, thêm nếu cần quyết định). Nếu quá muộn: thử delay `[0, 1, 1, …, 1]` (acoustic sớm hơn hiện tại 1 khung, nhưng 7 codebook acoustic của một khung sinh cùng lúc, không phụ thuộc nhau: rủi ro chất lượng tiếng); `student.config(..., delays=...)` cho phép đổi.

**Code:**
- `student.py`: `config(V, audio_heads="parallel")` đặt delay bậc thang; `ParallelLMGen` (con của `LMGen`, sinh 8 codebook một lượt). `ParallelLM` (con của `LMModel`): `LMModel.__init__` luôn dựng depformer khi `dep_q > 0` và dựng `self.linears` với đầu vào `depformer_dim`, nên `ParallelLM.__init__` gọi lớp cha với `depformer_dim = dim` (768, để `self.linears` thành 8 linear 768 → 2048) và `depformer_num_layers = 0`, rồi đặt `depformer`, `depformer_in`, `depformer_emb`, `depformer_text_emb`, `depformer_norms` về `None` (không còn tham số nào của depformer). Ghi đè `forward_depformer_training` (đường train/KL: 8 head đọc thẳng `transformer_out`, ra `[B, 8, T, 2048]`); `LMGen` không gọi `forward_depformer` mà gọi `depformer_step`, nên `ParallelLMGen` ghi đè `depformer_step` và `_init_streaming_state` (lớp cha chỉ tạo `graphed_depth` khi có depformer). `student.py` tự kiểm số tham số ~125M.
- `distill.py`: KL audio vẫn so theo **khung âm thanh và codebook** (moshi đã bỏ delay ở cả hai phía), chỉ lấy giao của hai mask, vì delay của student và thầy khác nhau ở cuối chuỗi. Cờ `--audio-heads parallel`.
- `evaluate.py`: dùng `ParallelLMGen` khi model là `ParallelLM`.
- `prune.py`: tỉa temporal, embedding, chữ như cũ; bỏ phần depformer; 8 head để khởi tạo ngẫu nhiên (đầu ra depformer của thầy không cùng không gian với temporal). Lưu ý: temporal tỉa từ thầy học với delay 2, giờ nhận delay bậc thang, nên KL phải kéo lại **[CHƯA KIỂM]**.

**So trên Kaggle (cùng ngân sách, 1 phiên mỗi bên):** prune → distill 1 phiên với `--audio-heads depformer` và `parallel`; so loss KL val (chữ, audio), chrF FLEURS-en (`evaluate.py`, 200 câu), ms/khung của LM. Ms/khung đo thật phải trên S25+ sau khi xuất; trên T4 chỉ để tham khảo.

```
python prune.py W --cache D --ids text_ids.json --audio-heads parallel --out out_par/student_pruned.pt
python distill.py train --resume out_par/student_pruned.pt --cache D --teacher W --ids text_ids.json --out out_par \
    --tokenizer T --mimi M --fleurs data/fleurs/en_vi_test.jsonl --eval-every 2000      # bản depformer: bỏ --audio-heads, out/
python evaluate.py --student out_par/student.pt --ids text_ids.json --mimi M --tokenizer T --manifest data/fleurs/en_vi_test.jsonl --n 200
```

Đã kiểm trên CPU (11/12/2026): `student.py` (125,2M), `distill.py check` (bản song song overfit KL 1,93 → 0,60; token sinh streaming bằng argmax của forward lúc train ở cả hai bản), `prune.py check` (bản song song nhận đúng các trọng số tỉa của bản depformer).

## 6. Chưa biết

- Kaggle có tải được thầy 3B không (6,3 GB bf16 → fp16), và có chạy fp16 ổn không (G0).
- Shard thật có đúng thứ tự [chữ, 16 đích, 16 nguồn] không (kiểm bằng `cache.py check`), và chữ trong cache là id của tokenizer nào (vi6k?).
- Tốc độ thật trên T4 của thầy và của student.
- Bỏ loss luồng nguồn có làm hỏng việc học không (G2).
- Giấy phép cache; thầy là CC BY-NC-SA nên student cũng chỉ dùng cho nghiên cứu **[TÍNH]**.
