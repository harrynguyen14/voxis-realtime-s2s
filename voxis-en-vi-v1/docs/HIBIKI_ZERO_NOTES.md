# Ghi chú Hibiki-Zero cho P1 (Anh → Việt, chạy trên điện thoại)

*Ngày: 11/12/2026. Chỉ là ghi chú nghiên cứu: không viết code train, không chạy Kaggle, không gọi API trả phí. Kế hoạch chính vẫn là [P1_TRAIN_PLAN.md](P1_TRAIN_PLAN.md); file này không sửa nó.*

**Nhãn độ tin cậy** (như P1_TRAIN_PLAN):
- **[ĐÃ KIỂM]**: đọc tận nguồn (paper, model card, config, ghi chú/log của người làm), ngày 11/12/2026. Số của người khác ghi "[ĐÃ KIỂM, theo X]" nghĩa là đã đọc đúng chỗ X viết, **chưa tự đo lại**.
- **[TÍNH]**: suy ra bằng công thức từ số đã kiểm, chưa chạy.
- **[CHƯA KIỂM]**: ước đoán, phải đo trước khi dựa vào.

---

## 0. Tóm tắt

1. **Hibiki-Zero gốc chỉ nói tiếng Anh ở đầu ra** (Pháp/TBN/BĐN/Đức → Anh) **[ĐÃ KIỂM]**. Nhưng **đã có người làm xong Anh → Việt trên chính Hibiki-Zero 3B**: repo [huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx) có một model **hai chiều Việt ↔ Anh** (`twoway_grpo1400`), đã SFT và GRPO, phát hành công khai, giấy phép CC BY-NC-SA 4.0 **[ĐÃ KIỂM]**. Anh → Việt trên FLEURS-en test: **chrF 38,2, BLEU 17,6** (trên chữ đầu ra), End Offset 1,4 s **[ĐÃ KIỂM, theo ghi chú huybik]**.
2. **Cách họ làm cho tiếng Việt ở đầu ra:** thay 6.000 ô của tokenizer 48k bằng âm tiết tiếng Việt (tiếng Anh giữ nguyên), **giữ nguyên Mimi**, train full 3B trên ~8.500 giờ cặp Anh → Việt (Libriheavy + Common Voice, tiếng Việt do VieNeu-TTS đọc bằng giọng người nói), rồi GRPO **[ĐÃ KIỂM, theo huybik]**. Tốn ~42 giờ H100 cho SFT hai chiều + ~8 giờ cho GRPO **[TÍNH]**.
3. **Đã có bản chạy trên điện thoại:** model nhỏ 1,39 tỉ tham số (cắt từ 3B, chưng cất, GRPO) chạy **73 ms/khung (dưới 80 ms = thời gian thực)** trên Snapdragon 8 Gen 1 qua NPU; bản 3B (8-bit) có sẵn file biên dịch cho **Snapdragon 8 Elite (chip của S25+)**, đo **48,9–91,7 ms/khung** trên ba chip 8 Gen 3 / 8 Elite / 8 Elite Gen 5 **[CHƯA KIỂM: số thuật lại trong ghi chú huybik, repo đo gốc không mở được]**.
4. **Chưa ai công bố model kiểu Hibiki nhỏ (60–300M) mà không có text backbone** **[CHƯA KIỂM: tìm một lần, không thấy]**. Nhỏ nhất có công bố là Hibiki-M 1,7B (paper Hibiki 2025); nhỏ nhất của cộng đồng là 1,39B của huybik, cả hai đều khởi đầu từ trọng số model lớn rồi chưng cất.
5. **Khuyến nghị: hướng A "có thầy"**: train model nhỏ ~160M trên Kaggle, **học theo** model 3B Anh → Việt có sẵn của huybik (chưng cất) và dùng cache Mimi Anh → Việt công khai của họ. **Không thuê GPU fine-tune 3B (B)**: việc đó người ta đã làm xong; dùng bản của họ làm mốc chất lượng và mốc tốc độ trên S25+. Ba bước đầu ở §11.

---

## 1. Kiến trúc Hibiki-Zero ([2602.11072](https://arxiv.org/abs/2602.11072), §3.1, §4.1)

| Phần | Chi tiết | Nhãn |
|---|---|---|
| Codec | **Mimi**: causal, streaming, 24 kHz, **12,5 khung/s** (80 ms), RVQ tới 32 mức, mỗi mức 2.048 mã. Mức 1 là "semantic" (học theo WavLM), mức 2+ là "acoustic". Hibiki-Zero dùng **Q = 16** mức. | [ĐÃ KIỂM] |
| Temporal Transformer | d = 2048 (FFN gated 8192), **28 lớp**, 16 head, attention cục bộ 3.000 token (= 4 phút), ~2B tham số. Mỗi bước nhận tổng embedding của mọi token bước trước. | [ĐÃ KIỂM] |
| Depth Transformer | d = 1024 (gating 4096), 6 lớp **cho mỗi codebook**, 16 head. Sinh lần lượt 16 mã của luồng ra, rồi 16 mã của luồng vào (luồng vào chỉ khi train; khi chạy thì dùng mã thật của mic). | [ĐÃ KIỂM] |
| Luồng chữ ("Inner Monologue") | Một luồng token chữ có PAD, căn theo thời gian với tiếng nói ra; đặt **trước** mức semantic. Chữ dự đoán từ Z_t bằng một lớp tuyến tính. Đây là "giàn giáo" cho tiếng nói và là chỗ tính thưởng RL. | [ĐÃ KIỂM] |
| Acoustic delay | Mã acoustic trễ **2 bước** so với semantic. Config: `delays` = 0 cho chữ và semantic, 2 cho mức 2–16 của cả hai luồng. | [ĐÃ KIỂM, paper + `config.json`] |
| Cỡ cuối | Sau khi chưng cất (chia sẻ trọng số depformer giữa các codebook: lịch `[0..7, 8×8]`, tức codebook 9–16 dùng chung một bộ) còn **3B**. File bf16: 6,26 GB. | [ĐÃ KIỂM, config + HF] |
| Bộ từ vựng chữ | SentencePiece 48.000 (`tokenizer_spm_48k_multi6_2.model`), `text_card` 48000. | [ĐÃ KIỂM, config] |
| Điều kiện người nói | `conditioners: {}`: **không có** vector người nói, không có nhãn điều kiện. | [ĐÃ KIỂM, config] |

**Text backbone:** Temporal khởi tạo từ **Helium-1 2B** (LLM chữ của Kyutai, train trên Common Crawl lọc, Wikipedia, StackExchange, peS2o) **[ĐÃ KIỂM, paper §4.2.1 + model card]**. Paper không nói bộ từ vựng của Helium gồm những ngôn ngữ nào ngoài 5 ngôn ngữ của model.

## 2. Các bước train và số liệu (§4.2)

Mọi bước: AdamW (0,9; 0,95), weight decay 0,1, lịch cosine **[ĐÃ KIỂM]**.

| Bước | Dữ liệu | Số bước × batch | LR | Nhãn |
|---|---|---|---|---|
| 0. Text backbone | Helium-1 2B có sẵn | — | — | [ĐÃ KIỂM] |
| 1. Tiền train audio (một luồng) | Audio đa ngôn ngữ: ~12% mỗi ngôn ngữ nguồn, 50% tiếng Anh, < 2% tiếng Ý. Xong thì nhân đôi depformer cho hai luồng. | **1K** × 144 (bản v1); bản dịch v2 ghi **1 triệu** bước | 2e-4 | [CHƯA KIỂM: v1 và v2 khác nhau, 1 triệu hợp lý hơn cho tiền train] |
| 2. Dịch thô (coarse) | **40.000 giờ mỗi ngôn ngữ nguồn** (4 × 40k): 4 triệu đoạn một người nói, 30–75 s; Whisper large-v3 → tách câu (spaCy) → MADLAD-3B dịch từng câu → TTS có giọng người nói (10 s mẫu) → chèn im lặng (§3). Loss trên cả hai luồng, có nhiễu nguồn, có token EOS. | **500K** × 96 | 3e-5 | [ĐÃ KIỂM] |
| 3. Tinh chỉnh | < **200 giờ** tổng, tạo lại bằng TTS "ngừng tự nhiên" | **1K** × 16 | 1e-6 | [ĐÃ KIỂM] |
| 4. Chưng cất sang bản nhẹ | Cùng dữ liệu bước 3, depformer chia sẻ trọng số | **20K** bước | — | [ĐÃ KIỂM] |
| 5. RL (GRPO) | Dữ liệu bước 2 | **2.000** cập nhật, batch 32, nhóm G = 4, τ = 20 | 2e-7 | [ĐÃ KIỂM] |

- **Phần cứng:** model cuối train trên **48 GPU H100** (model card). Paper không nêu số giờ GPU **[ĐÃ KIỂM]**.
- **Khối lượng đã thấy ở bước 2:** 500K × 96 chuỗi; nếu mỗi chuỗi tối đa 120 s (model card nói train tới 120 s) thì ≤ 72 tỉ khung ≈ ≤ 1,6 triệu giờ audio đã đi qua, tức ~10 lượt trên 160k giờ **[TÍNH]**.
- **Đa ngôn ngữ giúp:** ở 100K bước, model đa ngôn ngữ ≈ model một ngôn ngữ dù mỗi ngôn ngữ chỉ có 1/4 số bước; model một ngôn ngữ gần như 0 BLEU với ngôn ngữ khác (bảng 4 phụ lục) **[ĐÃ KIỂM]**.

## 3. Căn thô bằng chèn im lặng (§3.2) và TTS

- Chỉ cần **căn theo câu**: X và Y có cùng số câu, câu i của Y là bản dịch câu i của X **[ĐÃ KIỂM]**.
- Câu i của Y bị đẩy lùi δ_i ~ U(0, δ × d_i) sau lúc câu i của X bắt đầu (d_i = độ dài câu nguồn, **δ = 0,5**). Thêm im lặng U(0, μ) ở dấu phẩy, hai chấm… theo transcript của Y (**μ = 2 s**) **[ĐÃ KIỂM]**.
- **Vì sao δ < 1:** nếu đợi hết câu (δ_i = d_i), RL không dạy được model nói trước khi câu nguồn kết thúc; độ trễ chỉ xuống ~6 s (ablation B). μ = 0 (chỉ im lặng giữa câu) cho chất lượng và độ trễ đều kém hơn (ablation C) **[ĐÃ KIỂM]**.
- **TTS "ngừng tự nhiên"** (§3.2.2): TTS kiểu Delayed Streams Modeling, ra đồng thời audio và chữ nên điều khiển được lúc phát từng từ; **nhái giọng từ ≤ 10 s mẫu**. Dùng để tạo lại Y⁺ có chỗ ngừng tự nhiên, giọng người nói X **[ĐÃ KIỂM]**.
- So với Hibiki 2025: Hibiki căn **từng từ** bằng perplexity của model dịch chữ ("contextual alignment"); Hibiki-Zero bỏ hẳn bước đó **[ĐÃ KIỂM]**.

## 4. GRPO giảm trễ (§3.3, §4.2.5)

- Với mỗi câu nguồn, model cũ π_old sinh **G = 4** bản dịch (T = 1.500 khung = 120 s, nhiệt độ 0,8, top-k 250) **[ĐÃ KIỂM]**.
- **Thưởng theo quá trình**, chỉ dựa **BLEU trên luồng chữ** của chính model: r_t = (1 − α)·BLEU(chữ đã nói tới khung t, bản dịch các câu nguồn đã nghe xong tới t) + α·BLEU(toàn bộ chữ, toàn bộ bản dịch). Tính mỗi **n_w = 8 từ nguồn**; **α = 0,4** **[ĐÃ KIỂM]**.
- Chuẩn hoá thưởng theo nhóm ở từng mốc; advantage tại t = tổng thưởng chuẩn hoá ở các mốc sau t. Mục tiêu PPO-clip (ε = 0,2), **không KL** (để đỡ bộ nhớ); trọng số loss chữ c₀ = 100, mỗi codebook audio c_q = 1 **[ĐÃ KIỂM]**.
- α lớn → chất lượng cao hơn, trễ hơn; n_w < 8 không đổi gì đáng kể; dùng bản dịch đầy đủ làm tham chiếu ở mốc giữa (thay vì tiền tố theo câu) → chất lượng tốt hơn nhưng trễ hơn **[ĐÃ KIỂM]**.
- Tác dụng đo được (bảng 5, tiếng Pháp short-form, từ bản tinh chỉnh sang bản RL): LAAL 4,0 → 2,8 s, End Offset 3,5 → 2,1 s, ASR-BLEU 33,9 → 34,6 **[ĐÃ KIỂM]**.

## 5. Kết quả chính (bảng 1, 2; short-form = Europarl-ST, long-form = Audio-NTREX-4L)

| | ASR-BLEU short | Speaker sim short | LAAL short (s) | ASR-BLEU long | Speaker sim long | LAAL long (s) |
|---|---|---|---|---|---|---|
| Seamless (4 ngôn ngữ) | 27,3–33,6 | 19–24 | 2,7–3,1 | 23,9–25,6 | 36–48 | 6,2–7,3 |
| Hibiki (chỉ Pháp) | 31,8 | 35,7 | 3,5 | 26,4 | 52,8 | 6,8 |
| **Hibiki-Zero (4 ngôn ngữ)** | **28,6–34,6** | **49,5–57,0** | **2,8–3,1** | **28,3–31,5** | **61–66** | **5,6–6,3** |

**[ĐÃ KIỂM]**; thứ tự cột đọc từ bản HTML, đã đối chiếu với câu trong bài ("hơn Hibiki 3 điểm ASR-BLEU short-form", "hơn Seamless > 5 điểm và > 20 điểm speaker sim ở long-form"). Đánh giá người (MOS 0–100): Hibiki-Zero 62–74 chất lượng, 61–70 giống giọng; Seamless 11–16 và 21–33 **[ĐÃ KIỂM]**.

## 6. Thêm tiếng Ý làm ngôn ngữ **đầu vào** (§4.6, bảng 3, 6)

- **Dữ liệu:** < 1.000 giờ mỗi ngôn ngữ, chú thích bảng ghi **850 giờ**, cùng cách tạo dữ liệu thô như bước 2 **[ĐÃ KIỂM]**.
- **Train gì:** từ model **base sau bước 2** (chưa tinh chỉnh, chưa RL), "fine-tune và áp RL **chỉ cho Ý → Anh**". Paper **không nói** có đóng băng phần nào, số bước hay LR **[ĐÃ KIỂM: không có]**. Không thấy chữ nào về LoRA, nên có lẽ là fine-tune toàn bộ **[CHƯA KIỂM]**.
- **Kết quả** (short-form): base 14,3 ASR-BLEU (chỉ nhờ < 2% tiếng Ý lúc tiền train audio) → fine-tune 31,0 → + RL **31,9**, LAAL 3,5 s; Seamless 32,0, LAAL 3,5 s; speaker sim 54 so với 22 của Seamless **[ĐÃ KIỂM]**.
- **Không quên ngôn ngữ cũ nhiều:** long-form 4 ngôn ngữ cũ, ASR-BLEU lệch −1,2 tới +0,4; speaker sim giảm 1,5–5,7; End Offset tăng 0–0,7 s **[ĐÃ KIỂM]**.
- **Khác với ta:** tiếng Ý là **đầu vào**, đầu ra vẫn tiếng Anh. Ta cần tiếng Việt ở **đầu ra**: phải học chữ Việt, tiếng nói Việt, giọng Việt. Khó hơn hẳn; paper không có thí nghiệm nào như vậy **[ĐÃ KIỂM]**.

## 7. Hibiki-Zero thừa hưởng gì từ Hibiki 2025 ([2502.03382](https://arxiv.org/abs/2502.03382))

- Cùng khung multistream của Moshi, cùng Mimi, cùng Inner Monologue, cùng acoustic delay 2, cùng cách sinh dữ liệu (Whisper → MADLAD-3B → TTS nhái giọng 10 s → chèn im lặng), cùng 40K giờ mỗi ngôn ngữ, cùng batch 96 / LR 3e-5 **[ĐÃ KIỂM]**.
- Hibiki: Temporal d = 2560, 24 lớp, context 40 s, 2,2B; depformer chưng cất 1,1B → 449M (4 lớp, chia sẻ codebook 9–16, embedding hạng thấp 128), tổng 2,7B. Text backbone tự tiền train 600K bước × 1.024 chuỗi × 4.096 token; audio 1.450K bước. Dịch 150K bước; tinh chỉnh ~900 giờ, 8K bước **[ĐÃ KIỂM]**.
- **Giữ giọng ở Hibiki:** nhãn "điểm giữ giọng" 5 mức (very_bad…very_good, theo phân vị speaker sim) cộng vào đầu vào mỗi bước; khi chạy dùng very_good + **classifier-free guidance γ = 3** (cần batch 2). Speaker sim 0,42 → 0,48; γ = 10 làm hỏng tiếng **[ĐÃ KIỂM]**. Hibiki-Zero **không** dùng cơ chế này (config không có conditioner; paper không nhắc) **[ĐÃ KIỂM]**.
- **Hibiki-M (bản trên máy):** **1,7B**, Temporal d = 2048, **16 lớp**, chỉ **8 codebook** mỗi luồng; qua cùng các bước tiền train chữ và audio, rồi **chưng cất mềm từ Hibiki** ở bước dịch, rồi tinh chỉnh **[ĐÃ KIỂM]**. Kết quả (CVSS-C / Audio-NTREX): ASR-BLEU 33,7 / 25,0 so với Hibiki 35,5 / 26,6; speaker sim 0,34 / 0,39 so với 0,41 / 0,48 (do 8 thay vì 16 codebook) **[ĐÃ KIỂM]**. **Nhanh hơn thời gian thực trên iPhone 16 Pro** suốt một phút, cả với batch 2 cho CFG; paper không ghi ms/khung, không ghi cách lượng tử **[ĐÃ KIỂM]**. HF có `kyutai/hibiki-1b-*` (pytorch, MLX, Rust, q8, q6k) **[ĐÃ KIỂM]**.

## 8. Code, trọng số, tokenizer, Mimi

| Thứ | Sự thật | Nhãn |
|---|---|---|
| [github.com/kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero) | **Chỉ có code chạy** (server, batch generate), MIT. Không có code train hay code tạo dữ liệu. Cần GPU NVIDIA, "8 GB VRAM nên chạy được, 12 GB là chắc". | [ĐÃ KIỂM] |
| [kyutai/hibiki-zero-3b-pytorch-bf16](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16) | **CC BY-NC-SA 4.0** (phi thương mại, chia sẻ cùng giấy phép). File: LM 6,26 GB, Mimi 385 MB, tokenizer 857 KB. Batch nhanh gấp 3 thời gian thực trên một H100. Một người nói, một ngôn ngữ mỗi phiên. | [ĐÃ KIỂM] |
| Tokenizer `48k_multi6_2` **có viết được tiếng Việt không?** | **Viết được nhưng rất tốn**: 4,13 mảnh/từ, 42,5% là mảnh byte, ~15 token/s tiếng nói, trong khi luồng chữ chỉ có 12,5 ô/s; 81,6% câu vượt 12,5 token/s. Tức là không theo kịp tiếng nói. | [ĐÃ KIỂM, theo [vi-tokenizer.md của huybik](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/vi-tokenizer.md); tôi không tự mở file tokenizer] |
| Bản đổi tokenizer `vi6k` | Thay 6.000 ô mà tiếng Anh không dùng bằng chữ cái và âm tiết tiếng Việt; vẫn 48.000 ô nên mọi shape giữ nguyên; tiếng Anh tách y hệt trên 3,6 triệu câu. Tiếng Việt: **1,28 mảnh/từ, 0,1% byte, 4,7 token/s**. Hàng mới khởi tạo bằng trung bình các mảnh cũ ghép thành nó. | [ĐÃ KIỂM, theo huybik] |
| [Mimi](https://huggingface.co/kyutai/mimi) | **96,2M tham số**, **CC BY 4.0** (dùng thương mại được). 12,5 Hz; 8 codebook = 1,1 kbps, 16 = 2,2 kbps. | [ĐÃ KIỂM] |
| Mimi với tiếng Việt | WER (Qwen3-ASR) FLEURS-vi: gốc 4,6%; qua Mimi 32 / **16** / 8 codebook: 7,4 / **8,9** / 15,7%. Tiếng Anh: 3,5 → 4,4 / 4,9 / 6,1%. Thanh điệu còn (8,7% khi bỏ dấu). 16 codebook nằm giữa Opus 12 và 6 kbps ở cả hai thứ tiếng. Họ kết luận **không cần train lại Mimi**. | [ĐÃ KIỂM, theo [teacher-next.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/teacher-next.md)] |

## 9. Tiếng Việt: người khác đã làm gì

**Repo [huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx)** (MIT; trọng số CC BY-NC-SA 4.0), cùng An Quách (anquachdev). Đọc ngày 11/12/2026:

- **Hướng:** đầu tiên Việt → Anh (từ 06/2026), từ 10/11/2026 **một model hai chiều** Việt ↔ Anh, chiều ra theo ngôn ngữ nghe được, không có bước nhận diện ngôn ngữ **[ĐÃ KIỂM]**.
- **Cách train:** **full fine-tune 3B, không LoRA**. LoRA r32 (cả đầu chữ và audio) thất bại ở Việt → Anh (lặp, rỗng); full SFT 224 giờ, 4,5 giờ H100 (~9 USD) mới lên chrF 19,6 **[ĐÃ KIỂM, theo model card]**. fp32 master + bf16 autocast, H100/H200 80 GB trở lên; đỉnh bộ nhớ 74,9 GB **[ĐÃ KIỂM]**.
- **Chạy hai chiều** (`twoway_sft`): hai chiều mỗi chiều ~8.500 giờ cache, batch 8.192 khung, LR đỉnh 3e-6, **287.558 cập nhật × 0,52 s ≈ 41,5 giờ H100** **[ĐÃ KIỂM số bước và s/bước; TÍNH tổng giờ]**. Anh → Việt FLEURS-en dev chrF 6,4 → 23,9 (mốc tốt nhất); Việt → Anh mất ~1,5–2 chrF **[ĐÃ KIỂM, theo two-way.md]**.
- **GRPO** (`grpo_twoway`): 1.400 cập nhật được chọn; 200 cập nhật ~70 phút → **~8 giờ H100** **[TÍNH]**. 11 bộ test: chrF trung bình 41,1 → 45,5; End Offset FLEURS 3,5 → 1,4 s (Anh → Việt), LAAL chữ 5,0 → 2,5 s **[ĐÃ KIỂM, theo grpo.md]**.
- **Kết quả Anh → Việt của `twoway_grpo1400`** (chữ đầu ra): FLEURS-en test **chrF 38,2 / BLEU 17,6**; `en-vi-val-en` (CV / Libriheavy) 39,1 / 45,6 chrF **[ĐÃ KIỂM, theo phone-student.md]**. Tiếng nói đầu ra Anh → Việt: WER 14,0% so với chữ của chính nó (80 câu FLEURS) **[ĐÃ KIỂM, theo teacher-next.md]**.
- **Lỗi đã biết:** nghe nhầm chiều. 18/100 câu tiếng Anh hội thoại (OneVoice) bị trả ra tiếng Anh; sửa tạm bằng "mồi" một câu ngắn đúng ngôn ngữ (`--speaking`) **[ĐÃ KIỂM]**. Chỉ làm Anh → Việt một chiều thì tránh được lỗi này **[TÍNH]**.
- **Model cho điện thoại** (`student_grpo2000`): **1,39B**, 10 lớp cắt từ 28 lớp, depformer 3 lớp, **8 codebook**. Cắt → chưng cất KL từ 3B → GRPO 2.000 → lượng tử 6-bit. SFT thường (không chưng cất) thiếu ~14 chrF sau 100K bước. Anh → Việt FLEURS-en test chrF **34,5** (thầy 38,2); speaker sim ~0,29 **[ĐÃ KIỂM]**. Trên Snapdragon 8 Gen 1 (QNN w8): **73 ms/khung, kịp thời gian thực**; w4 64 ms nhưng rơi chữ **[ĐÃ KIỂM, theo android-app.md]**.
- **3B trên điện thoại:** A15 (iPhone 13 Pro Max) 123 ms/khung (Core ML 6-bit); Snapdragon 8 Gen 1: 139–170 ms. **8 Gen 3 / 8 Elite / 8 Elite Gen 5: 48,9–91,7 ms/khung ở w8**, đo bằng đồ thị của An **[CHƯA KIỂM: số thuật lại; repo đo gốc [anthoai97/onevoice-ai-challenge](https://github.com/anthoai97/onevoice-ai-challenge) trả 404; không biết số nào ứng với 8 Elite]**. Ngân sách là 80 ms/khung.
- **Phát hành:** [huybik/hibiki-zero-vi-full-sft](https://huggingface.co/huybik/hibiki-zero-vi-full-sft) `release/`: `twoway_grpo1400` (PyTorch, MLX q6, Core ML 6-bit, QNN w8/w4), `student_grpo2000` (MLX, Core ML, QNN w8/w4 chỉ cho 8-gen1). [anquachdev/connect-hibiki-zero-vi](https://huggingface.co/anquachdev/connect-hibiki-zero-vi): bản 3B cho **`snapdragon/8-elite` (SM8750)**, 8-gen3, 8-elite-gen5, X Elite; 9 file QNN context (w8a16, QAIRT 2.50) + `host/` **[ĐÃ KIỂM]**. Đầu ra Mimi của bản 8-elite là 8 codebook (`mimi_decoder_cb8`) **[ĐÃ KIỂM, tên thư mục]**.
- **Dữ liệu:**
  - [anquachdev/en-vi-speech-20k](https://huggingface.co/datasets/anquachdev/en-vi-speech-20k): 22,3 triệu dòng, ~47k giờ tiếng nói thật, xây bằng code của huybik; config `en_speech` 3,5 triệu dòng train, 9,5k validation **[ĐÃ KIỂM]**.
  - [anquachdev/mimi-en-vi-speech-20k](https://huggingface.co/datasets/anquachdev/mimi-en-vi-speech-20k): cache Mimi `[33, T]` (1 hàng chữ + 16 codebook Anh + 16 codebook Việt), **chữ Anh** căn theo tiếng Anh, nguồn pho / vivoice / giga, tức là chiều **Việt → Anh** **[ĐÃ KIỂM, theo card]**. Gated; tài khoản `harryrobert` **chưa được duyệt**, nên chưa xem được file.
  - [huybik/hibiki-zero-vi-full-sft (dataset)](https://huggingface.co/datasets/huybik/hibiki-zero-vi-full-sft): **công khai**, có `en-vi/en-vi-grounded-v2/` = cache **Anh → Việt** của `en_speech` (chữ Việt căn bằng CTC wav2vec2 tiếng Việt, tokenizer vi6k) và bản có nhiễu **[ĐÃ KIỂM]**. Dataset card không ghi giấy phép; phần Common Voice vốn cấm đăng lại **[CHƯA KIỂM: điều khoản]**.
- **Đang làm:** một 3B "40k" mới có công tắc chiều, và model nhỏ cho điện thoại lượng tử 4-bit (QAT) **[ĐÃ KIỂM, kế hoạch trong repo]**.

## 10. Trả lời các câu hỏi

### 10.1 Hibiki-Zero có nói được tiếng Việt không? Cần gì?

- **Bản gốc: không.** Chỉ ra tiếng Anh **[ĐÃ KIỂM]**.
- **Sau khi train thêm: được, đã có người làm** (§9). Cần ba thứ:
  1. **Chữ:** tokenizer ra ≤ 12,5 token/s. Bản gốc ~15 token/s (không kịp); bản `vi6k` 4,7 token/s **[ĐÃ KIỂM, theo huybik]**.
  2. **Mã Mimi tiếng Việt:** **không cần đổi Mimi**; 16 codebook giữ được thanh điệu (§8) **[ĐÃ KIỂM, theo huybik]**.
  3. **Dữ liệu:** ~8.500 giờ cặp Anh → Việt (tiếng Việt do TTS đọc giọng người nói), cộng với model đã biết tiếng Việt từ chiều Việt → Anh **[ĐÃ KIỂM, theo huybik]**. Paper gốc thêm một ngôn ngữ **đầu vào** chỉ với 850 giờ; với ngôn ngữ **đầu ra** chưa có số nào nhỏ hơn 8.500 giờ **[ĐÃ KIỂM]**.

### 10.2 Hướng A: model nhỏ (60–300M) trên máy, train trên 2×T4 Kaggle

**Giữ:**
- Mimi đông lạnh, cache mã sẵn (không chạy Mimi trong vòng train) **[ĐÃ KIỂM: huybik làm vậy]**.
- Hai luồng + luồng chữ có PAD + acoustic delay 2 + EOS.
- Căn thô bằng chèn im lặng (δ = 0,5, μ = 2 s). Cache Anh → Việt của huybik đã làm việc này (trễ đích ~U[0; 0,5 × độ dài nguồn]) **[ĐÃ KIỂM]**.
- Giữ giọng bằng **dữ liệu nhái giọng** (không cần vector người nói) (§10.4).
- GRPO thưởng BLEU/chrF trên luồng chữ, cuối cùng.

**Bỏ hoặc thu nhỏ:**
- Bỏ text backbone 2B; bỏ tiền train audio lớn.
- **8 codebook** thay vì 16 (Hibiki-M làm vậy; đổi lại speaker sim giảm 0,07–0,09) **[ĐÃ KIỂM]**.
- Bộ từ vựng nhỏ: chỉ giữ các mã mà tiếng Việt (và token đặc biệt) dùng, qua một bảng ánh xạ id, để không phải căn lại thời gian. Đầu chữ 48.000 × 2.048 riêng nó đã 98M tham số **[ĐÃ KIỂM, theo huybik]**.
- Depformer dùng chung một bộ trọng số cho mọi codebook (như bước chưng cất của paper).

**Cỡ thử ~160M [TÍNH]** (một lớp gated FFN kiểu Moshi ≈ 12,25·d² tham số):

| Phần | Cấu hình | Tham số |
|---|---|---|
| Temporal | d = 768, 12 lớp | ~87M |
| Depformer | d = 512, 4 lớp, chung cho 8 codebook, + chiếu vào 8 × 768 × 512 | ~16M |
| Embedding audio vào (8 đích + 8 nguồn) | 16 × 2.049 × 768 | ~25M |
| Embedding + đầu ra depformer | 8 × 2.049 × 512 × 2 | ~17M |
| Chữ (8k mã) | embedding + đầu ra + embedding depformer | ~16M |
| **Tổng LM** | | **~160M** (+ Mimi 96M chạy trên máy) |

**Chạy trên S25+:** student 1,39B (w8) tốn 73 ms/khung trên 8 Gen 1; 160M đọc ít hơn ~7–9 lần trọng số mỗi khung → cỡ 10–20 ms trên 8 Gen 1, ít hơn trên 8 Elite **[TÍNH theo tỉ lệ, CHƯA KIỂM]**. Vừa cả máy tầm trung.

**Giờ train [TÍNH, dựa trên giả định hiệu suất T4 CHƯA KIỂM]:**
- FLOP train mỗi khung ≈ 6 × ~350M tham số "chạy mỗi khung" (temporal + depformer 16 bước cho 8 đích + 8 nguồn) ≈ 2,1 GFLOP.
- 2×T4 fp16, giả sử ~24 TFLOPS thực (≈ 18% đỉnh 2 × 65) → ~11.000 khung/s ≈ ~3.300 giờ audio mỗi giờ máy.
- Ngân sách 5–10 tỉ khung (≈ 110k–220k giờ audio đã đi qua, ≈ 2–4 lần số khung huybik dùng để **fine-tune** 3B hai chiều: 287.558 × 8.192 ≈ 2,4 tỉ) → **125–250 giờ máy ≈ 4–8 tuần Kaggle** (30 giờ/tuần).
- Dữ liệu: cache Anh → Việt ~8.500 giờ ≈ 382 triệu khung; giữ 17 hàng (chữ + 8 + 8), int16 → **~13 GB** (int32 đủ 33 hàng ~50 GB) **[TÍNH]**.
- fp16: không bf16 trên T4 → AMP + GradScaler; model nhỏ và bộ từ vựng nhỏ thì rủi ro tràn số thấp hơn **[CHƯA KIỂM]**.

**Bằng chứng model nhỏ không có text backbone chạy được: chưa có [CHƯA KIỂM: một lượt tìm web, không thấy].** Gần nhất:
- Hibiki-M 1,7B và student 1,39B đều **khởi đầu từ trọng số model lớn** và **chưng cất** **[ĐÃ KIỂM]**.
- Student 1,39B học SFT thường thì sau 100K bước vẫn kém ~14 chrF; chưng cất 300 bước được nhiều hơn 32.000 bước SFT cuối **[ĐÃ KIỂM, theo huybik]**.
- StreamSpeech (model nhỏ, không phải Mimi) gần như 0 ASR-BLEU (0,1) trên long-form của Hibiki **[ĐÃ KIỂM, bảng 2 Hibiki]**.
- ⇒ Model nhỏ tự học từ đầu là rủi ro chính. Có thầy (3B Anh → Việt có sẵn) thì giảm rủi ro: chưng cất theo câu (thầy sinh bản dịch trước, offline) hoặc KL từng token (thầy chạy cùng lúc, chậm hơn ~4 lần) **[TÍNH]**. Thầy 3B fp16 nặng 6,3 GB, vừa một T4 để suy luận; chưa biết chạy fp16 có ổn không **[CHƯA KIỂM]**.

### 10.3 Hướng B: fine-tune 3B trên GPU thuê

- **Không cần làm lại** để có Anh → Việt: `twoway_grpo1400` đã có (CC BY-NC-SA, nghiên cứu) **[ĐÃ KIỂM]**.
- Nếu vẫn tự làm (ví dụ chỉ Anh → Việt, hay dùng giọng Hải Đăng):
  - **GPU:** H100/H200 80 GB trở lên (đỉnh 74,9 GB); 2×T4 không đủ: full fine-tune 3B cần ~16 byte/tham số ≈ 50 GB, quá 32 GB, và không có bf16 **[TÍNH]**.
  - **LoRA:** không khuyên; LoRA r32 thất bại ngay cả khi chỉ thêm tiếng Việt ở đầu **vào** **[ĐÃ KIỂM, theo huybik]**. Đầu ra tiếng Việt còn cần train hàng chữ mới và đầu ra audio.
  - **Giờ:** SFT ~42 giờ + GRPO ~8 giờ + làm cache / đánh giá ~10–20 giờ ≈ **60–70 giờ H100** **[TÍNH, từ số của huybik]**.
  - **Giá:** H100 ~2 USD/giờ (Vast: 4,5 giờ ≈ 9 USD) tới ~6,6 USD/giờ (Modal: 230 USD ≈ 35 giờ H100); H200 trên HF Jobs 5 USD/giờ **[ĐÃ KIỂM, theo ghi chú huybik]** ⇒ **~120–460 USD** một lượt **[TÍNH]**. Thử lỗi thường làm tốn gấp 2–3 lần **[CHƯA KIỂM]**.
- **Có chạy thời gian thực trên S25+ (Snapdragon 8 Elite, NPU Hexagon) không?**
  - 3B w8 qua QNN: đã có file biên dịch cho 8 Elite; đo 48,9–91,7 ms/khung trên ba chip flagship, ngân sách 80 ms → **có thể kịp, chưa chắc** **[CHƯA KIỂM]**.
  - Bộ nhớ: ~3,1 GB trọng số w8 + ~0,6 GB embedding fp16 ở CPU ≈ 3,8 GB **[TÍNH]**; S25+ có 12 GB RAM **[CHƯA KIỂM]**.
  - Student 1,39B: chắc chắn kịp trên 8 Elite nếu đã kịp trên 8 Gen 1 (73 ms) **[TÍNH]**; nhưng file QNN hiện chỉ có cho 8-gen1, phải biên dịch lại cho SM8750 (Qualcomm AI Hub) **[ĐÃ KIỂM: chỉ có thư mục `8-gen1`]**.
  - Máy **tầm trung** (mục tiêu thật của dự án) thì 3B không vừa; student 1,39B có lẽ cũng sát nút **[CHƯA KIỂM]**.

### 10.4 Giữ giọng người nói

- **Hibiki-Zero:** không có vector người nói, không có CFG. Giọng được giữ vì **mọi câu đích trong dữ liệu train đều do TTS đọc bằng giọng người nói nguồn (mẫu 10 s)**; model nghe mã Mimi của nguồn (codebook acoustic mang âm sắc) và học chép lại **[ĐÃ KIỂM]**. Speaker sim 49,5–57 (short), 61–66 (long) **[ĐÃ KIỂM]**. Hạn chế: không chỉnh được giọng lơ lớ của ngôn ngữ nguồn **[ĐÃ KIỂM, §4.8]**.
- **Model nhỏ cần:**
  1. **Dữ liệu nhái giọng:** `vi_audio` của en-vi-speech-20k đã do VieNeu-TTS nhái giọng người nói Anh; cache Anh → Việt của huybik dùng đúng nguồn đó **[ĐÃ KIỂM]**.
  2. **Đủ codebook:** 8 codebook làm giảm giống giọng (Hibiki-M 0,39 so với 0,48; huybik −0,06 tới −0,07) **[ĐÃ KIỂM]**.
  3. **Đủ sức chứa ở depformer:** student "heads" (đầu tuyến tính song song) mất giọng (sim 0,16); student "depformer 3 lớp" giữ giọng tốt nhất trong ba student (0,285) **[ĐÃ KIỂM, theo huybik]**.
  4. Nếu chọn **một giọng Hải Đăng** (`s2st-p1-mel`) thì không cần giữ giọng: bài toán nhỏ hơn, hợp model nhỏ hơn **[TÍNH]**. Câu hỏi "giọng đích" trong P1_TRAIN_PLAN §0 vẫn chưa chốt.

## 11. Khuyến nghị: chọn A, nhưng "A có thầy"

**Vì sao:** B đã có người làm xong (3B Anh → Việt, có file cho 8 Elite), làm lại chỉ tốn tiền. Còn mục tiêu của dự án là **máy tầm trung**, S25+ chỉ là máy thử; 3B không vừa máy tầm trung. Phần chưa ai làm, và đúng việc của ta, là **model nhỏ (~160M)**. Rủi ro lớn nhất là model nhỏ không có text backbone; giảm rủi ro bằng cách **học theo thầy 3B có sẵn** và dùng **cache Anh → Việt có sẵn**. Lưu ý: học từ model CC BY-NC-SA thì model của ta coi như cũng chỉ dùng cho nghiên cứu, phi thương mại; dữ liệu en-vi-speech-20k vốn cũng vậy **[TÍNH]**.

**3 bước đầu:**

1. **Đo mốc trên S25+ (không train).** Lấy `anquachdev/connect-hibiki-zero-vi` `snapdragon/8-elite` + `host/` (3B w8), đo ms/khung kéo dài 10 phút và nghe thử; biên dịch lại `student_grpo2000_qnn_w8` cho SM8750 rồi đo như vậy. Mã app gốc đang đóng (404), nên có thể phải đo bằng profile job của Qualcomm AI Hub hoặc xin APK **[CHƯA KIỂM]**. Kết quả: mốc tốc độ và chất lượng mà model nhỏ phải so.
2. **Một phiên Kaggle kiểm tra thầy.** Chạy `release/twoway_grpo1400` (PyTorch) Anh → Việt ở **fp16 trên T4** trên FLEURS-en (lọc trùng holdout của ta) và `en_speech` validation: có NaN không, bao nhiêu khung/s, chrF/BLEU, WER tiếng nói. Từ đó chọn chưng cất theo câu (offline) hay KL từng token.
3. **Cổng cho model nhỏ.** Tải `en-vi/en-vi-grounded-v2/validation` + vài shard train từ dataset công khai của huybik; đếm mã chữ thật sự dùng để làm bảng id nhỏ; dựng model ~160M bằng thư viện `moshi` (8 codebook); **overfit 1 shard** (giống cổng S0c), rồi một phiên SFT để có đường chrF đầu tiên so với thầy. Chỉ sau cổng này mới viết lại P1_TRAIN_PLAN.

---

## Nguồn đã dùng

- Paper Hibiki-Zero: [arXiv 2602.11072](https://arxiv.org/abs/2602.11072) (HTML [v1](https://arxiv.org/html/2602.11072v1); bản markdown qua `hf://papers/2602.11072/paper.md`).
- Paper Hibiki: [arXiv 2502.03382](https://arxiv.org/abs/2502.03382) (HTML [v2](https://arxiv.org/html/2502.03382v2)).
- Code: [kyutai-labs/hibiki-zero](https://github.com/kyutai-labs/hibiki-zero).
- Trọng số: [kyutai/hibiki-zero-3b-pytorch-bf16](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16) (README, [config.json](https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16/blob/main/config.json)); các bản Hibiki 1B/2B trên [huggingface.co/kyutai](https://huggingface.co/kyutai); [kyutai/mimi](https://huggingface.co/kyutai/mimi); [kyutai/helium-1-2b](https://huggingface.co/kyutai/helium-1-2b) (chỉ qua model card Hibiki-Zero, chưa mở).
- Repo tiếng Việt: [huybik/hibiki-zero-mlx](https://github.com/huybik/hibiki-zero-mlx): [README](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/README.md), [docs/technical/report.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/technical/report.md), [vi-tokenizer.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/vi-tokenizer.md), [two-way.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/two-way.md), [grpo.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/grpo.md), [phone-student.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/phone-student.md), [teacher-next.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/teacher-next.md), [android-app.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/android-app.md), [cloud-sft.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/agent-memory/cloud-sft.md), [04_phone_student.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/upstream_3b_plan/04_phone_student.md), [05_3b_on_phone.md](https://github.com/huybik/hibiki-zero-mlx/blob/HEAD/docs/upstream_3b_plan/05_3b_on_phone.md).
- Trọng số / dữ liệu tiếng Việt: [huybik/hibiki-zero-vi-full-sft (model)](https://huggingface.co/huybik/hibiki-zero-vi-full-sft), [huybik/hibiki-zero-vi-full-sft (dataset)](https://huggingface.co/datasets/huybik/hibiki-zero-vi-full-sft), [anquachdev/connect-hibiki-zero-vi](https://huggingface.co/anquachdev/connect-hibiki-zero-vi), [anquachdev/en-vi-speech-20k](https://huggingface.co/datasets/anquachdev/en-vi-speech-20k), [anquachdev/mimi-en-vi-speech-20k](https://huggingface.co/datasets/anquachdev/mimi-en-vi-speech-20k) (chỉ đọc card; chưa được duyệt quyền).
- Không mở được: [anthoai97/onevoice-ai-challenge](https://github.com/anthoai97/onevoice-ai-challenge) (404, nơi có số đo Snapdragon gốc).
