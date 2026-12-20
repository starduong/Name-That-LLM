# Name That LLM — Báo cáo tổng kết

*Sinh tự động lúc 2026-12-20 21:38 bởi `python -m src.cli report` từ `artifacts/` và `reports/eval/`.*

*Mô hình T4–T6 (embedding, DeBERTa, LoRA) và đánh giá cuối được chạy trên Kaggle 2× Tesla T4 bằng `notebooks/kaggle_name_that_llm.ipynb`; nhật ký chạy ở `reports/logs_kaggle/`.*

> **Quan trọng — dữ liệu đánh giá là `official_proxy`.** Môi trường xây dựng không có token Kaggle nên không tải được `train.csv` của cuộc thi. "Official" trong báo cáo này là 150 nhóm prompt × 18 mô hình lấy từ Open Pool (cùng cấu trúc với dữ liệu thật), được loại hoàn toàn khỏi pool train. Con số tuyệt đối **không so sánh trực tiếp** được với bảng xếp hạng cuộc thi; xu hướng và so sánh tương đối giữa các phương pháp vẫn có giá trị. Đặt `train.csv` vào `data/raw/official/` và chạy lại pipeline để có số thật.

## 1. Bài toán và dữ liệu

Cho một đoạn văn 40–250 từ do AI viết, xác định mô hình nào trong 18 LLM (6 hãng) đã viết ra nó. Metric chính: **balanced accuracy (BA)**, mốc ngẫu nhiên = 1/18 ≈ 0,056.

Nguồn: Open Pool (`crtproduction`), Response Corpus (`olegzholobov`), In-style pool (`prvsiyan`) + tập official. Pipeline (chi tiết trong `reports/data_card.md`): chuẩn hoá nhãn → giữ nguyên văn bản (chỉ `strip()`) → lọc 40–250 từ → bỏ nhãn proxy yếu → khử trùng lặp 3 tầng (chính xác / chuẩn hoá / MinHash LSH Jaccard ≥ 0,8) → gán `prompt_id` (hash prompt hoặc gom cụm nội dung) → lọc rò rỉ (cosine ≥ 0,85) → cân bằng theo prompt.

- Official: 2,700 đoạn / 150 prompt → Test-Official khoá kín 30 prompt (`data/splits/test_prompts.txt`), phần còn lại chia 5 fold StratifiedGroupKFold theo `prompt_id` (`data/splits/folds.csv`).
- Test-OOD: 5,400 đoạn từ các cụm chủ đề pool được giữ lại hoàn toàn (tối đa 300/mô hình); 24,897 đoạn khác cùng cụm bị bỏ khỏi train.
- Pool train: 440,140 đoạn; cân bằng bằng `pool_rank` (round-robin theo prompt trong mỗi mô hình), mặc định N_MAX = 5,000/mô hình.

## 2. Các phát hiện EDA quan trọng nhất

| Phát hiện | Hệ quả |
|---|---|
| Pool thiếu nhất ở qwen3.8-max | Cân bằng lớp, N_MAX mỗi lớp, class_weight |
| Pool lệch so với official (AUC = 0.93) | sample_weight official=3, pool=1; so sánh pool lọc/không lọc (E4) |
| Em-dash và nháy cong tách rõ các hãng (curly_apos_share, straight_single, has_curly) | Không chuẩn hoá Unicode; giữ dấu câu; đặc trưng đếm dấu câu |
| Hư từ tách mô hình cùng hãng (split-half ρ=0.56) | Giữ stop word; mô hình 2 tầng với đặc trưng hư từ (T7) |
| Câu đầu/cuối riêng lẻ đạt 0.13/0.12 BA | Đặc trưng mở/kết trong T1; dùng toàn đoạn cho mô hình chính |
| Cặp gần nhất: gemini-3.7-flash–gemini-3.8-flash | Mô hình 2 tầng (T7) + đặc trưng hư từ cho các cụm anh em |
| Đường cong học còn dốc (+0.08 BA từ 20→100 đoạn/lớp) | Thêm pool (T3), đo đường cong E3 |

Hình: `figures/eda_C_style_heatmap.png`, `figures/eda_C_dash_quotes.png`, `figures/eda_D_function_words.png`, `figures/eda_F_model_map.png`, `figures/eda_G_learning_curve.png`.

![Heatmap văn phong](figures/eda_C_style_heatmap.png)

![Em-dash và nháy cong](figures/eda_C_dash_quotes.png)

![Bản đồ mô hình](figures/eda_F_model_map.png)

## 3. Bảng kết quả và Pareto

CV = 5 fold StratifiedGroupKFold theo prompt trên phần dev (120 prompt). OOF BA kèm 95% CI bootstrap theo prompt (1.000 lần). Test-OOD = các cụm chủ đề pool giữ lại hoàn toàn. Test-Official (30 prompt khoá kín) được mở **một lần** lúc 2026-12-20 11:21:06.

| Mô hình | CV BA (± sd) | OOF BA [95% CI] | Test-Official BA [95% CI] | Test-OOD BA | Family acc | Within-family acc | Log loss | Train (s) | Infer/1k (s) | RAM đỉnh (GB) | Tham số |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0 random | 0.056 ± 0.000 | 0.056 [0.056, 0.056] | 0.056 [0.056, 0.056] | 0.056 | 0.167 | 0.200 | 2.890 | 0 | 0.00 | 4.6 | 0 |
| T0 majority | 0.056 ± 0.000 | 0.056 [0.056, 0.056] | 0.056 [0.056, 0.056] | 0.056 | 0.167 | 0.200 | 2.890 | 0 | 0.00 | 4.6 | 0 |
| T1 style_lgbm | 0.202 ± 0.020 | 0.202 [0.185, 0.220] | 0.200 [0.167, 0.231] | 0.195 | 0.410 | 0.372 | 3.575 | 155 | 1.21 | 4.6 | 328,890 |
| T1 style_lr | 0.222 ± 0.014 | 0.222 [0.205, 0.237] | 0.246 [0.202, 0.291] | 0.214 | 0.427 | 0.394 | 2.440 | 2 | 0.97 | 4.6 | 882 |
| T2a char_lr | 0.233 ± 0.021 | 0.233 [0.218, 0.250] | 0.244 [0.209, 0.283] | 0.258 | 0.460 | 0.385 | 2.374 | 50 | 4.09 | 5.2 | 2,193,048 |
| T2b word_svc | 0.247 ± 0.020 | 0.247 [0.228, 0.265] | 0.291 [0.252, 0.330] | 0.262 | 0.482 | 0.389 | 2.259 | 6 | 0.63 | 5.2 | 1,375,524 |
| T2c nbsvm | 0.226 ± 0.014 | 0.226 [0.209, 0.243] | 0.233 [0.202, 0.269] | 0.225 | 0.455 | 0.391 | 2.636 | 11 | 0.67 | 5.2 | 1,375,524 |
| T3 nbsvm_pool | 0.360 ± 0.027 | 0.360 [0.338, 0.382] | 0.389 [0.356, 0.420] | 0.416 | 0.564 | 0.521 | 2.747 | 902 | 0.83 | 5.6 | 5,400,000 |
| T3 char_lr_pool | 0.408 ± 0.019 | 0.408 [0.389, 0.428] | 0.404 [0.365, 0.443] | 0.445 | 0.575 | 0.570 | 1.715 | 1,354 | 3.26 | 9.8 | 5,400,018 |
| T3 word_svc_pool | 0.419 ± 0.015 | 0.419 [0.398, 0.438] | 0.430 [0.400, 0.461] | 0.461 | 0.594 | 0.575 | 1.743 | 395 | 0.75 | 5.3 | 9,000,000 |
| T4 embed_mpnet | 0.158 ± 0.014 | 0.158 [0.144, 0.172] | 0.150 [0.122, 0.176] | 0.179 | 0.327 | 0.361 | 2.736 | 3 | 3.90 | 4.6 | 13,824 |
| T4 embed_qwen3 | 0.210 ± 0.016 | 0.210 [0.194, 0.226] | 0.256 [0.230, 0.285] | 0.251 | 0.389 | 0.407 | 2.400 | 6 | 18.69 | 7.5 | 18,432 |
| T4 embed_e5 | 0.271 ± 0.014 | 0.271 [0.255, 0.287] | 0.272 [0.228, 0.324] | 0.308 | 0.467 | 0.454 | 2.149 | 6 | 9.67 | 6.7 | 18,432 |
| T5 deberta_large | 0.371 ± 0.028 | 0.371 [0.354, 0.388] | 0.398 [0.368, 0.428] | 0.397 | 0.608 | 0.487 | 1.646 | 2,865 | 21.71 | 13.7 | 435,080,210 |
| T5 deberta_base | 0.375 ± 0.030 | 0.375 [0.358, 0.391] | 0.376 [0.339, 0.411] | 0.386 | 0.595 | 0.492 | 1.634 | 1,994 | 10.02 | 6.9 | 184,435,986 |
| T6 lora_qwen_kaggle | 0.397 ± 0.019 | 0.397 [0.381, 0.416] | 0.439 [0.394, 0.485] | 0.386 | 0.633 | 0.523 | 1.628 | 4,453 | 58.38 | 11.9 | 1,738,081,280 |
| T7 hierarchical | 0.394 ± 0.007 | 0.394 [0.375, 0.414] | 0.394 [0.359, 0.428] | 0.436 | 0.608 | 0.567 | 1.695 | 844 | 15.67 | 8.5 | 7,461,561 |
| T8 ensemble | 0.501 ± 0.009 | 0.501 [0.482, 0.519] | 0.489 [0.459, 0.519] | 0.519 | 0.689 | 0.627 | 1.348 | 13,047 | 150.43 | 13.7 | 2,390,183,611 |

![Pareto](figures/eval_pareto.png)

**Ensemble (T8):** trọng số lora_qwen_kaggle = 0.22, hierarchical = 0.20, word_svc_pool = 0.18, deberta_base = 0.14, deberta_large = 0.12, char_lr_pool = 0.04, nbsvm_pool = 0.04, embed_e5 = 0.03, style_lr = 0.02, style_lgbm = 0.01, embed_qwen3 = 0.00, nbsvm = 0.00, char_lr = 0.00, word_svc = 0.00, embed_mpnet = 0.00; nhiệt độ T = 0.68.

**Chế độ nhóm (E9, Hungarian):** khi biết mỗi prompt của Test-Official có đúng 1 đoạn/mô hình, gán 18 đoạn ↔ 18 nhãn bằng thuật toán Hungarian trên log-xác suất của ensemble nâng BA từ 0.489 lên 0.667. Đây là cận trên khi có thông tin cấu trúc nhóm, không phải kịch bản suy luận đơn lẻ.

Ablation ensemble (bỏ từng thành phần, BA OOF nested):

| removed | oof_ba | delta_vs_full |
|---|---|---|
| style_lr | 0.4986 | -0.0028 |
| embed_mpnet | 0.5005 | -0.0009 |
| style_lgbm | 0.4986 | -0.0028 |
| char_lr | 0.5014 | -0.0 |
| embed_e5 | 0.4968 | -0.0046 |
| word_svc | 0.5014 | -0.0 |
| nbsvm | 0.5019 | 0.0005 |
| word_svc_pool | 0.5009 | -0.0005 |
| embed_qwen3 | 0.5023 | 0.0009 |
| hierarchical | 0.4917 | -0.0097 |
| nbsvm_pool | 0.4995 | -0.0019 |
| deberta_base | 0.4926 | -0.0088 |
| char_lr_pool | 0.5005 | -0.0009 |
| deberta_large | 0.4995 | -0.0019 |
| lora_qwen_kaggle | 0.4875 | -0.0139 |

Kiểm định bootstrap ghép cặp (Test-Official) giữa mô hình tốt nhất và các mô hình khác (p một phía, H0: không tốt hơn):

| best | other | diff | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| ensemble | lora_qwen_kaggle | 0.05 | 0.0074 | 0.0926 | 0.012 |
| ensemble | word_svc_pool | 0.0593 | 0.0315 | 0.0889 | 0.0 |
| ensemble | char_lr_pool | 0.0852 | 0.05 | 0.1185 | 0.0 |
| ensemble | deberta_large | 0.0907 | 0.0556 | 0.1278 | 0.0 |
| ensemble | hierarchical | 0.0944 | 0.0556 | 0.1315 | 0.0 |
| ensemble | nbsvm_pool | 0.1 | 0.063 | 0.1352 | 0.0 |
| ensemble | deberta_base | 0.113 | 0.0685 | 0.1556 | 0.0 |
| ensemble | word_svc | 0.1981 | 0.1648 | 0.2296 | 0.0 |
| ensemble | embed_e5 | 0.2167 | 0.1759 | 0.2537 | 0.0 |
| ensemble | embed_qwen3 | 0.2333 | 0.1944 | 0.2704 | 0.0 |
| ensemble | style_lr | 0.2426 | 0.2019 | 0.287 | 0.0 |
| ensemble | char_lr | 0.2444 | 0.2037 | 0.2852 | 0.0 |
| ensemble | nbsvm | 0.2556 | 0.2185 | 0.2963 | 0.0 |
| ensemble | style_lgbm | 0.2889 | 0.2463 | 0.3333 | 0.0 |
| ensemble | embed_mpnet | 0.3389 | 0.3019 | 0.3759 | 0.0 |
| ensemble | majority | 0.4333 | 0.4037 | 0.463 | 0.0 |
| ensemble | random | 0.4333 | 0.4037 | 0.463 | 0.0 |

## 4. Trả lời các câu hỏi nghiên cứu

### Q1. Mỗi mô hình và mỗi hãng có “dấu vân tay” văn phong đo được không?

Có. Chỉ với ~55 đặc trưng văn phong (không có từ vựng), T1 đạt BA 0.222 — gấp 4.0 lần mốc ngẫu nhiên, family acc 0.427. Các dấu hiệu mạnh nhất là dấu câu kiểu chữ (em-dash, nháy cong, en-dash), độ dài câu và cách mở/kết đoạn (xem heatmap và bảng mutual information ở notebook 02, SHAP ở notebook 04).

### Q2. Tín hiệu nằm ở đâu: dấu câu, từ vựng, cấu trúc câu hay ngữ nghĩa?

| Thí nghiệm | Biến thể | OOF BA |
|---|---|---|
| E1 | raw | 0.233 [0.218, 0.250] |
| E1 | lowercase | 0.237 [0.220, 0.254] |
| E1 | nfkc_fold | 0.221 [0.206, 0.238] |
| E1 | nfkc_fold_lower | 0.223 [0.206, 0.239] |
| E2 | keep_stopwords | 0.247 [0.228, 0.265] |
| E2 | remove_stopwords | 0.209 [0.192, 0.225] |
| E5 | original | 0.233 [0.218, 0.250] |
| E5 | shuffled | 0.230 [0.213, 0.247] |
| E6 | original | 0.233 [0.218, 0.250] |
| E6 | no_punct | 0.201 [0.186, 0.218] |

- Xoá dấu câu (E6): BA 0.233 → 0.201; ASCII-hoá dấu câu + NFKC (E1): 0.233 → 0.221; lowercase: 0.237.
- Xáo trộn thứ tự từ (E5): 0.233 → 0.230 — phần lớn tín hiệu nằm ở **từ và n-gram ký tự cục bộ**, không phải cấu trúc câu dài.
- Bỏ stop word (E2): 0.247 → 0.209.
- Ngữ nghĩa thuần (embedding câu đóng băng + LR, T4): tốt nhất embed_e5 BA 0.271, mpnet chỉ 0.158 — thấp hơn n-gram ký tự có pool (0.408), vì embedding được huấn luyện để *bỏ qua* văn phong.

### Q3. Phân biệt hãng dễ hơn phân biệt mô hình cùng hãng đến mức nào?

Với mô hình tốt nhất (ensemble): family acc 0.689 so với within-family acc 0.627 (accuracy khi đã đoán đúng hãng). 80% trong 15 cặp nhầm lẫn lớn nhất là **cùng hãng**: gemini-3.8-flash→gemini-3.7-flash (30%); gemini-3.7-flash→gemini-3.8-flash (28%); gemini-3.7-flash→gemini-3.6-flash (24%); gemini-3.6-flash→gemini-3.1-pro-preview (23%); glm-5.3→glm-5.3-flash (22%); gpt-5.6-terra→gpt-5.6-luna (22%).

Phẳng vs 2 tầng (E8): flat:char_lr_pool: BA 0.408, within-family 0.570; hierarchical:hierarchical: BA 0.394, within-family 0.567.

![Ma trận nhầm lẫn](figures/eval_confusion_oof.png)

### Q4. TF-IDF đi xa được đến đâu so với transformer và LLM fine-tune?

- T2 (chỉ official): char-LR 0.233, word-SVC 0.247, NB-SVM 0.226.
- T3 (+ pool 5k/lớp): char-LR 0.408, word-SVC 0.419, NB-SVM 0.360.
- T4 embedding đóng băng: embed_mpnet 0.158, embed_e5 0.271, embed_qwen3 0.210.
- T7 2 tầng: 0.394; T8 ensemble: 0.501.
- T5/T6 fine-tune (OOF / Test-Official / Test-OOD): deberta_base 0.375 / 0.376 / 0.386; deberta_large 0.371 / 0.398 / 0.397; lora_qwen_kaggle 0.397 / 0.439 / 0.386.
- Kết luận: TF-IDF tốt nhất (word_svc_pool, OOF 0.419) cao hơn transformer tốt nhất (lora_qwen_kaggle, 0.397); train 395 s (CPU) so với 4,453 s (GPU), suy luận 78× nhanh hơn. Trên Test-OOD: word_svc_pool 0.461 vs lora_qwen_kaggle 0.386. Ensemble trộn hai họ mô hình tăng +0.083 BA OOF so với mô hình đơn tốt nhất (word_svc_pool) — giá trị chính của transformer ở đây là **lỗi khác kiểu** với TF-IDF.

### Q5. Thêm dữ liệu ngoài giúp bao nhiêu, và khi nào thì gây hại?

E3 — BA theo lượng pool mỗi lớp: 0: 0.205, 1000: 0.335, 2000: 0.371, 5000: 0.409, 10000: 0.446, all: 0.475.

E4 — pool qua pipeline lọc đầy đủ vs không lọc chất lượng: filtered_pipeline: 0.409 [0.389, 0.429], unfiltered: 0.419 [0.398, 0.440].

![Đường cong](figures/ablation_curves.png)

### Q6. Mô hình có bền khi đoạn ngắn hơn, bị cắt, hoặc bị diễn đạt lại không?

BA trên Test-Official sau biến đổi:

| model | original | first_128_words | first_64_words | first_32_words | ascii_punct |
|---|---|---|---|---|---|
| char_lr | 0.244 | 0.246 | 0.198 | 0.181 | 0.219 |
| char_lr_pool | 0.404 | 0.411 | 0.33 | 0.252 | 0.352 |
| deberta_base | 0.376 | 0.335 | 0.281 | 0.222 | 0.331 |
| deberta_large | 0.398 | 0.369 | 0.315 | 0.244 | 0.343 |
| embed_e5 | 0.272 | 0.256 | 0.233 | 0.18 | 0.224 |
| embed_mpnet | 0.15 | 0.146 | 0.133 | 0.128 | 0.154 |
| embed_qwen3 | 0.256 | 0.23 | 0.198 | 0.143 | 0.256 |
| ensemble | 0.489 | 0.465 | 0.4 | 0.296 | 0.443 |
| hierarchical | 0.394 | 0.383 | 0.335 | 0.243 | 0.333 |
| lora_qwen_kaggle | 0.439 | 0.407 | 0.298 | 0.18 | 0.389 |
| nbsvm_pool | 0.389 | 0.357 | 0.294 | 0.237 | 0.326 |
| style_lgbm | 0.2 | 0.2 | 0.159 | 0.106 | 0.154 |
| word_svc_pool | 0.43 | 0.387 | 0.333 | 0.257 | 0.378 |

Diễn đạt lại bằng LLM ngoài 18 lớp (microsoft/Phi-3.5-mini-instruct, test, n=72):

| set | model | n | ba_original | ba_paraphrased | family_acc_original | family_acc_paraphrased | delta |
|---|---|---|---|---|---|---|---|
| test | style_lgbm | 72 | 0.264 | 0.056 | 0.485 | 0.24 | -0.208 |
| test | char_lr | 72 | 0.236 | 0.069 | 0.471 | 0.246 | -0.167 |
| test | char_lr_pool | 72 | 0.361 | 0.083 | 0.554 | 0.233 | -0.278 |
| test | word_svc_pool | 72 | 0.417 | 0.097 | 0.583 | 0.265 | -0.319 |
| test | nbsvm_pool | 72 | 0.375 | 0.125 | 0.546 | 0.254 | -0.25 |
| test | hierarchical | 72 | 0.361 | 0.083 | 0.585 | 0.229 | -0.278 |
| test | embed_mpnet | 72 | 0.153 | 0.069 | 0.3 | 0.225 | -0.083 |
| test | embed_e5 | 72 | 0.361 | 0.042 | 0.527 | 0.215 | -0.319 |
| test | embed_qwen3 | 72 | 0.25 | 0.056 | 0.452 | 0.202 | -0.194 |
| test | deberta_base | 72 | 0.417 | 0.097 | 0.523 | 0.248 | -0.319 |
| test | deberta_large | 72 | 0.389 | 0.069 | 0.552 | 0.248 | -0.319 |
| test | lora_qwen_kaggle | 72 | 0.417 | 0.083 | 0.602 | 0.275 | -0.333 |
| test | ensemble | 72 | 0.486 | 0.069 | 0.594 | 0.258 | -0.417 |

Diễn đạt lại bằng LLM ngoài 18 lớp (microsoft/Phi-3.5-mini-instruct, ood, n=72):

| set | model | n | ba_original | ba_paraphrased | family_acc_original | family_acc_paraphrased | delta |
|---|---|---|---|---|---|---|---|
| ood | style_lgbm | 72 | 0.125 | 0.097 | 0.288 | 0.267 | -0.028 |
| ood | char_lr | 72 | 0.236 | 0.056 | 0.465 | 0.202 | -0.181 |
| ood | char_lr_pool | 72 | 0.472 | 0.111 | 0.635 | 0.294 | -0.361 |
| ood | word_svc_pool | 72 | 0.375 | 0.139 | 0.544 | 0.267 | -0.236 |
| ood | nbsvm_pool | 72 | 0.375 | 0.111 | 0.588 | 0.31 | -0.264 |
| ood | hierarchical | 72 | 0.444 | 0.111 | 0.635 | 0.285 | -0.333 |
| ood | embed_mpnet | 72 | 0.194 | 0.125 | 0.388 | 0.277 | -0.069 |
| ood | embed_e5 | 72 | 0.278 | 0.083 | 0.571 | 0.244 | -0.194 |
| ood | embed_qwen3 | 72 | 0.236 | 0.111 | 0.423 | 0.242 | -0.125 |
| ood | deberta_base | 72 | 0.361 | 0.083 | 0.579 | 0.254 | -0.278 |
| ood | deberta_large | 72 | 0.306 | 0.056 | 0.562 | 0.24 | -0.25 |
| ood | lora_qwen_kaggle | 72 | 0.389 | 0.069 | 0.612 | 0.19 | -0.319 |
| ood | ensemble | 72 | 0.514 | 0.111 | 0.642 | 0.323 | -0.403 |

Hiệu chỉnh (temperature scaling, T cross-fit theo fold):

| model | T | ece_oof_before | ece_oof_after | logloss_oof_before | logloss_oof_after | ece_test_before | ece_test_after |
|---|---|---|---|---|---|---|---|
| word_svc_pool | 0.7964 | 0.065 | 0.0329 | 1.7432 | 1.715 | 0.0787 | 0.0428 |
| ensemble | 1.0114 | 0.0213 | 0.0205 | 1.3484 | 1.3487 | 0.0582 | 0.0598 |

![Reliability eval_reliability_ensemble](figures/eval_reliability_ensemble.png)
![Reliability eval_reliability_word_svc_pool](figures/eval_reliability_word_svc_pool.png)

![Độ bền](figures/eval_robustness.png)

## 5. Hạn chế

- **Tập đánh giá là proxy** (xem lưu ý đầu báo cáo); phân phối có thể gần pool hơn dữ liệu thật của cuộc thi.
- Nhãn của dữ liệu cộng đồng do tác giả công bố, không xác thực độc lập; một phần có thể sinh qua proxy.
- Pool lệch so với official (adversarial AUC ở notebook 02); trọng số 3:1 được chọn theo kinh nghiệm.
- Các mô hình nguồn có thể đã đổi phiên bản theo thời gian (cùng tên, khác hành vi).
- T6 trên Kaggle dùng Qwen3-1.7B (fp16, LoRA r=16, 1.000 đoạn pool/lớp) thay cho Qwen3-8B 4-bit (`lora_qwen.yaml`) để vừa ngân sách 2× T4 / 9 giờ; mô hình lớn hơn có thể tốt hơn.
- Diễn đạt lại bằng một LLM ngoài 18 lớp đưa mọi mô hình về gần mốc ngẫu nhiên: bộ phân loại học *bề mặt văn bản*, không phải "ý định" của mô hình nguồn; n=72 nên khoảng tin cậy rộng.
- Gom cụm chủ đề cho nguồn không có prompt là xấp xỉ (ARI ~0,9 trên nguồn có prompt thật).

## 6. Hướng phát triển

- T6 với Qwen3-8B 4-bit (`configs/models/lora_qwen.yaml`) và nhiều pool hơn trên GPU ≥ 24 GB; pool đầy đủ cho DeBERTa (E3 cho thấy đường cong học chưa bão hoà).
- Khi có `train.csv` thật: chạy lại toàn bộ (`make all`) — mọi bảng/hình được tái tạo.
- Lọc pool theo độ giống văn phong official (dùng điểm adversarial validation làm trọng số mẫu).
- Mở rộng kiểm tra paraphrase với nhiều LLM hơn và mẫu lớn hơn.
