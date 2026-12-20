# Data card — Name That LLM

Tạo lúc: 2026-12-20 00:08. Seed = 42.

> **Lưu ý: đang dùng `official_proxy`.** Chưa có `train.csv` của cuộc thi (cần token Kaggle và chấp nhận rules). Pipeline chọn ngẫu nhiên 150 nhóm prompt có đủ 18 mô hình từ Open Pool, mỗi (prompt, mô hình) lấy 1 đoạn, làm tập thay thế cùng cấu trúc. Toàn bộ nhóm prompt đó (và mọi đoạn ngoài có cùng nội dung prompt) đã bị loại khỏi pool. Khi có `train.csv`, đặt vào `data/raw/official/` và chạy lại `python -m src.cli data` — mọi con số sẽ được tính lại.

## 1. Số dòng trước và sau mỗi bước lọc (theo nguồn)

| step | corpus | instyle | official | open_pool | total |
|---|---|---|---|---|---|
| 1_loaded | 24,025 | 38,642 | 2,700 | 482,593 | 547,960 |
| 1b_remove_proxy_prompts | 24,025 | 38,642 | 2,700 | 475,918 | 541,285 |
| 2_label_normalized | 24,025 | 38,642 | 2,700 | 475,918 | 541,285 |
| 3_text_strip | 24,025 | 38,642 | 2,700 | 475,918 | 541,285 |
| 4_length_40_250 | 24,025 | 38,067 | 2,700 | 468,214 | 533,006 |
| 4b_drop_weak_proxy_labels | 24,025 | 38,067 | 2,700 | 445,813 | 510,605 |
| 5_dedup | 24,005 | 3,233 | 2,700 | 445,810 | 475,748 |
| 7_leakage_filter | 24,005 | 3,233 | 2,700 | 445,810 | 475,748 |

## 2. Lý do bị loại theo nguồn

| source | duplicate | label_conflict | length | proxy_prompt | weak_label_proxy |
|---|---|---|---|---|---|
| corpus | 18 | 2 | 0 | 0 | 0 |
| instyle | 34,834 | 0 | 575 | 0 | 0 |
| open_pool | 3 | 0 | 7,704 | 6,675 | 22,401 |

## 3. Số dòng theo mô hình × nguồn (sau lọc)

| model | corpus | instyle | official | open_pool | pool_train | pool_train@5000 | test_ood |
|---|---|---|---|---|---|---|---|
| claude-fable-5 | 1,148 | 68 | 150 | 30,465 | 29,444 | 5,000 | 300 |
| claude-opus-4-6 | 4,911 | 26 | 150 | 28,445 | 31,231 | 5,000 | 300 |
| claude-opus-4-8 | 1,428 | 30 | 150 | 30,569 | 29,775 | 5,000 | 300 |
| claude-opus-5 | 818 | 21 | 150 | 25,288 | 24,376 | 5,000 | 300 |
| claude-sonnet-5 | 1,133 | 42 | 150 | 31,495 | 30,382 | 5,000 | 300 |
| gemini-3.1-pro-preview | 1,141 | 79 | 150 | 17,831 | 17,742 | 5,000 | 300 |
| gemini-3.6-flash | 83 | 192 | 150 | 23,566 | 22,039 | 5,000 | 300 |
| gemini-3.7-flash | 77 | 1,231 | 150 | 11,330 | 11,744 | 5,000 | 300 |
| gemini-3.8-flash | 71 | 253 | 150 | 28,582 | 26,786 | 5,000 | 300 |
| glm-5.3 | 603 | 127 | 150 | 17,802 | 17,196 | 5,000 | 300 |
| glm-5.3-flash | 1,055 | 134 | 150 | 26,726 | 26,027 | 5,000 | 300 |
| gpt-5.5 | 1,111 | 172 | 150 | 20,908 | 20,628 | 5,000 | 300 |
| gpt-5.6-luna | 2,285 | 202 | 150 | 35,289 | 35,223 | 5,000 | 300 |
| gpt-5.6-sol | 3,395 | 174 | 150 | 29,958 | 31,232 | 5,000 | 300 |
| gpt-5.6-terra | 1,544 | 190 | 150 | 32,885 | 32,184 | 5,000 | 300 |
| gpt-6-astra | 723 | 136 | 150 | 28,884 | 27,625 | 5,000 | 300 |
| kimi-k3 | 1,688 | 93 | 150 | 20,253 | 20,594 | 5,000 | 300 |
| qwen3.8-max | 791 | 63 | 150 | 5,534 | 5,912 | 5,000 | 300 |

## 4. Phân bố độ dài (số từ) theo nguồn

| source | count | mean | std | min | 10% | 50% | 90% | max |
|---|---|---|---|---|---|---|---|---|
| corpus | 24,005 | 151.500 | 65 | 40 | 59 | 158 | 234 | 250 |
| instyle | 3,233 | 112.400 | 56 | 40 | 49 | 100 | 201.800 | 250 |
| official | 2,700 | 112.300 | 55.300 | 40 | 50 | 99 | 199 | 250 |
| open_pool | 445,810 | 111.900 | 54.700 | 40 | 50 | 101 | 199 | 250 |

Hình chi tiết: `reports/figures/eda_A_length_violin.png` (notebook 02).

## 5. Khử trùng lặp và các cụm có nhãn mâu thuẫn

- Liên kết trùng chính xác: 34,842; trùng sau chuẩn hoá: 34,844; gần trùng (MinHash, Jaccard ≥ 0.8): 34,903.
- Dòng bị loại vì trùng (cùng nhãn): 34,855.
- **Cụm có nhãn mâu thuẫn: 1 cụm, 2 dòng** bị loại (cùng một đoạn văn nhưng gắn nhãn mô hình khác nhau → nhãn nhiễu).

25 cụm mâu thuẫn lớn nhất (đầy đủ: `reports/label_conflict_clusters.csv`):

| dup_cluster | n | models | sources |
|---|---|---|---|
| 470,796 | 2 | kimi-k3, qwen3.8-max | corpus |

## 6. Gán `prompt_id`

- Official: nhóm prompt gốc (150 prompt).
- Nguồn có prompt gốc: hash nội dung prompt đã chuẩn hoá.
- Nguồn không có prompt: 164,460 nhóm gốc → 23,262 cụm chủ đề (agglomerative, average linkage, cosine distance ≤ **0.6** trên TF-IDF nội dung chiếu SVD 256 chiều).

Tinh chỉnh ngưỡng trên các đoạn có prompt thật (mỗi đoạn là một đơn vị):

| threshold | n_rows | n_true_prompts | n_clusters | ari | homogeneity | completeness |
|---|---|---|---|---|---|---|
| 0.600 | 3,994 | 575 | 414 | 0.689 | 0.913 | 0.987 |
| 0.700 | 3,994 | 575 | 251 | 0.587 | 0.857 | 0.996 |
| 0.750 | 3,994 | 575 | 184 | 0.512 | 0.815 | 0.997 |
| 0.800 | 3,994 | 575 | 112 | 0.375 | 0.741 | 0.997 |
| 0.850 | 3,994 | 575 | 66 | 0.257 | 0.665 | 0.998 |
| 0.900 | 3,994 | 575 | 28 | 0.095 | 0.500 | 0.998 |

## 7. Lọc rò rỉ

- `max_cos_official ≥ 0.85` (TF-IDF 1–2 gram): loại 0 dòng.
- Prompt trùng/gần trùng prompt official: loại 0 dòng.
- Pool gần chủ đề của 30 prompt Test-Official (cosine centroid ≥ 0.30): 2,611 dòng không bao giờ dùng để train.

## 8. Các tập

- Official: 2,700 đoạn / 150 prompt → Test-Official khoá kín 30 prompt (`data/splits/test_prompts.txt`), phần còn lại chia 5 fold StratifiedGroupKFold theo `prompt_id` (`data/splits/folds.csv`).
- Test-OOD: 5,400 đoạn từ các cụm chủ đề pool được giữ lại hoàn toàn (tối đa 300/mô hình); 24,897 đoạn khác cùng cụm bị bỏ khỏi train.
- Pool train: 440,140 đoạn; cân bằng bằng `pool_rank` (round-robin theo prompt trong mỗi mô hình), mặc định N_MAX = 5,000/mô hình.

## 9. Các giả định

- Văn bản giữ nguyên (không lowercase/NFKC/đổi dấu); chỉ `strip()`.
- Độ dài 40–250 từ (tách theo khoảng trắng).
- MinHash: shingle 5 từ trên văn bản chuẩn hoá (chỉ để so sánh), 64 hoán vị, LSH 8×8, Jaccard ≥ 0.8.
- Rò rỉ: cosine TF-IDF (1,2)-gram ≥ 0.85 với bất kỳ đoạn official nào.
- Ngưỡng cụm chủ đề: 0.6 (chọn theo ARI cao nhất ở bảng mục 6; lưới bắt đầu từ 0.6 vì ưu tiên completeness ≥ 0.98 — các đoạn cùng prompt phải rơi vào cùng cụm để không rò rỉ giữa các fold).
- Liên kết chủ đề pool → official: cosine centroid nội dung ≥ 0.30; dùng để loại pool khỏi fold validation tương ứng khi train.
- Nhãn của dữ liệu cộng đồng là nhãn do tác giả công bố, không được xác thực độc lập.
