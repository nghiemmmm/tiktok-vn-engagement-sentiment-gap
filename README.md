# KHDL — Engagement–Sentiment Gap & Video Engagement Prediction (TikTok VN)

Đồ án Khoa học Dữ liệu theo hướng **Phân tích khoảng cách Tương tác – Cảm xúc (*Engagement–Sentiment Gap*) và Dự đoán Mức độ Tương tác Video TikTok tiếng Việt bằng Machine Learning thuần** *(kế thừa & nâng cấp khung phương pháp Rizki et al., 2026)*, kết hợp **LLM Batch Labeling (Gemini/Groq) + Kiểm định Cohen's Kappa**.

---

## 1. Luồng chạy chính thức trên Google Colab (4 Notebook)

Toàn bộ tham số được điều khiển tập trung tại `configs/task_config.yaml` (Code lưu trên GitHub, Data & Outputs lưu bền vững trên Google Drive):

1. **`notebooks/01_collect_and_asr.ipynb`** — Cào metadata KOL, video & bình luận công khai qua **Apify** (`crawler_primary: "apify"`, `enable_asr: false`, giới hạn `max_replies_per_comment: 5`, ẩn danh `author_hash`), lưu dạng `.jsonl` (append + resume) lên Google Drive.
2. **`notebooks/02_clean_and_eda.ipynb`** — Ghép bảng theo tiền tố `kol_/vid_/cmt_` (giữ nguyên `topic`), làm sạch văn bản tiếng Việt 10 bước, xuất `clean_dataset.parquet`, `cleaning_funnel.json` và bộ biểu đồ EDA + WordCloud tiếng Việt.
3. **`notebooks/03_llm_label_and_qa.ipynb`** — Gán nhãn cảm xúc hàng loạt theo lô gom theo `video_id` bằng **Gemini / Groq** (Strict JSON + cache gắn `prompt_version`), xuất CSV (`utf-8-sig`) duyệt tay và tính **Cohen's Kappa / Krippendorff's Alpha** → xuất `llm_labeled.parquet`.
4. **`notebooks/05_engagement_gap_ml.ipynb`** — Nạp `llm_labeled.parquet` (hoặc dự phòng `5CD-AI/Vietnamese-Sentiment-visobert`) → tổng hợp cấp video (`min_comments_per_video: 10`) → vẽ **Ma trận Engagement–Sentiment Gap** → chạy **5-Fold `StratifiedKFold` & `StratifiedGroupKFold(kol_username)`** (Logistic Regression, Random Forest, XGBoost, LightGBM) với `ColumnTransformer` chống leakage → xuất **Permutation Importance & SHAP Beeswarm Plot**.

> *Ghi chú:* `notebooks/04_train_and_eval.ipynb` là nhánh mở rộng tùy chọn nếu muốn fine-tune Deep Learning (`uitnlp/visobert` / `vinai/phobert-base-v2` + Weighted CE / Focal Loss) sau này.

---

## 2. Cấu trúc Dự án

```text
KHDL/
├── configs/task_config.yaml        # Single Source of Truth (mode: pilot | full)
├── specs/                          # Bộ 6 tài liệu đặc tả kỹ thuật (00..05)
├── data/resources/                 # Từ điển teencode4.txt & vietnamese-stopwords.txt
├── requirements/                   # Phụ thuộc tách riêng cho từng Notebook (01..05)
├── src/
│   ├── core/                       # Config loader (auto Local/Colab), JSONL I/O, Secrets
│   ├── collect/                    # Apify/tokscrape adapters, crawler, optional ASR
│   ├── preprocess/                 # Tabular merge & 10-step Vietnamese text cleaner
│   ├── eda/                        # Bộ biểu đồ EDA & 5 WordClouds tiếng Việt
│   ├── labeling/                   # Strict JSON LLM client, cache, batching, QA Kappa, splitter
│   └── modeling/                   # Engagement-Sentiment Gap + ML, losses, ViSoBERT, fusion, eval
├── notebooks/                      # 01, 02, 03, 05 (Chính) + 04 (Mở rộng DL)
└── tests/                          # 6 bộ kiểm thử (16/16 unit & E2E tests)
```

---

## 3. Hướng dẫn chạy nhanh trên Google Colab (`mode: pilot` → `mode: full`)

1. **Đẩy repo lên GitHub** (`.gitignore` đã tự động loại trừ dữ liệu thô, file `.parquet`, `.jsonl`, `.env`, checkpoint).
2. **Tạo thư mục `KHDL_TikTok` trên Google Drive** để lưu dữ liệu bền vững.
3. **Cấu hình Colab Secrets** (biểu tượng 🔑 ở thanh bên trái Colab):
   * `KHDL_HASH_SALT` *(bắt buộc)* — chuỗi muối tự đặt để băm ẩn danh ID người bình luận.
   * `APIFY_API_TOKEN` *(bắt buộc khi `crawler_primary: apify`)* — token từ Apify.
   * `GEMINI_API_KEY` *(bắt buộc ở Notebook 03)* — API key từ Google AI Studio.
   * `GROQ_API_KEY` *(tùy chọn)* — dự phòng tự động chuyển khi Gemini gặp lỗi 429/Quota.
4. **Điền danh sách mục tiêu** vào `collection.targets` trong `configs/task_config.yaml` (3–5 URL cho `mode: pilot`; 15–30 KOLs / 3–5 `topic` cho `mode: full`).
5. **Chạy lần lượt:** `01_collect_and_asr.ipynb` → `02_clean_and_eda.ipynb` → `03_llm_label_and_qa.ipynb` → `05_engagement_gap_ml.ipynb`.

---

## 4. Chạy Kiểm thử Cục bộ (Local)

```powershell
$env:PYTHONPATH = "d:\KHDL"
pytest -v tests/
```
*(Tất cả 16/16 unit tests & E2E smoke test từ GĐ 1 → GĐ 4 đều PASS).*
