# 00 — Tổng quan & Kiến trúc Dự án (Project Overview Spec)

## 1. Mục tiêu tổng quát
Xây dựng một **khung quy trình Khoa học Dữ liệu (End-to-End Data Science Pipeline)** tổng quát, tái lập được trên **Google Colab**, phục vụ thu thập, làm sạch, phân tích khám phá (EDA), gán nhãn bán tự động và mô hình hóa dữ liệu **video & bình luận TikTok tiếng Việt**.

Khung này được thiết kế **độc lập với miền bài toán (domain-agnostic)** và vận hành theo nguyên tắc **Configuration-Driven**:
* **`configs/task_config.yaml`** là nguồn cấu hình máy đọc được duy nhất (**Single Source of Truth**) cho toàn bộ 4 notebook.
* **`specs/05_task_config_template.md`** là tài liệu đặc tả học thuật tương ứng đi kèm báo cáo.
* Hỗ trợ 2 chế độ vận hành:
  * **`mode: pilot`** — Chạy thử thông suốt toàn bộ pipeline từ GĐ 1 → GĐ 6 trên quy mô nhỏ (**2–3 video, ~100–200 bình luận**) trong ~15 phút để kiểm chứng kỹ thuật trước khi thu thập dữ liệu lớn.
  * **`mode: full`** — Chạy đầy đủ quy mô đồ án (khuyến nghị 15–20 KOLs, 3.000–5.000 bình luận).

---

## 2. Kiến trúc Pipeline tổng thể

```mermaid
flowchart TD
    CFG["configs/task_config.yaml<br/>(mode: pilot | full, enable_asr, labels, paths)"]

    S1A["GĐ 1A: Crawl Video & Comment<br/>(Apify mặc định | Backup: tokscrape / TikTokApi)"]
    S1B["GĐ 1B: Video ASR (Tùy chọn: enable_asr=false)<br/>(yt-dlp + faster-whisper | Backup: Google ASR)"]
    S2["GĐ 2: Làm sạch Bảng & Văn bản VN<br/>(ViTIED schema + 10-step Text Cleaning)"]
    S3["GĐ 3: EDA & Visualization<br/>(Stats, Ads vs Non-Ads, 5 WordClouds)"]
    S4["GĐ 4: Gán nhãn Batch LLM & Kiểm định QA<br/>(llm-bulk-classifier + Strict JSON + judgelab Kappa)"]
    S5["GĐ 5 (Chính): Engagement-Sentiment Gap + ML thuần<br/>(05_engagement_gap_ml: LR/RF/XGBoost/LightGBM + SHAP)"]
    S5B["GĐ 5 (Mở rộng tùy chọn): Fine-tune Deep Learning<br/>(04_train_and_eval: ViSoBERT/PhoBERT + Metadata)"]
    S6["GĐ 6: Đánh giá & Báo cáo<br/>(Gap Matrix, Balanced Acc, Macro-F1, ROC-AUC, SHAP)"]

    CFG -.-> S1A
    CFG -.-> S2
    CFG -.-> S4
    CFG -.-> S5

    S1A -->|"data/raw/<ver>/raw_kols,videos,comments.jsonl"| S2
    S1A -->|"video_urls (nếu enable_asr=true)"| S1B
    S1B -->|"data/raw/<ver>/raw_transcripts.jsonl"| S2
    S2 -->|"data/processed/<ver>/clean_dataset.parquet"| S3
    S2 -->|"data/processed/<ver>/clean_dataset.parquet"| S4
    S4 -->|"data/processed/<ver>/llm_labeled.parquet"| S5
    S4 -.->|"data/splits/<ver>/train,val,test.csv"| S5B
    S5 -->|"engagement_ml_cv_*.json + SHAP"| S6
    S5B -.->|"checkpoints/best/ + metrics.json"| S6
```

* **Xử lý nhánh ASR tùy chọn (`collection.enable_asr` — mặc định `false`):**
  * Khi `enable_asr: false`: GĐ 2 tự động bỏ qua `raw_transcripts.jsonl` và điền `asr_full_transcript = ""`, `asr_status = "disabled"`.
  * Khi `enable_asr: true` nhưng video chỉ có nhạc nền (không có giọng nói): gán `asr_full_transcript = ""`, `asr_status = "no_speech"` (không làm dừng pipeline).

---

## 3. Chiến lược Tích hợp Repository (Pip vs. Vendor/Adapt vào `src/`)

Để tránh xung đột phiên bản trên Colab và giữ codebase gọn nhẹ, các repository tham khảo được tích hợp theo **2 cơ chế rõ ràng**:

| Giai đoạn | Repo Chính (Primary) | Repo Dự phòng (Backup) | Cơ chế tích hợp |
| :--- | :--- | :--- | :--- |
| **GĐ 1A. Crawl TikTok** | **Apify** (`apify-client` / `apify_import`) | `AntoinePaix/tokscrape`, `chenty2333/TikTok-YouTube_CommentScraper` | **Pip install** (`apify-client`) + Adapter chuẩn hóa `src/collect/adapters.py` xuất `raw_*.jsonl` |
| **GĐ 1B. Video ASR** | `Rhed-Dev/ai-interview-analyzer` (`faster-whisper`) | `nmhongtram/.../Gemini_summarize.ipynb` | **Pip install** (`faster-whisper`, `yt-dlp`) + **Vendor/Adapt** `FasterWhisperTranscriber` vào `src/collect/asr.py` |
| **GĐ 2A. Schema Bảng** | `dthn-anna/ViTIED` (`Dataset/training_data.csv`) | — | **Tham khảo Schema** để cài đặt hàm tạo feature trong `src/preprocess/tabular.py` |
| **GĐ 2B & 3. Text & EDA** | `nmhongtram/tiktok-sentiment-analysis` | — | **Copy tài nguyên** (`teencode4.txt`, `vietnamese-stopwords.txt`) vào `data/resources/` + **Vendor/Adapt** hàm làm sạch (đã vá lỗi thứ tự regex) & hàm vẽ EDA vào `src/preprocess/` và `src/eda/` |
| **GĐ 4A. Batch Labeling** | `dmanhlr/llm-bulk-classifier` + `Rhed-Dev` (`openai_client.py`) | `hanifekaptan/ai-agent-for-aspect-based-sentiment-analysis` | **Vendor/Adapt** `batching.py`, `cache.py` và Strict JSON Schema client vào `src/labeling/` |
| **GĐ 4B. Agreement QA** | `aliabbas-muhammadi/judgelab` | — | **Vendor/Adapt** `agreement.py`, `krippendorff.py`, `bootstrap.py` vào `src/labeling/qa_metrics.py` |
| **GĐ 5. Modeling** | `Dorayaki1201/Toxic-Comment-Classification` (`transformer.py`) + `HuNom12/Phobert-focal-subcon` (`losses.py`) + `sonlam1102/vispamdetection` (`CustLinear`) | `nmhongtram/.../TikTok_sentiment.ipynb` (Baseline ML) | **Vendor/Adapt** chọn lọc vào `src/modeling/` (`losses.py`, `trainer_visobert.py`, `metadata_fusion.py`, `baseline_ml.py`) |

> **Quy tắc ghi nguồn:** Mọi file được Vendor/Adapt trong `src/` phải ghi chú rõ nguồn repository gốc, tác giả và các chỉnh sửa đã thực hiện ở docstring đầu file.

---

## 4. Ma trận Thực thi 4 Notebook Độc lập (Colab-First)

Tách thành **4 Notebook độc lập** để cô lập thư viện và chỉ dùng GPU T4 ở bước thực sự cần:

| Notebook | Runtime Colab | Nhóm thư viện cốt lõi | Input bắt buộc | Output bàn giao |
| :--- | :---: | :--- | :--- | :--- |
| **`01_collect_and_asr.ipynb`** | CPU *(GPU T4 nếu `enable_asr: true`)* | `apify-client`, `pyyaml`, `yt-dlp`, `faster-whisper` *(tùy chọn `tokscrape`)* | `configs/task_config.yaml` | `data/raw/<ver>/raw_kols,videos,comments.jsonl` |
| **`02_clean_and_eda.ipynb`** | CPU | `pandas`, `pyarrow`, `pyvi`, `emoji`, `langdetect`, `matplotlib`, `seaborn`, `wordcloud` | `data/raw/<ver>/*.jsonl`, `data/resources/*.txt`, `configs/task_config.yaml` | `data/processed/<ver>/clean_dataset.parquet`, `outputs/<ver>/figures/` |
| **`03_llm_label_and_qa.ipynb`** | CPU | `httpx`, `pydantic`, `scikit-learn`, `pandas`, `pyyaml` | `clean_dataset.parquet`, `configs/task_config.yaml` | `llm_labeled.parquet`, `data/splits/<ver>/*.csv`, `qa_report.json` |
| **`05_engagement_gap_ml.ipynb`** *(Chính)* | CPU *(GPU T4 nếu dùng dự phòng ViSoBERT)* | `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `scipy`, `matplotlib`, `seaborn` | `clean_dataset.parquet`, `llm_labeled.parquet`, `configs/task_config.yaml` | `video_level_dataset.parquet`, `Gap Matrix`, `engagement_ml_cv_*.json`, `Permutation Importance`, `SHAP` |
| **`04_train_and_eval.ipynb`** *(Mở rộng DL)* | **GPU T4** | `torch`, `transformers>=4.36,<5.0`, `accelerate`, `scikit-learn`, `seaborn` | `data/splits/<ver>/*.csv`, `configs/task_config.yaml` | `checkpoints/best/`, `eval_summary.md`, `metrics_*.json` |

---

## 5. Quy chuẩn Lưu trữ 2 Tầng (Google Drive vs. Colab Local)

Không sử dụng Hadoop HDFS. Dữ liệu được quản lý theo **2 tầng lưu trữ** cấu hình qua `paths` trong `configs/task_config.yaml`:

1. **Tầng bền vững (`DRIVE_ROOT`, vd: `/content/drive/MyDrive/KHDL_TikTok/`):**
   * Lưu toàn bộ dữ liệu có giá trị lâu dài: `configs/`, `data/resources/`, `data/raw/<ver>/`, `data/processed/<ver>/`, `data/splits/<ver>/`, `data/cache/` (LLM cache/checkpoint chống mất tiền API), `outputs/figures/`, `outputs/reports/`, và **chỉ lưu best model checkpoint** (`checkpoints/best/`).
2. **Tầng tạm tốc độ cao (`LOCAL_TMP`, vd: `/tmp/khdl_work/`):**
   * Lưu file video `.mp4`, audio `.wav` (xóa ngay sau khi `faster-whisper` chạy xong từng video để tránh đầy ổ Colab) và các checkpoint trung gian theo từng epoch trong lúc huấn luyện.

---

## 6. Luật Chuyển đổi Dự phòng (Fallback Trigger Rules)

| Thành phần | Điều kiện kích hoạt Fallback | Hành động chuyển đổi |
| :--- | :--- | :--- |
| **TikTok Crawler** | Hết credit Apify hoặc không dùng API live | Chuyển sang `apify_import` (tải JSON từ web Apify) hoặc fallback `tokscrape` / `TikTokApi` → chạy cùng `src/collect/adapters.py` chuẩn hóa về `raw_*.jsonl`. |
| **Video ASR** | Colab hết quota GPU T4 hoặc tốc độ `faster-whisper` trên CPU **> 30 giây/video** | Hạ model `faster-whisper` xuống `tiny`/`base` (`compute_type="int8"`) hoặc chuyển sang Google `SpeechRecognition` (`vi-VN`). |
| **LLM Labeling** | Provider chính trả về lỗi `429 / QuotaExceeded` liên tiếp sau khi đã retry backoff | Đổi `llm.base_url` + `llm.model` + API key sang provider tương thích OpenAI khác (Gemini / Qwen / Groq / Mistral) và **tiếp tục từ file cache hiện có** (không chạy lại các dòng đã xong). |

---

## 7. Ràng buộc Phiên bản, Đạo đức & Quản trị Thực nghiệm

1. **Ràng buộc phiên bản bắt buộc:**
   * `transformers>=4.36,<5.0` (bắt buộc dòng 4.x vì `transformers>=5.0` tách token `uitnlp/visobert` bị sai).
   * Cố định `seed = 42` trên `random`, `numpy`, `torch`, `torch.cuda` và `train_test_split` / `StratifiedGroupKFold`.
2. **Đạo đức & Ẩn danh dữ liệu nhất quán:**
   * Chỉ thu thập dữ liệu công khai; thay toàn bộ `@username` trong văn bản bằng `@USER`.
   * Băm ID người bình luận theo công thức nhất quán: `author_hash = SHA-256(HASH_SALT + author_id)`. Giá trị `HASH_SALT` được lưu cố định trong **Colab Secrets** (không bao giờ commit lên Git) để vừa chống dò ngược vừa phát hiện được cùng 1 tài khoản bình luận lặp lại (seeding/spam) qua các đợt thu thập.
   * Ánh xạ tên kênh KOL sang `kol_alias` (vd: `KOL_01`) khi xuất bảng biểu vào báo cáo học thuật.
3. **Quản trị phiên bản dữ liệu & Thực nghiệm (`dataset_version`):**
   * Mọi dữ liệu trung gian được tách thư mục theo phiên bản (`v0_pilot`, `v1_full`, `v2_full`) để không ghi đè nhầm khi cập nhật prompt hay bổ sung dữ liệu.
   * Mỗi lần chạy mô hình ở GĐ 5 bắt buộc xuất 1 file `outputs/reports/metrics_<model_name>_<ver>.json` chứa `{model_name, dataset_version, seed, macro_f1, minority_f1, weighted_f1, accuracy, latency_ms}` để tự động tổng hợp bảng đối chứng.
