# 04 — Spec Mô hình hóa & Đánh giá Đối chứng (Modeling & Evaluation Spec)

## 1. Mục tiêu
Xây dựng và so sánh công bằng **3 cấp độ mô hình** trên cùng một bộ chia chuẩn (`data/splits/${dataset_version}/train.csv`, `val.csv`, `test.csv` và **`test_gold.csv`** — 100% nhãn người xác thực), tập trung giải quyết bài toán **mất cân bằng lớp (class imbalance)** và kiểm chứng giá trị của **metadata KOL / ngữ cảnh lời thoại video**.

---

## 2. Thiết kế 3 Nhánh Mô hình Đối chứng

### Nhánh 1 — Baseline Học máy truyền thống + Embedding đóng băng (Nhanh, Pure PyTorch + Scikit-learn)
* **Tham khảo:** Adapt từ `nmhongtram/tiktok-sentiment-analysis/code/TikTok_sentiment.ipynb` vào `src/modeling/baseline_ml.py`.
* **Cải tiến bắt buộc so với code gốc:**
  * **Bỏ TensorFlow/Keras** (chỉ dùng `MLPClassifier` của scikit-learn hoặc PyTorch MLP) để tránh xung đột VRAM với PyTorch trên cùng 1 GPU Colab T4.
  * **Batch Extraction + Attention-Mask Pooling:** Trích xuất vector 768 chiều từ `vinai/phobert-base-v2` trên cột **`cleaned_text_phobert`** theo batch (`batch_size=64`, `truncation=True, max_length=256`), tính mean pooling có trọng số `attention_mask` và **cache file `.npy`** vào `data/cache/` để tái sử dụng cho mọi mô hình ML.
  * **Xử lý mất cân bằng lớp:** Bật `class_weight="balanced"` cho **Logistic Regression**, **Linear/RBF SVM**, **Random Forest**, và tối ưu siêu tham số (`RandomizedSearchCV`, 5-fold CV) theo **`scoring="f1_macro"`** (thay vì `accuracy`).
  * *(Tùy chọn nếu dữ liệu gán nhãn ít)*: Bật **Pseudo-Labeling** (`confidence > 0.95` + undersampling cân bằng lớp + `sample_weight=0.8`).

### Nhánh 2 — Fine-tune Transformer tiếng Việt xử lý Mất cân bằng lớp (Trọng tâm NLP)
* **Tham khảo Chính (Vendor/Adapt vào `src/modeling/`):**
  * `Dorayaki1201/Toxic-Comment-Classification/src/transformer.py` (HuggingFace `Trainer` + `TransformerClassifier` chuẩn scikit-learn).
  * `HuNom12/Phobert-focal-subcon/src/losses.py` (`FocalLoss` & `JointFocalSupConLoss`).
* **Mô hình so sánh & Cột đầu vào tương ứng (từ `configs/task_config.yaml`):**
  * `uitnlp/visobert` *(tối ưu ngôn ngữ mạng xã hội VN)* → đọc cột **`cleaned_text_visobert`** (SentencePiece, **không** tách từ `_`).
  * `vinai/phobert-base-v2` → đọc cột **`cleaned_text_phobert`** (đã tách từ `ViTokenizer` có `_`).
* **Thử nghiệm Ablation xử lý mất cân bằng lớp:**
  1. `ce`: Standard Cross-Entropy (Baseline Transformer).
  2. `weighted_ce`: **Weighted Cross-Entropy** (`compute_class_weights()` balanced + `weighted_cross_entropy()`).
  3. `focal`: **Focal Loss** (`gamma = 2.0`, `alpha = class_weights`) ghép vào `compute_loss`.
* **Ràng buộc kỹ thuật bắt buộc cho Colab GPU T4 (15GB VRAM):**
  * Pin **`transformers>=4.36,<5.0`** để tokenizer của `uitnlp/visobert` hoạt động chính xác.
  * Dùng FP16 (`fp16=True` / `torch.amp.autocast`), `seed_everything(42)`, lưu checkpoint tốt nhất theo **`val_macro_f1`** với `save_total_limit=1` (tránh đầy Google Drive).
  * Hỗ trợ `gradient_accumulation_steps` (mặc định `batch_size=16, grad_accum=1`; tự hạ xuống `batch_size=8, grad_accum=2` nếu gặp OOM) và gọi `gc.collect(); torch.cuda.empty_cache()` sau mỗi lượt huấn luyện.

### Nhánh 3 — Mô hình Nâng cao: Tích hợp Metadata KOL / Ngữ cảnh Video (Đa đặc trưng)
Chọn 1 trong 2 (hoặc cả 2) hướng nâng cao tùy bài toán chốt ở `05_task_config_template.md`:
* **Hướng 3A (Text + Metadata KOL/Video — `src/modeling/metadata_fusion.py`):**
  * Kế thừa kiến trúc PyTorch `ViSpam_Classifier` với lớp **`CustLinear` / `BasisCustLinear` / `CustBias`** từ `sonlam1102/vispamdetection/meta-data/BERT/pt-vispam-phobert-category.ipynb`.
  * **Quy tắc rời rạc hóa biến số:** Vì `CustLinear` dùng `nn.Embedding` (chỉ nhận ID rời rạc), bắt buộc rời rạc hóa `kol_follower_count` thành biến **`kol_tier`** (`Nano: <10k`, `Micro: 10k–100k`, `Macro: 100k–1M`, `Mega: >1M`) trước khi đưa vào fusion cùng **`vid_is_ad`** (và `topic` nếu có).
* **Hướng 3B (Text + Ngữ cảnh lời thoại Video):**
  * Ghép cặp câu bằng `tokenizer(text=cmt, text_pair=asr_full_transcript, truncation="only_second", max_length=256)` để **luôn bảo toàn 100% nội dung bình luận**, chỉ cắt phần đuôi của `asr_full_transcript` nếu vượt quá 256 token.
  * Hoặc đối chiếu trực tiếp với nhánh **Whisper + LLM-based ABSA** (Strict JSON Schema từ `Rhed-Dev/ai-interview-analyzer`).

---

## 3. Tiêu chuẩn Đánh giá & Phân tích Lỗi (Giai đoạn 6)

### 3.1. Chỉ số bắt buộc (Chấm song song trên `test.csv` và `test_gold.csv`)
Kết quả trên **`test_gold.csv`** (100% nhãn người xác thực) là thước đo chính thức để đối chứng trong báo cáo đồ án:

| Chỉ số | Vai trò |
| :--- | :--- |
| **Macro-F1** *(Chỉ số chính)* | Đánh giá công bằng khi các lớp mất cân bằng |
| **Minority-F1** | Đo trực tiếp hiệu quả trên lớp ít mẫu trọng tâm (`minority_class_id`) |
| **Weighted-F1 & Accuracy** | Chỉ số tham khảo tổng thể |
| **Confusion Matrix** | Ma trận nhầm lẫn chuẩn hóa (Heatmap `seaborn`) |
| **Inference Latency (ms/sample) & Model Size (MB)** | Đánh giá tính khả thi triển khai thực tế |

### 3.2. Chuẩn Output Thực nghiệm & Phân tích Lỗi (Error Analysis)
1. **File log kết quả từng mô hình (`outputs/${dataset_version}/reports/metrics_<model_name>_<ver>.json`):**
   ```json
   {
     "model_name": "visobert_focal",
     "dataset_version": "v1_full",
     "seed": 42,
     "test_full": {"macro_f1": 0.0, "minority_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0},
     "test_gold": {"macro_f1": 0.0, "minority_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0},
     "latency_ms_per_sample": 0.0,
     "model_size_mb": 0.0
   }
   ```
2. **Bảng tổng hợp tự động:** `outputs/${dataset_version}/reports/eval_summary.md` gộp toàn bộ file `metrics_*.json` để so sánh trực tiếp 3 nhánh mô hình.
3. **Phân tích lỗi bắt buộc:** Xuất bảng **20–30 mẫu dự đoán sai tiêu biểu** từ mô hình tốt nhất ra `outputs/${dataset_version}/reports/error_analysis_<best_model>.csv` (encoding `utf-8-sig`) kèm các cột `comment_id`, `raw_text`, `true_label`, `pred_label`, `pred_prob`, `error_category` (mỉa mai/sarcasm, teencode mới, thiếu ngữ cảnh video, nhãn ranh giới mơ hồ).

---

## 4. Tiêu chí Nghiệm thu (Acceptance Criteria)
- [ ] Mọi mô hình ở 3 nhánh đều được đánh giá trên **cùng 1 tập `test.csv` và `test_gold.csv`**, xuất đủ `metrics_*.json` và bảng tổng hợp `eval_summary.md`.
- [ ] Không còn phụ thuộc TensorFlow trong Notebook 04; chạy mượt trên GPU T4 Colab không tràn VRAM.
- [ ] Có biểu đồ `train_loss` / `val_loss` / `val_macro_f1` theo epoch, `Confusion Matrix` và file `error_analysis_<best_model>.csv` (`utf-8-sig`) cho mô hình tốt nhất.
- [ ] Lưu best checkpoint (`checkpoints/best/${dataset_version}/`), file dự đoán `outputs/${dataset_version}/predictions/test_preds.csv` và `requirements.txt` cố định `transformers>=4.36,<5.0`.

---

## 5. Nhánh Chính thức: Engagement–Sentiment Gap + ML Thuần (`05_engagement_gap_ml.ipynb` / `src/modeling/engagement_gap.py`)

*(Kế thừa & nâng cấp bài báo Rizki et al., 2026 — chạy tối ưu cho dữ liệu nhỏ 200–600 video; còn 3 nhánh Deep Learning ở Mục 2 là nhánh mở rộng tùy chọn trong `04_train_and_eval.ipynb`.)*

### 5.1. 5 Ràng buộc Kỹ thuật Bắt buộc
1. **Nguồn cảm xúc & Đọc động `id2label`:** Mặc định đọc `llm_labeled.parquet` từ GĐ 3 (`sentiment_source: "llm"`); nếu dùng dự phòng `5CD-AI/Vietnamese-Sentiment-visobert` (`sentiment_source: "visobert"`), bắt buộc đọc động `model.config.id2label`, suy luận theo batch và cache cấp bình luận vào `data/cache/`.
2. **Lọc nhiễu & An toàn cột:** Chỉ giữ video có **`>= min_comments_per_video` (`10`)** bình luận sạch; luôn `fillna(0)` cho `vid_save_count` và các cột đếm khi tính `vid_engagement_rate = (like + comment + share + save) / max(play_count, 1)`.
3. **Chống rò rỉ nhãn & Tránh đa cộng tuyến trong `X`:**
   * Giữ `pct_pos`, `pct_neu`, `pct_neg` cho EDA & Ma trận Gap, nhưng **tập đặc trưng `X` đưa vào ML chỉ dùng `net_sentiment` và `sentiment_entropy`** (không đưa cả 4 cột cùng lúc, và cấm tuyệt đối mọi cột đếm tương tác gốc qua `FORBIDDEN_LEAKAGE_COLS`).
4. **Chống Leakage tuyệt đối trong CV:** Đóng gói `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, và `TfidfVectorizer + TruncatedSVD(8)` bên trong **`ColumnTransformer` + `Pipeline`** để fit riêng từng fold; chạy song song **`StratifiedKFold(5)`** và **`StratifiedGroupKFold(5)` gom nhóm theo `kol_username`**.
5. **Chống Overfit cho dữ liệu nhỏ & Giải thích mô hình:** Dùng siêu tham số chính quy hóa (`max_depth=3..4`, `min_child_samples=10`, `subsample=0.8`, `colsample_bytree=0.8`) cho **Logistic Regression, Random Forest, XGBoost, LightGBM**; chấm **Balanced Accuracy, Macro-F1, ROC-AUC (OvR)** và xuất cả **Permutation Importance** lẫn **SHAP Beeswarm Plot**.
