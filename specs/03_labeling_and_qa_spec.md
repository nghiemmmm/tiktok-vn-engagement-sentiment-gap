# 03 — Spec Gán nhãn Bán tự động bằng LLM & Kiểm định Chất lượng (Labeling & QA Spec)

## 1. Mục tiêu
Gán nhãn hàng loạt cho tập bình luận từ `data/processed/${dataset_version}/clean_dataset.parquet` một cách tiết kiệm chi phí, kiểm soát chất lượng khoa học bằng **Human-in-the-loop + Cohen's Kappa / Krippendorff's Alpha**, và chia tập `data/splits/${dataset_version}/train,val,test.csv` đảm bảo **không rò rỉ dữ liệu (zero data leakage)** và **không thiên lệch LLM-tự-chấm-LLM**.

---

## 2. Kiến trúc Gán nhãn Bán tự động (Giai đoạn 4A)
Kết hợp các module Vendor/Adapt trong `src/labeling/`:
* **Orchestrator (Batching, Cache, Retry, Flagging):** Adapt từ `dmanhlr/llm-bulk-classifier` (`src/bulk_llm/batching.py`, `cache.py`, `evaluate.py`).
* **Strict JSON Schema Client:** Adapt từ `Rhed-Dev/ai-interview-analyzer` (`src/ai_interview_analyzer/llm/openai_client.py`) — hỗ trợ mọi endpoint tương thích OpenAI (*Gemini OpenAI-compat, Qwen/vLLM, Groq, Mistral*) với `response_format: json_schema (strict: True)` và xác thực **Pydantic**.
* **Dự phòng:** `hanifekaptan/ai-agent-for-aspect-based-sentiment-analysis` (`app/services/absa_service.py` + `app/llm/client.py`) nếu muốn gọi trực tiếp Google Gemini qua LangChain.

### 2.1. Quy trình chạy Batch Prompting theo `video_id` (Tiết kiệm Token)
1. **Gom batch theo từng `video_id` (`group_batch_by_video: true`):**
   * Chia bình luận của cùng một video thành các lô **K = 10–20 bình luận / request**.
   * Truyền `vid_description` + `asr_full_transcript` (cắt tối đa **`max_transcript_chars = 500`** ký tự, nếu `asr_status == "ok"`) **1 lần duy nhất ở đầu batch** thay vì lặp lại cho từng bình luận.
2. **Đầu vào từng bình luận:** `comment_id` và `raw_text` (đã ẩn danh `@USER`).
3. **Đầu ra JSON bắt buộc cho từng dòng (xác thực Pydantic):**
   ```json
   {
     "comment_id": "string",
     "label": "ENUM_FROM_TASK_CONFIG",
     "confidence": 0.0,
     "aspects": [{"aspect": "string", "sentiment": "pos|neu|neg"}],
     "rationale": "Giải thích ngắn <= 20 từ"
   }
   ```
4. **Cache thông minh, Retry & Giới hạn ngân sách:**
   * **Cache Key bắt buộc gắn phiên bản prompt:** `cache_key = SHA-256(comment_id + model_name + prompt_version)` lưu dạng append-only tại `data/cache/llm_labels_cache.jsonl`. Khi chỉnh prompt lên `v2`, hệ thống tự chạy lại mà không dùng nhầm nhãn cũ của `v1`.
   * **Solo Retry:** Dòng nào bị thiếu hoặc sai định dạng JSON trong batch sẽ được tự động gửi lại riêng lẻ (`chunk = 1`).
   * **Budget Guard:** Dừng an toàn khi tổng chi phí ước tính chạm `max_budget_usd` trong `configs/task_config.yaml`.
   * **Confidence Flagging:** Gắn cờ `needs_review = True` cho mọi dòng có `confidence < review_threshold` (mặc định `0.75`).

---

## 3. Quy trình Kiểm định Chất lượng & Human-in-the-loop (Giai đoạn 4B)
Sử dụng các hàm thuần Python adapt từ `aliabbas-muhammadi/judgelab` (`src/labeling/qa_metrics.py`):

1. **Xuất file duyệt tay thân thiện với Excel / Google Sheets (encoding `utf-8-sig`):**
   * `data/annotation/${dataset_version}/to_annotate_gold.csv`: tập mẫu phân tầng cho người gán nhãn độc lập (**30 mẫu** ở `mode: pilot`, **200–500 mẫu** ở `mode: full`), ẩn cột `llm_label` khi gán độc lập để tránh hiệu ứng mỏ neo (anchoring bias).
   * `data/annotation/${dataset_version}/to_review_low_conf.csv`: toàn bộ các dòng `needs_review = True` gồm các cột tối giản (`comment_id`, `video_id`, `raw_text`, `vid_description`, `llm_label`, `confidence`, `human_label`).
2. **Đo độ đồng thuận (Inter-Annotator Agreement) & Xuất `qa_report.json`:**
   * Tính **Cohen's Kappa (`cohen_kappa`)**, `raw_agreement` và `Macro-F1` giữa *Người (Gold) vs. LLM*.
   * Nếu có ≥ 2 người gán nhãn hoặc đối chiếu nhiều LLM (vd: Gemini vs Groq/Qwen): tính thêm **Krippendorff's Alpha** + **Bootstrap 95% CI**.
   * **Ngưỡng đạt yêu cầu:** $\kappa \ge 0.70$ (tốt: $\ge 0.75$). Nếu thấp hơn → cập nhật prompt + few-shot examples, tăng `prompt_version` (vd: `v1` → `v2`) và chạy kiểm định lại.
   * Lưu toàn bộ kết quả tại `outputs/${dataset_version}/reports/qa_report.json`.
3. **Ghi nhận nguồn nhãn (`label_source`):**
   * Mọi dòng đã được người gán độc lập hoặc duyệt lại ghi `label_source = "human_verified"` (lấy `human_label` làm nhãn cuối).
   * Các dòng còn lại ghi `label_source = "llm"`.

---

## 4. Quy tắc Chia tập dữ liệu (Chống Data Leakage & Chống Thiên lệch LLM)
1. **Group Split theo `video_id`:**
   * Ở `mode: full` (và `mode: pilot` với tối thiểu **3 video**): **BẮT BUỘC chia theo nhóm `video_id`** (`StratifiedGroupKFold` / phân nhóm cân bằng nhãn) theo tỷ lệ **70% Train / 15% Val / 15% Test** (`seed = 42`).
   * *Fallback an toàn cho `mode: pilot`:* Nếu số video thực tế `< 3`, tự động chuyển sang `StratifiedShuffleSplit` theo dòng và ghi cảnh báo trong log.
2. **Ưu tiên nhãn người xác thực cho tập Test (`prioritize_human_gold_in_test: true`):**
   * Các video chứa tập mẫu Gold (`human_verified`) được ưu tiên đưa vào tập Test (hoặc xuất thêm file đánh giá riêng **`test_gold.csv`** chỉ gồm 100% mẫu `human_verified`) để chứng minh kết quả mô hình ở GĐ 5 đo trên nhãn thực tế của con người, không bị thiên lệch *LLM tự chấm LLM*.
3. **Đầu ra cố định tại `data/splits/${dataset_version}/`:**
   * `train.csv`, `val.csv`, `test.csv`, và `test_gold.csv` (tập con 100% nhãn người xác thực).

---

## 5. Colab Secrets bắt buộc & Tiêu chí Nghiệm thu
* **Colab Secrets cần cấu hình cho Notebook 03:**
  * `GEMINI_API_KEY` *(chính)* và `GROQ_API_KEY` *(dự phòng)*.
* **Tiêu chí Nghiệm thu (Acceptance Criteria):**
  - [ ] 100% dòng trong `train.csv`, `val.csv`, `test.csv` có `label` hợp lệ thuộc cấu hình `configs/task_config.yaml`.
  - [ ] Có file `outputs/${dataset_version}/reports/qa_report.json` ghi rõ `cohen_kappa`, `raw_agreement`, `llm_macro_f1_on_gold`, và `review_rate`.
  - [ ] Khi số video $\ge 3$: giao giữa tập `video_id` của `train`, `val`, `test` là tập rỗng (`set(train.video_id) & set(test.video_id) == set()`).
  - [ ] File `test_gold.csv` chứa 100% mẫu có `label_source == "human_verified"`.
