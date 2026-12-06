# 05 — Mẫu Cấu hình Bài toán (Pluggable Task Config Template)

> **Hướng dẫn sử dụng:** Khi bạn chốt đề tài/ngành hàng cụ thể cho đồ án (ví dụ: *Trust Modeling KOLs*, *Sentiment Analysis*, *ABSA*, hay *Spam/Seeding Detection*), chỉ cần điền các mục `[TBD]` bên dưới mà **không cần sửa lại** các spec kỹ thuật từ `00` đến `04`.

---

## 1. Định danh Đề tài & Quy mô
* **Tên đề tài:** `[TBD — VD: Phân tích và Mô hình hóa mức độ tin tưởng KOLs trên TikTok tiếng Việt]`
* **Loại bài toán:** `[TBD — Phân loại đa lớp / ABSA / Phát hiện Spam / ...]`
* **Quy mô nhóm & Thời gian:** `[TBD — Cá nhân hoặc X thành viên | Y tuần]`
* **Mục tiêu số lượng mẫu:** `[TBD — VD: 15–20 KOLs, 3.000–5.000 bình luận]`

---

## 2. Phạm vi Ngành hàng & Nguồn thu thập
* **Các ngành hàng / Chủ đề mục tiêu:**
  1. `[TBD — Ngành 1]`
  2. `[TBD — Ngành 2]`
  3. `[TBD — Ngành 3 (nếu có)]`
* **Tiêu chí chọn KOL / Từ khóa / Hashtag:**
  * Nhóm A (đối chứng 1): `[TBD — VD: KOL uy tín / chuyên môn]`
  * Nhóm B (đối chứng 2): `[TBD — VD: KOL booking dày / tranh cãi]`
* **Cụm từ chuyên ngành cần gộp (`merge_phrases` cho GĐ 2):**
  * `[TBD — VD: "kem chống nắng", "nâng tone", "kiềm dầu", "nhận booking", "quảng cáo lố"]`

---

## 3. Bộ Nhãn & Quy tắc Gán nhãn (Annotation Guidelines)

| Tên nhãn (`label`) | ID | Định nghĩa ngắn gọn | Ví dụ điển hình |
| :--- | :---: | :--- | :--- |
| `[TBD — Label_0]` | `0` | `[TBD]` | `[TBD]` |
| `[TBD — Label_1]` | `1` | `[TBD]` | `[TBD]` |
| `[TBD — Label_2]` | `2` | `[TBD]` | `[TBD]` |

* **Danh sách khía cạnh ABSA (nếu bật nhánh ABSA):** `[TBD — VD: chất_lượng_sản_phẩm, giá_cả, độ_trung_thực_KOL, trải_nghiệm_mua_hàng]`
* **Quy tắc xử lý ca ranh giới (Edge Cases):**
  * Bình luận khen ngoại hình/nhạc nền: → `[TBD]`
  * Bình luận hỏi giá/xin link mua hàng: → `[TBD]`
  * Bình luận mỉa mai / châm biếm (sarcasm): → `[TBD]`
* **Ngưỡng kiểm định chất lượng nhãn (GĐ 4B):**
  * Tập mẫu người gán độc lập (Gold): `[TBD — 200 đến 500 mẫu]`
  * Ngưỡng Cohen's Kappa tối thiểu: `>= 0.75`
  * Ngưỡng `review_threshold` của LLM: `0.75`

---

## 4. Câu hỏi Nghiên cứu (Research Questions)
* **RQ1 (EDA — Hành vi / Thương mại):** `[TBD]`
* **RQ2 (EDA — So sánh nhóm / Ngành hàng):** `[TBD]`
* **RQ3 (EDA — Tương quan tương tác / Ngôn ngữ):** `[TBD]`
* **Giả thuyết Mô hình hóa (H1):** `[TBD — VD: So sánh ViSoBERT chỉ đọc bình luận vs. ViSoBERT + Metadata / Whisper + LLM ABSA]`

---

## 5. Cấu hình Huấn luyện nhanh (Cho GĐ 5)
* **Tỷ lệ chia tập (Group Split theo `video_id`):** `70% Train / 15% Val / 15% Test` (`seed = 42`)
* **Lớp thiểu số trọng tâm (`minority_class`):** `[TBD — VD: ID của lớp Negative Trust / Spam]`
* **Mô hình bắt buộc chạy:**
  - [ ] Baseline ML: `vinai/phobert-base-v2` (frozen) + LR / SVM / RF / MLP
  - [ ] Fine-tune Imbalanced: `uitnlp/visobert` + Weighted CE & Focal Loss (`transformers<5`)
  - [ ] Nâng cao: `[TBD — Chọn Hướng 3A (Text+Metadata) hoặc 3B (Whisper+LLM ABSA) hoặc cả 2]`
