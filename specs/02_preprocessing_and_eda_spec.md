# 02 — Spec Làm sạch Dữ liệu, Tạo Đặc trưng & EDA (Preprocessing & EDA Spec)

## 1. Mục tiêu
Biến 4 file Raw JSONL (`data/raw/${dataset_version}/*.jsonl`) thành **1 bảng dữ liệu phẳng, sạch (`data/processed/${dataset_version}/clean_dataset.parquet`)**, xuất báo cáo phễu làm sạch (`cleaning_funnel.json`) và tạo bộ **biểu đồ EDA chuẩn** phục vụ báo cáo Khoa học Dữ liệu và thiết kế mô hình.

---

## 2. Xử lý Dữ liệu Bảng & Tạo Đặc trưng (Tabular Cleaning & Feature Engineering)
Kế thừa schema từ `dthn-anna/ViTIED/Dataset/training_data.csv` và logic tổng hợp từ `nmhongtram/tiktok-sentiment-analysis/code/TikTok_sentiment.ipynb`.

### 2.1. Quy ước đặt tiền tố cột trước khi ghép bảng (Chống trùng tên cột)
Trước khi `pandas.merge()`, bắt buộc đổi tên các cột theo tiền tố để tránh phát sinh `_x`/`_y`:
* `raw_kols.jsonl` → tiền tố **`kol_`** (vd: `kol_username`, `kol_alias`, `kol_follower_count`, `kol_heart_count`, `kol_verified`).
* `raw_videos.jsonl` → tiền tố **`vid_`** (vd: `video_id`, `vid_url`, `vid_play_count`, `vid_like_count`, `vid_comment_count`, `vid_share_count`, `vid_save_count`, `vid_is_ad`, `vid_is_slideshow`, `vid_language`, `vid_created_at`, `vid_scrape_time`; riêng cột **`topic`** được giữ nguyên tên để đồng bộ trực tiếp sang GĐ 5).
* `raw_comments.jsonl` → tiền tố **`cmt_`** (vd: `comment_id`, `video_id`, `cmt_text`, `cmt_like_count`, `cmt_reply_count`, `cmt_created_at`, `cmt_parent_id`, `author_hash`).
* `raw_transcripts.jsonl` → tiền tố **`asr_`** (vd: `video_id`, `asr_status`, `asr_model`, `asr_full_transcript`). *(Nếu `enable_asr: false`, tự động tạo `asr_status = "disabled"` và `asr_full_transcript = ""`.)*

### 2.2. Quy trình Làm sạch bảng & Ghi nhận Phễu làm sạch (`cleaning_funnel.json`)
1. **Khử trùng lặp:** Xóa trùng theo `video_id` (bảng video) và `comment_id` (bảng comment).
2. **Ghép bảng (`left join`):** `comments` ← `videos` (`video_id`) ← `kols` (`kol_username`) ← `transcripts` (`video_id`).
3. **Lọc ngôn ngữ 2 tầng (tránh xóa oan bình luận ngắn):**
   * Giữ các bình luận thuộc video có `vid_language == "vi"` (hoặc `cmt_language == "vi"`).
   * Chỉ áp dụng `langdetect` với các bình luận dài **`>= 6` từ** (`langdetect_min_words: 6`); giữ lại các bình luận ngắn `< 6` từ nếu có ký tự dấu tiếng Việt hoặc khớp từ điển teencode Việt.
4. **Lọc bình luận rác:** Loại bỏ dòng có `cmt_text` là `null`/rỗng, chỉ chứa `@USER` / dấu câu, hoặc có `comment_word_count < min_word_count` (mặc định `2`, trừ khi chứa emoji cảm xúc).
5. **Xử lý Missing & Outliers:**
   * `fillna(0)` cho các cột đếm tương tác (`vid_*_count`, `cmt_*_count`).
   * **KHÔNG xóa outliers của lượt xem/tương tác** (video viral hàng triệu view là dữ liệu giá trị của KOL); chỉ tạo thêm cột biến đổi log (`log_vid_play_count = np.log1p(vid_play_count)`) để vẽ biểu đồ và tính tương quan không bị lệch thang đo.
6. **Xuất phễu làm sạch:** Ghi lại số dòng còn lại sau mỗi bước lọc vào `outputs/${dataset_version}/reports/cleaning_funnel.json`.

### 2.3. Đặc trưng phái sinh (Engineered Features)
| Tên cột | Công thức / Quy tắc | Mục đích |
| :--- | :--- | :--- |
| `vid_engagement_rate` | `(vid_like_count + vid_comment_count + vid_share_count) / max(vid_play_count, 1)` | Đo tỷ lệ tương tác thực của video |
| `log_vid_play_count` | `np.log1p(vid_play_count)` | Chuẩn hóa thang đo video viral cho EDA/tương quan |
| `vid_hashtag_count` | `len(vid_hashtags)` | Mật độ gắn thẻ của video |
| `vid_post_hour`, `vid_post_day` | Trích từ `vid_created_at` (chuyển sang `Asia/Ho_Chi_Minh`, UTC+7) | Phân tích khung giờ đăng |
| `vid_existtime_hrs` | `(vid_scrape_time - vid_created_at).total_seconds() / 3600` | Chuẩn hóa độ tuổi video |
| `cmt_is_reply` | `1` nếu `cmt_parent_id is not None` else `0` | Phân biệt bình luận gốc và phản hồi |
| `cmt_word_count` | Số từ trong `cleaned_text_visobert` | Phân tích độ dài & chọn `max_length` |

---

## 3. Quy trình Tiền xử lý Văn bản Tiếng Việt 10 bước (Chuẩn hóa riêng cho ViSoBERT vs. PhoBERT)
Tài nguyên bắt buộc từ `nmhongtram/tiktok-sentiment-analysis`: `data/resources/teencode4.txt` (443 cặp) và `data/resources/vietnamese-stopwords.txt` (1.942 từ). Danh sách `merge_phrases` đọc trực tiếp từ `configs/task_config.yaml`.

### 3.1. Nhánh chuẩn hóa cơ bản (Bước 1–8)
1. **Chuẩn hóa Unicode NFC:** `unicodedata.normalize("NFC", text)`
2. **Xóa URL:** `re.sub(r'https?://\S+|www\.\S+', ' ', text)`
3. **Ẩn danh `@mention`:** thay `@\w+` bằng token bảo vệ `@USER`
4. **Chuyển chữ thường:** `text.lower()` (giữ lại dạng chuẩn `@user`)
5. **Xử lý Emoji:** `emoji.demojize(text, delimiters=(" ", " "))` để giữ tín hiệu cảm xúc
6. **Khử ký tự kéo dài (De-elongation):** `re.sub(r'(.)\1{2,}', r'\1', text)` (vd: `ngonnnn` → `ngon`)
7. **Lọc ký tự đặc biệt thừa (chuẩn Unicode Python 3):** `re.sub(r"[^\w\s!?@]", " ", text)` — `\w` giữ trọn toàn bộ chữ cái có dấu tiếng Việt (`ă, â, đ, ê, ô, ơ, ư`), số, `_` và giữ nguyên dấu `@` của `@user`.
8. **Chuẩn hóa khoảng trắng & Teencode không gạch dưới:** thay teencode từ `teencode4.txt` (dạng khoảng trắng thường) → thu được **`cleaned_text_visobert`**.

### 3.2. Nhánh tách từ cho PhoBERT & EDA (Bước 9–10)
9. **Gộp cụm từ chuyên ngành (`merge_phrases`) & Tách từ tiếng Việt:** dùng `pyvi.ViTokenizer.tokenize()` (tạo dạng có `_` như `kem_chống_nắng`) + đối chiếu lại `teencode4.txt` dạng `_` → thu được **`cleaned_text_phobert`**.
10. **Lọc Stopwords:** xóa từ trong `vietnamese-stopwords.txt` (dạng `_`) từ `cleaned_text_phobert` → thu được **`cleaned_text_nostop`**.

### 3.3. Bảng tổng hợp 4 cột văn bản đầu ra
| Cột văn bản | Đặc điểm | Dùng cho bước nào? |
| :--- | :--- | :--- |
| `raw_text` | Bình luận gốc (chỉ thay `@username` → `@USER`) | Đối chiếu thủ công & prompt **LLM Labeling / ABSA (GĐ 4)** |
| `cleaned_text_visobert` | Đã làm sạch + thay teencode, **KHÔNG tách từ `_`**, giữ stopwords | Fine-tune **`uitnlp/visobert`** (SentencePiece) |
| `cleaned_text_phobert` | Đã tách từ `ViTokenizer` (**có dấu `_`**), giữ stopwords | Fine-tune **`vinai/phobert-base-v2`** & Baseline PhoBERT |
| `cleaned_text_nostop` | Đã tách từ + xóa stopwords | Riêng cho **EDA (WordCloud, CountVectorizer, POS Tagging)** |

---

## 4. Danh mục Biểu đồ EDA Chuẩn (Giai đoạn 3)
Tái sử dụng bộ trực quan hóa từ `nmhongtram/.../code/TikTok_sentiment.ipynb`, lưu toàn bộ hình ảnh vào `outputs/${dataset_version}/figures/`:
1. **Thống kê mô tả & Phễu làm sạch:** Bảng `describe()` cho các cột số (`vid_play_count`, `log_vid_play_count`, `vid_engagement_rate`, `cmt_word_count`) + biểu đồ tóm tắt `cleaning_funnel.json`.
2. **Phân tích Video & Thương mại:** Bar chart + Boxplot so sánh `vid_engagement_rate` giữa `vid_is_ad = True` vs `False`; Top 10 video tương tác cao nhất; Top 10 Hashtag phổ biến (`barh`).
3. **Phân tích Ngôn ngữ:** Histogram phân phối `cmt_word_count` (ghi chú phân vị P95 để chọn `max_length`); **6 biểu đồ WordCloud** (tổng thể, từ ghép ≥ 2 âm tiết, Danh từ / Động từ / Tính từ qua `ViPosTagger`) — **bắt buộc nạp font hỗ trợ tiếng Việt** (`Montserrat` hoặc `DejaVuSans`) để không lỗi dấu.
4. **Phân tích Nhãn (sau GĐ 4):** Biểu đồ phân bố lớp nhãn trên toàn tập và sau chia tập `Train/Val/Test` để định lượng mức độ mất cân bằng lớp.

---

## 5. Tiêu chí Nghiệm thu (Acceptance Criteria)
- [ ] File `data/processed/${dataset_version}/clean_dataset.parquet` không trùng `comment_id`, không có cột `_x`/`_y`, không có `null` ở `cleaned_text_visobert` và `cleaned_text_phobert`.
- [ ] Có file `outputs/${dataset_version}/reports/cleaning_funnel.json` ghi rõ số dòng trước và sau mỗi bước lọc.
- [ ] Kiểm tra ngẫu nhiên 20 mẫu: không còn URL rác, không còn `@username` thật, `cleaned_text_visobert` không bị dính `_` tách từ, `cleaned_text_phobert` tách từ đúng.
- [ ] Xuất đầy đủ hình ảnh EDA vào `outputs/${dataset_version}/figures/` không lỗi font tiếng Việt.
