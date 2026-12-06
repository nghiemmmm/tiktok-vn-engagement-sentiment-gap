# 01 — Spec Thu thập Dữ liệu & Chuyển đổi Âm thanh (Data Collection & ASR)

## 1. Mục tiêu
Thu thập dữ liệu công khai từ TikTok tiếng Việt gồm: **hồ sơ kênh (KOL/User)**, **metadata video**, **bình luận + phản hồi (replies)**, và **(tùy chọn) lời thoại video**, lưu dưới định dạng **JSONL (`.jsonl` — mỗi dòng 1 JSON object)** tại `data/raw/${dataset_version}/` để hỗ trợ ghi nối tiếp an toàn (**append-only**) và **tiếp tục lại (resume)** khi Google Colab ngắt kết nối.

---

## 2. Luồng Đầu vào theo Chế độ (`pilot` vs. `full`)
Đọc trực tiếp từ khối `collection` trong `configs/task_config.yaml`:

1. **Từ `seed_video_urls` (Khuyên dùng cho `mode: pilot`):**
   * Cào metadata từng video → trích xuất `author_username` → cào hồ sơ kênh KOL (`raw_kols.jsonl`) → cào bình luận (`raw_comments.jsonl`) → *(nếu `enable_asr: true`)* chạy ASR (`raw_transcripts.jsonl`).
2. **Từ `kol_usernames` (Khuyên dùng cho `mode: full`):**
   * Cào hồ sơ từng KOL → lấy tối đa `max_videos_per_kol` video gần nhất → cào bình luận từng video → *(nếu `enable_asr: true`)* chạy ASR.
3. **Từ `hashtags` (Mở rộng theo chủ đề):**
   * Tìm video theo hashtag → lọc trùng `video_id` → rút `author_username` để bổ sung `raw_kols.jsonl` → cào bình luận & ASR.

---

## 3. Công cụ, Luật Giới hạn & Adapter Chuẩn hóa

### 3.1. Chiến lược Chính & Dự phòng
* **Chính (Primary — Khuyên dùng trên Colab tránh chặn IP):** **Apify** (`apify-client` chạy `clockworks/tiktok-scraper` & `clockworks/tiktok-comments-scraper`, hoặc chế độ `apify_import` đọc file JSON xuất từ Apify và tự gắn `topic` theo tên file).
* **Dự phòng 1:** `AntoinePaix/tokscrape` (`src/tokscrape/client.py`, `comments.py`) — `curl_cffi` + Playwright `iter_comments(..., with_replies=True)`.
* **Dự phòng 2:** `chenty2333/TikTok-YouTube_CommentScraper` (`tiktok_comments_scraper.py` dùng `TikTokApi`, bật `headless=True` + `TIKTOK_MS_TOKEN`).
* **Kích hoạt Fallback:** Khi hết credit Apify hoặc khi crawler gặp lỗi 403/Captcha liên tiếp `> max_consecutive_errors` (mặc định `3`).

### 3.2. Luật Giới hạn Bình luận & Chống khóa IP (Rate Limiting)
* **Giới hạn 2 tầng (tránh 1 thread nuốt hết quota):**
  * Tối đa **`max_comments_per_video = 100`** bình luận/video (ưu tiên comment gốc theo thứ tự mặc định của TikTok).
  * Tối đa **`max_replies_per_comment = 5`** phản hồi cho mỗi bình luận gốc.
* **Nghỉ ngẫu nhiên (Anti-bot):** Nghỉ `random.uniform(1.5, 3.5)` giây giữa các lần gọi video/kênh.
* **Resume & Idempotency:** Trước khi cào, nạp tập `video_id` đã tồn tại trong `raw_videos.jsonl` và `raw_transcripts.jsonl` để **bỏ qua các video đã hoàn thành**, không cào trùng.

### 3.3. Bảng Ánh xạ Chuẩn hóa (Normalization Adapter)
Mọi nguồn dữ liệu (Chính & Dự phòng) bắt buộc đi qua lớp Adapter (`src/collect/adapters.py`) để quy về **1 schema duy nhất**:

| Trường chuẩn (Output) | `tokscrape` | `TikTokApi` (`chenty2333`) | `Apify` (`tiktok-sentiment`) |
| :--- | :--- | :--- | :--- |
| `video.id` | `id` | `id` | `id` |
| `video.url` | `url` | `webVideoUrl` / dựng từ `id` | `webVideoUrl` |
| `video.description` | `description` | `desc` | `text` |
| `video.is_ad` | `is_ad` | `isAd` | `isAd` |
| `video.play_count` | `play_count` | `stats.playCount` | `playCount` |
| `video.like_count` | `like_count` | `stats.diggCount` | `diggCount` |
| `video.language` | `language` | `textLanguage` | `textLanguage` |
| `comment.id` | `id` | `cid` / `id` | `cid` |
| `comment.video_id` | `video_id` | `aweme_id` | Trích từ `videoWebUrl` |
| `comment.like_count` | `like_count` | `digg_count` / `likes_count` | `diggCount` |
| `comment.parent_id` | `parent_id` | `reply_id` (`"0"` → `null`) | `replyCommentId` |

---

## 4. Quy trình ASR (`faster-whisper`) & Dọn Bộ nhớ tạm
Chỉ chạy khi `collection.enable_asr: true`:
1. **Bỏ qua có điều kiện (tối ưu thời gian Colab):**
   * Nếu `is_slideshow == true` → bỏ qua, ghi `asr_status = "slideshow_skipped"`, `full_transcript = ""`.
   * Nếu `duration > 180` giây (`asr_max_duration_sec`) → bỏ qua, ghi `asr_status = "duration_exceeded"`, `full_transcript = ""`.
2. **Tải & Tách audio vào tầng tạm (`LOCAL_TMP = /tmp/khdl_work/`):**
   * Tải video bằng `yt-dlp` → trích audio WAV **16kHz mono** (`pcm_s16le`) bằng `ffmpeg`.
3. **Chuyển giọng nói sang văn bản:**
   * **Chính:** `FasterWhisperTranscriber` (`faster-whisper`, `model_size="small"`, `vad_filter=True`, `language="vi"`). Nếu trả về 0 segment → ghi `asr_status = "no_speech"`.
   * **Dự phòng:** Hạ xuống `tiny`/`base` (`int8`) hoặc dùng Google `SpeechRecognition` (`vi-VN`) nếu Colab hết GPU T4.
4. **Dọn dẹp bắt buộc (`finally`):** Xóa ngay file `.mp4` và `.wav` trong `/tmp/khdl_work/` ngay sau khi xử lý xong từng video.

---

## 5. Quy chuẩn Đầu ra (Raw Data Contract — JSONL)
Lưu tại `data/raw/${dataset_version}/`, liên kết qua `author_username` và `video_id`.

### 5.1. `raw_kols.jsonl`
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `id` | `str` | ID tài khoản KOL |
| `username` | `str` | Khóa nối với `raw_videos.jsonl` |
| `kol_alias` | `str` | Mã ẩn danh cho báo cáo học thuật (vd: `KOL_01`) |
| `nickname` | `str` | Tên hiển thị |
| `verified` | `bool` | Tích xanh xác thực |
| `follower_count`, `heart_count`, `video_count` | `int` | Các chỉ số quy mô kênh |
| `region` | `str` | Mã quốc gia (ưu tiên `VN`) |
| `scrape_time` | `ISO-8601` | Thời điểm thu thập (UTC) |
| `source_crawler` | `str` | `tokscrape` \| `tiktokapi` \| `apify` |

### 5.2. `raw_videos.jsonl`
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `id` | `str` | Khóa chính (`video_id`) |
| `url` | `str` | URL công khai của video |
| `author_username` | `str` | Khóa ngoại nối `raw_kols.jsonl` |
| `description` | `str` | Caption gốc của video |
| `created_at`, `scrape_time` | `ISO-8601` | Thời điểm đăng & thời điểm cào (UTC) |
| `duration` | `int` | Thời lượng video (giây) |
| `is_slideshow` | `bool` | `true` nếu là bài ảnh trượt (bỏ qua ASR) |
| `language` | `str` | Ngôn ngữ caption (`vi`, `en`, ...) |
| `hashtags` | `list[str]` | Danh sách hashtag |
| `is_ad` | `bool` | Cờ video quảng cáo / thương mại |
| `play_count`, `like_count`, `comment_count`, `share_count`, `save_count` | `int` | Các chỉ số tương tác |
| `topic` | `str` | Chủ đề/ngành hàng video (tự gắn từ tên file ở `apify_import`, mặc định `"general"`) |
| `source_crawler` | `str` | `apify` \| `tokscrape` \| `tiktokapi` |

### 5.3. `raw_comments.jsonl`
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `id` | `str` | Khóa chính (`comment_id`) |
| `video_id` | `str` | Khóa ngoại nối `raw_videos.jsonl` |
| `text` | `str` | Nội dung bình luận gốc (chưa xử lý) |
| `created_at` | `ISO-8601` | Thời điểm bình luận (UTC) |
| `like_count`, `reply_count` | `int` | Lượt thích & số phản hồi |
| `language` | `str \| null` | Ngôn ngữ bình luận |
| `author_hash` | `str \| null` | `SHA-256(KHDL_HASH_SALT + author_id)`; gán `null` nếu `author_id` rỗng |
| `parent_id` | `str \| null` | `null` nếu là comment gốc, chứa `comment_id` cha nếu là reply |
| `source_crawler` | `str` | `tokscrape` \| `tiktokapi` \| `apify` |

### 5.4. `raw_transcripts.jsonl` *(Khi `enable_asr: true`)*
| Trường | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `video_id` | `str` | Khóa ngoại nối `raw_videos.jsonl` |
| `asr_status` | `str` | `ok` \| `no_speech` \| `slideshow_skipped` \| `duration_exceeded` \| `download_failed` \| `disabled` |
| `asr_model` | `str` | VD: `faster-whisper-small` hoặc `google_sr` |
| `language` | `str \| null` | Ngôn ngữ nhận dạng (`vi`) |
| `duration` | `float` | Thời lượng audio (giây) |
| `segments` | `list[dict]` | Danh sách `{"start": float, "end": float, "text": str}` |
| `full_transcript` | `str` | Văn bản ghép nối toàn bộ `segments` (rỗng nếu không có lời thoại) |

---

## 6. Colab Secrets bắt buộc & Tiêu chí Nghiệm thu
* **Colab Secrets cần cấu hình cho Notebook 01:**
  * `KHDL_HASH_SALT` *(bắt buộc)* — chuỗi muối cố định để băm `author_hash`.
  * `APIFY_API_TOKEN` *(bắt buộc khi `crawler_primary: apify`)* — token từ tài khoản Apify.
  * `TIKTOK_SESSIONID` / `TIKTOK_MS_TOKEN` *(tùy chọn)* — chỉ dùng khi chạy fallback `tokscrape` / `TikTokApi`.
* **Tiêu chí Nghiệm thu (Acceptance Criteria):**
  - [ ] 100% dòng trong các file `.jsonl` parse được bằng `json.loads()`, không hỏng định dạng.
  - [ ] Mọi `video_id` trong `raw_comments.jsonl` và `raw_transcripts.jsonl` đều tồn tại trong `raw_videos.jsonl`.
  - [ ] Không còn lưu `author_id` hay `author_username` thô của người bình luận trong `raw_comments.jsonl` (chỉ còn `author_hash`).
  - [ ] Thư mục `/tmp/khdl_work/` không còn tồn đọng file `.mp4` / `.wav` sau khi chạy xong.
  - [ ] Đạt số lượng mục tiêu theo `mode: pilot` (~100–200 bình luận) hoặc `mode: full` (3.000–5.000 bình luận).
