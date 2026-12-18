# Tài liệu Thiết kế: Ứng dụng Web Tìm kiếm & Sàng lọc Ảnh Pinterest theo Ảnh Mẫu (FastAPI + ReactJS)

## 1. Mục tiêu
Xây dựng ứng dụng web hoàn chỉnh dựa trên lõi xử lý hiện có của dự án `pinterest-galaxy-downloader`, cho phép người dùng thao tác trên giao diện ReactJS:
1. Nhập **từ khóa tìm kiếm** trên Pinterest (1 hoặc nhiều từ khóa).
2. Chọn **kích thước & tỷ lệ ảnh mong muốn** (chiều rộng/cao tối thiểu, tỷ lệ dọc/vuông/ngang/tùy chỉnh).
3. **Tải lên ảnh mẫu (Reference Images)** (1 hoặc nhiều ảnh).
4. Chọn **số lượng ảnh cần tải về**.
5. Theo dõi tiến trình xử lý theo thời gian thực; hệ thống tìm trên Pinterest, đối chiếu với ảnh mẫu bằng AI **SigLIP** (`google/siglip-base-patch16-384`), lọc độ nét & khử trùng lặp, hiển thị gallery kết quả và cho phép tải file `.zip`.

---

## 2. Đánh giá tái sử dụng code hiện có
Khoảng **85–90% logic lõi** đã có sẵn trong dự án, sẽ được tách vào `backend/core/`:

| Thành phần | Nguồn hiện tại trong repo | Việc cần làm khi tái sử dụng |
| :--- | :--- | :--- |
| Tìm kiếm Pinterest | `create_pinterest_session`, `search_vertical_pins` trong `download_pinterest_galaxy.py` & `download_pinterest_business_card.py` | Tổng quát hóa thành `search_pins(queries, max_candidates, min_ratio, max_ratio)` |
| Tải & lọc kích thước/tỷ lệ | `fetch_candidate_image` (`download_pinterest_galaxy.py`), `fetch` (`download_pinterest_business_card.py`) | Hỗ trợ truyền `min_width`, `min_height`, `min_ratio`, `max_ratio` từ API |
| Khử trùng lặp ảnh | `dhash` trong `download_pinterest_business_card.py` | Giữ nguyên, dùng để loại ảnh giống hệt/gần giống nhau |
| Chấm độ nét | `measure_sharpness` (OpenCV Laplacian) trong `download_pinterest_business_card.py` / `download_pinterest_peanuts_christmas.py` | Giữ nguyên, dùng làm điểm phụ hoặc ngưỡng lọc ảnh mờ |
| Đối chiếu ảnh mẫu (AI) | `score_with_siglip` (`download_pinterest_galaxy.py`), `Scorer` (`download_pinterest_business_card.py`) | Tách thành class `SigLIPMatcher` **nạp model 1 lần duy nhất** qua `lifespan` của FastAPI |

---

## 3. Kiến trúc & Công nghệ đề xuất

- **Backend:** **FastAPI** + Uvicorn
  - Nạp sẵn model `google/siglip-base-patch16-384` vào RAM/VRAM khi khởi động server (`lifespan`).
  - Chạy pipeline tìm kiếm & chấm điểm ở nền (`BackgroundTasks` hoặc `ThreadPoolExecutor`) để không làm treo API.
  - Phục vụ ảnh kết quả qua `StaticFiles` và đóng gói `.zip` để tải về.
- **Frontend:** **ReactJS** (khuyên dùng **Vite + TypeScript/JavaScript + TailwindCSS**)
  - Giao diện hiện đại, phản hồi nhanh, dễ mở rộng.
  - Hỗ trợ kéo-thả nhiều ảnh mẫu, xem trước thumbnail, thanh tiến trình (polling hoặc SSE) và gallery kết quả kèm thông số.
- **Giao tiếp Frontend ↔ Backend:** REST API (JSON + `multipart/form-data` khi upload ảnh mẫu), cập nhật tiến trình qua polling `GET /api/jobs/{job_id}` (mỗi 1–2 giây) hoặc Server-Sent Events (SSE).

---

## 4. Thiết kế API Backend (FastAPI)

### 4.1. Danh sách Endpoint chính
| Method | Endpoint | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Kiểm tra server sống, thiết bị đang chạy (`cuda`/`cpu`) và trạng thái model SigLIP |
| `POST` | `/api/jobs` | Tạo job tìm kiếm & lọc ảnh (`multipart/form-data`: từ khóa, kích thước, tỷ lệ, số lượng, danh sách file ảnh mẫu) -> trả về `job_id` |
| `GET` | `/api/jobs/{job_id}` | Lấy trạng thái job (`queued`, `searching`, `downloading`, `scoring`, `done`, `error`), % tiến trình, log ngắn và danh sách ảnh kết quả khi xong |
| `GET` | `/api/jobs/{job_id}/download` | Tải file `.zip` chứa top `N` ảnh đã chọn + `download_report.csv` |
| `GET` | `/outputs/{job_id}/{filename}` | Static URL để React hiển thị ảnh kết quả trực tiếp trên Gallery |

### 4.2. Payload tạo Job (`POST /api/jobs`)
- `queries`: Chuỗi JSON array hoặc text phân tách dòng (1 hoặc nhiều từ khóa tìm kiếm).
- `min_width` (int, mặc định `500`), `min_height` (int, mặc định `500`).
- `min_ratio` (float), `max_ratio` (float) — frontend có thể chọn nhanh theo preset (Dọc 9:16, Vuông 1:1, Ngang 16:9, Tất cả, Tùy chỉnh).
- `target_count` (int, mặc định `20`): Số lượng ảnh cần lấy.
- `max_candidates` (int, mặc định `150`): Số pin tối đa quét để lọc.
- `min_ref_similarity` (float, tùy chọn): Ngưỡng tương đồng tối thiểu với ảnh mẫu.
- `positive_prompt` / `negative_prompt` (string, tùy chọn): Mô tả phong cách bổ sung.
- `reference_images` (List[UploadFile]): 1 hoặc nhiều ảnh mẫu (`PNG`, `JPG`, `WEBP`).

---

## 5. Thiết kế Giao diện Frontend (ReactJS)

### 5.1. Khu vực Form cấu hình (Sidebar / Left Panel)
1. **Từ khóa tìm kiếm:** Textarea cho phép nhập 1 hoặc nhiều từ khóa (mỗi dòng 1 từ khóa).
2. **Kích thước & Tỷ lệ mong muốn:**
   - Preset tỷ lệ khung hình: `Tất cả`, `Dọc (9:16)`, `Vuông (1:1)`, `Ngang (16:9)`, `Tùy chỉnh`.
   - Ô nhập `Chiều rộng tối thiểu (px)` và `Chiều cao tối thiểu (px)`.
3. **Upload ảnh mẫu (Dropzone):**
   - Kéo-thả hoặc chọn nhiều ảnh từ máy, hiển thị lưới preview + nút xóa từng ảnh trước khi gửi.
4. **Số lượng ảnh cần tải (`target_count`):** Slider hoặc ô nhập số (`1–100`).
5. **Tùy chọn nâng cao (Collapsible):** `max_candidates`, `min_ref_similarity`, `positive_prompt`, `negative_prompt`.
6. **Nút hành động:** `Bắt đầu tìm & lọc` (disable khi job đang chạy).

### 5.2. Khu vực Kết quả (Main Panel)
- **Progress Bar & Step Indicator:** Hiển thị pha hiện tại (*Tìm Pinterest → Tải & lọc kích thước → Chấm điểm SigLIP → Đóng gói*).
- **Result Gallery:** Lưới ảnh hiển thị top `N` ảnh đạt chuẩn; mỗi thẻ ảnh hiển thị:
  - Ảnh preview (click để phóng to Lightbox).
  - Điểm tương đồng ảnh mẫu (`ref_sim`), kích thước (`WxH`), độ nét (`sharpness`).
- **Nút `Tải xuống tất cả (.zip)`:** Gọi `/api/jobs/{job_id}/download`.

---

## 6. Luồng xử lý Backend (Pipeline)

```text
[ReactJS Form: keywords, size/ratio, ref_images, N]
        │  POST /api/jobs (multipart/form-data)
        ▼
[FastAPI Endpoint]
  - Lưu ảnh mẫu tạm vào `data/jobs/<job_id>/refs/`
  - Tạo `job_id`, đưa pipeline vào ThreadPoolExecutor, trả `job_id` ngay lập tức
        │
        ▼
[1. Pinterest Search]
  - Gọi create_pinterest_session() + search_pins()
  - Cập nhật progress: "searching"
        │
        ▼
[2. Download & Pre-filter]
  - Tải song song ảnh ứng viên, lọc `width >= min_width`, `height >= min_height`, tỷ lệ khung hình
  - Khử trùng lặp bằng dhash()
  - Cập nhật progress: "downloading"
        │
        ▼
[3. AI Reference Matching (SigLIP Singleton)]
  - Tính embedding trung bình (chuẩn hóa L2) của các ảnh mẫu đã upload
  - Tính cosine similarity với từng ảnh ứng viên (`ref_sim`) + measure_sharpness()
  - Cập nhật progress: "scoring"
        │
        ▼
[4. Rank & Export]
  - Xếp hạng theo `total_score`, lấy top N ảnh
  - Lưu vào `data/outputs/<job_id>/` + `download_report.csv` + `results.zip`
  - Đánh dấu job `done` -> ReactJS nhận kết quả & render Gallery
```

---

## 7. Cấu trúc thư mục đề xuất

```text
pinterest-galaxy-downloader/
├── backend/
│   ├── main.py                      # Khởi tạo FastAPI, lifespan load SigLIP, CORS, routes
│   ├── schemas.py                   # Pydantic models cho JobStatus, ResultItem
│   ├── job_manager.py               # Quản lý trạng thái job trong RAM/dict & ThreadPoolExecutor
│   ├── core/
│   │   ├── __init__.py
│   │   ├── pinterest_client.py      # Tìm kiếm Pinterest & tải ảnh ứng viên
│   │   ├── image_filters.py         # Lọc kích thước, tỷ lệ, dhash, measure_sharpness
│   │   ├── siglip_matcher.py        # Singleton nạp SigLIP & đối chiếu ảnh mẫu
│   │   └── pipeline.py              # Điều phối luồng tìm -> lọc -> lưu -> zip
│   └── requirements.txt             # Thêm fastapi, uvicorn, python-multipart
├── frontend/
│   ├── package.json                 # React, Vite, TailwindCSS, axios (hoặc fetch), lucide-react
│   ├── index.html
│   └── src/
│       ├── App.tsx
│       ├── api/client.ts            # Gọi API FastAPI
│       └── components/
│           ├── SearchForm.tsx       # Nhập từ khóa, kích thước, tỷ lệ, số lượng
│           ├── ReferenceUpload.tsx  # Upload & preview ảnh mẫu
│           ├── JobProgress.tsx      # Thanh tiến trình
│           └── ResultGallery.tsx    # Lưới ảnh kết quả & nút tải ZIP
├── data/                            # Ảnh mẫu tạm & thư mục outputs theo job_id (gitignored)
└── docs/
    └── UI_APP_SPEC.md               # Tài liệu thiết kế này
```

---

## 8. Lưu ý kỹ thuật quan trọng khi code
1. **Không block Event Loop của FastAPI:** Các tác vụ `requests`, OpenCV và PyTorch inference đều là đồng bộ (CPU/GPU-bound), nên phải chạy trong `ThreadPoolExecutor` / `run_in_threadpool` để endpoint `GET /api/jobs/{job_id}` luôn phản hồi tức thì.
2. **Cache Model (Singleton):** Nạp `google/siglip-base-patch16-384` (~779 MB) 1 lần duy nhất trong `lifespan` của FastAPI và lưu vào `app.state.matcher` (không nạp lại theo từng request).
3. **Cấu hình CORS:** Bật `CORSMiddleware` trên FastAPI cho origin của Vite dev server (ví dụ `http://localhost:5173`) khi chạy local.
4. **Trường hợp không upload ảnh mẫu:** Nếu người dùng chỉ nhập từ khóa mà không gửi `reference_images`, pipeline fallback sang chấm điểm bằng text prompt từ chính từ khóa tìm kiếm + độ nét/độ phân giải.
5. **Dọn dẹp dữ liệu tạm:** Cần có cơ chế (hoặc nút/cron) xóa thư mục `data/jobs/` và `data/outputs/` cũ để tránh đầy ổ cứng.

---

## 9. Kế hoạch triển khai cho lần tới
1. **Bước 1 (Core):** Tách logic tìm kiếm, lọc ảnh và SigLIP từ `download_pinterest_galaxy.py` và `download_pinterest_business_card.py` vào `backend/core/`.
2. **Bước 2 (FastAPI):** Cài `fastapi`, `uvicorn[standard]`, `python-multipart`; viết `backend/main.py`, `job_manager.py`, test thử các endpoint bằng Swagger UI (`/docs`).
3. **Bước 3 (ReactJS):** Khởi tạo `frontend/` bằng `npm create vite@latest` (React + TailwindCSS), dựng form nhập liệu, upload ảnh mẫu, polling trạng thái và gallery kết quả.
4. **Bước 4 (Kiểm thử):** Chạy song song backend (`uvicorn backend.main:app --reload`) và frontend (`npm run dev`), kiểm thử với ảnh mẫu thực tế (9:16 và 1:1) và tinh chỉnh trọng số điểm.
