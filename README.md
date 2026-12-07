# Pinterest Theme & Sticker Downloader

Công cụ tìm kiếm và tải ảnh tự động từ Pinterest theo chủ đề/phong cách, kết hợp lọc tỷ lệ khung hình, chấm điểm tương đồng phong cách bằng mô hình AI cục bộ **SigLIP** (`google/siglip-base-patch16-384`) và kiểm tra độ nét/chi tiết bằng **OpenCV** (không cần API key).

## Các service hiện có

| Service | Script | Tỷ lệ | Mô tả | Thư mục đầu ra |
| --- | --- | --- | --- | --- |
| **Galaxy Wallpaper** | `download_pinterest_galaxy.py` | Dọc (9:16) | Hình nền vũ trụ, tinh vân, bầu trời sao sạch, ít chữ | `downloads/galaxy/` |
| **Flower Wallpaper** | `download_pinterest_flower.py` | Dọc (9:16) | Hình nền hoa pastel thẩm mỹ khớp `refs/flower/` | `downloads/flower_wallpaper/` |
| **Sky & Cloud** | `download_pinterest_sky_cloud.py` | Dọc (9:16) | Hình nền bầu trời pastel & mây bồng bềnh khớp `refs/sky_cloud/` | `downloads/sky_cloud/` |
| **Cartoon Wallpaper** | `download_pinterest_cartoon.py` | Dọc (9:16) | Hình nền hoạt hình kawaii khớp `refs/cartoon/` | `downloads/cartoon/` |
| **Chibi Avenger** | `download_pinterest_chibi_avenger.py` | Vuông (1:1) | Sticker chibi các nhân vật Marvel Avenger khớp `refs/chibi_avenger/` | `downloads/chibi_avenger/<character>/` |
| **Peanuts Christmas** | `download_pinterest_peanuts_christmas.py` | Vuông (1:1) | Sticker / minh họa Snoopy & Peanuts chủ đề Giáng Sinh – mùa đông nét cao khớp `refs/peanuts_christmas/` | `downloads/peanuts_christmas/` |

## Cài đặt

```bash
pip install -r requirements.txt
```

Yêu cầu Python 3.10+ (khuyến nghị có GPU CUDA để chấm điểm SigLIP nhanh hơn, vẫn chạy được trên CPU).

## Hướng dẫn sử dụng

### 1. Peanuts / Snoopy Christmas (Vuông 1:1, ảnh nét)

```bash
# Tải đúng 20 ảnh vuông sắc nét (mặc định >= 500px) khớp phong cách refs/peanuts_christmas/
python download_pinterest_peanuts_christmas.py

# Tùy chỉnh số lượng và kích thước tối thiểu
python download_pinterest_peanuts_christmas.py --count 20 --min-side 600
```

Kết quả được lưu tại `downloads/peanuts_christmas/peanuts_christmas_01..20.<ext>` kèm báo cáo điểm số `download_report.csv` (`ref_sim`, `style_margin`, `sharpness`, `res_score`, `total_score`).

### 2. Chibi Avenger Stickers (Vuông 1:1)

```bash
# Tải 20 ảnh/nhân vật cho toàn bộ danh sách
python download_pinterest_chibi_avenger.py

# Tải cho nhân vật cụ thể
python download_pinterest_chibi_avenger.py --characters iron_man thor --count 10

# Xem danh sách nhân vật hỗ trợ
python download_pinterest_chibi_avenger.py --list
```

### 3. Hình nền dọc (Galaxy / Flower / Sky Cloud / Cartoon)

```bash
python download_pinterest_galaxy.py
python download_pinterest_flower.py
python download_pinterest_sky_cloud.py
python download_pinterest_cartoon.py
```

## Cấu trúc thư mục

```text
pinterest-galaxy-downloader/
├── download_pinterest_galaxy.py
├── download_pinterest_flower.py
├── download_pinterest_sky_cloud.py
├── download_pinterest_cartoon.py
├── download_pinterest_chibi_avenger.py
├── download_pinterest_peanuts_christmas.py
├── refs/
│   ├── cartoon/
│   ├── chibi_avenger/
│   ├── flower/
│   ├── peanuts_christmas/
│   └── sky_cloud/
├── downloads/                  # Thư mục ảnh tải về & download_report.csv (gitignored)
├── requirements.txt
└── README.md
```
