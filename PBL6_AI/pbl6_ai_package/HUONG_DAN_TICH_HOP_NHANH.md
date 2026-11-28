# HƯỚNG DẪN NHANH: CÀI ĐẶT & TÍCH HỢP GÓI AI (PBL6 — Run 020 Wide v4)

> Gói này là **AI Microservice & Python SDK độc lập 100%**, chạy **hoàn toàn offline** (không cần API key, không tự tải model bên ngoài, **0% pretrained weights**). Tài liệu chi tiết đầy đủ xem thêm trong `README_INTEGRATION_VI.md`.

---

## 1. Cấu trúc gói sau khi giải nén (`pbl6_ai_package/`)

```text
pbl6_ai_package/
├── HUONG_DAN_TICH_HOP_NHANH.md   # File này (hướng dẫn chạy & tích hợp nhanh)
├── README_INTEGRATION_VI.md      # Tài liệu API đầy đủ + code mẫu BE/FE
├── requirements.txt              # Thư viện cần cài
├── Dockerfile                    # Nếu muốn chạy bằng Docker
├── run_server.py                 # 1 lệnh khởi động AI server (port 8000)
├── ai_server.py                  # FastAPI server (REST + WebSocket + /demo + /docs)
├── ai_engine.py                  # Python SDK (import trực tiếp nếu BE viết Python)
├── test_client.py                # Tự kiểm thử 5/5 thành phần
├── live_demo.html                # Giao diện test trực tiếp trên trình duyệt (/demo)
├── ai_core/                      # Mã nguồn 4 module AI (Tracker, Encoder, Boundary, Decoder)
├── weights/                      # Đã đóng gói sẵn trọng số (chỉ giải nén là chạy)
│   ├── online_lvc_chapter_scratch.pt  # [MẶC ĐỊNH - MỚI NHẤT v4] Sinh câu + cắt chương học sâu
│   ├── chapter_vocabulary.json        # Từ điển 14.406 từ của bản v4
│   ├── online_lvc_scratch.pt          # Model 6 lớp hành động chuẩn
│   ├── temporal_attn_scratch.pt       # Model trung gian
│   ├── s2vt_scratch.pt                # Model nhẹ nhất cho máy CPU yếu
│   ├── vocabulary.json
│   └── MANIFEST.json                  # SHA-256 & benchmark kiểm chứng
└── samples/                      # Video & clip mẫu test ngay
    ├── sample_trinhcaphe_22s.mp4
    └── sample_action_8f.npz
```

---

## 2. Cài đặt & Chạy thử trong 3 bước (5 phút)

Yêu cầu: **Python 3.10 – 3.12**. Có NVIDIA GPU sẽ tự chạy CUDA (`~20–80 ms/bước`); không có GPU sẽ **tự động chạy CPU** (không cần sửa code).

### Bước 1: Cài môi trường
**Windows (PowerShell):**
```powershell
cd pbl6_ai_package
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Nếu máy CÓ NVIDIA GPU (CUDA 12.4), chạy dòng này trước:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Cài toàn bộ thư viện (nếu máy chỉ có CPU thì chạy thẳng dòng này):
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
cd pbl6_ai_package
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Kiểm tra AI chạy ổn định
```bash
python test_client.py
```
Thấy dòng `ALL 5/5 VERIFICATION SUITES PASSED` là máy đã sẵn sàng 100%.

### Bước 3: Bật AI Server
```bash
# Chạy mặc định với model mới nhất (online_lvc_chapter_scratch — Run 020 Wide v4):
python run_server.py --port 8000

# Nếu máy CPU yếu muốn chạy siêu nhẹ:
python run_server.py --port 8000 --default-model s2vt_scratch --device cpu
```
Sau khi bật, mở trình duyệt:
- **Test giao diện trực tiếp:** `http://127.0.0.1:8000/demo`
- **Tài liệu API tương tác (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Healthcheck:** `http://127.0.0.1:8000/health`

*(Hoặc chạy bằng Docker: `docker build -t pbl6-ai . && docker run -p 8000:8000 pbl6-ai`)*

---

## 3. Cách tích hợp với Backend & Frontend

### Chọn model phù hợp qua tham số `model_key`
| `model_key` | Đặc điểm | Nên dùng khi |
| :--- | :--- | :--- |
| **`online_lvc_chapter_scratch`** *(mặc định)* | Bản **Run 020 Wide v4** mới nhất: sinh caption câu đầy đủ + phát hiện ranh giới cảnh học sâu (`BndF1@4s 0.68–0.69`, grounding ảnh thật/ảnh đen `100%`) | Demo chính, phân tích video upload & camera live trên GPU/CPU khá |
| `online_lvc_scratch` | Model 6 lớp hành động chuẩn (`~25 ms` GPU) | Cần tốc độ cao, nhãn ngắn gọn |
| `s2vt_scratch` | Nhẹ & nhanh nhất (`~15 ms` GPU) | Máy chỉ có CPU yếu |

### Cách A — Tích hợp qua REST API (phân tích video upload `.mp4` / `.mov`)
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/analyze/video-chapters?model_key=online_lvc_chapter_scratch&min_sec=6&target_sec=15&max_sec=28&step_sec=1.5" \
  -F "file=@samples/sample_trinhcaphe_22s.mp4"
```
JSON trả về gồm:
- `chapters`: danh sách các chương sự kiện (`chapter_id`, `time_range`, `start_sec`, `end_sec`, `title_vi`, `summary_en`, `close_reason`).
- `events`: chuỗi sự kiện theo thời gian (`scene_popup`, `micro_update`, `chapter_summary`).
- `stats`: độ trễ trung bình, số chương, tốc độ realtime.

### Cách B — Tích hợp Camera Live qua WebSocket (khuyên dùng cho realtime)
Kết nối tới:
```text
ws://127.0.0.1:8000/ws/v1/stream/{camera_id}?model_key=online_lvc_chapter_scratch&min_sec=6&target_sec=15&max_sec=28&step_sec=1.5
```
1. **Gửi từng frame ảnh JPEG dạng base64 (2–4 FPS là đủ):**
   ```json
   { "type": "frame", "image_b64": "<base64_jpeg>", "t_sec": 1.5 }
   ```
2. **Khi kết thúc stream, gửi lệnh đóng chương cuối:**
   ```json
   { "type": "flush" }
   ```
3. **3 loại JSON AI bắn ngược về cho BE/FE:**
   - `scene_popup`: bắn **ngay lập tức** khi phát hiện cảnh mới → FE bật Toast Popup (`headline_vi`, `t_sec`, `active_regions`).
   - `micro_update`: cập nhật định kỳ mỗi `1.5s` → chứa `caption`, `action_vi`, `is_silence`, `active_prob`, và tọa độ khung `motion_roi_box` / `multi_region.tracks` chuẩn hóa `[x0, y0, x1, y1] ∈ [0, 1]` để FE vẽ đè lên `<video>/<canvas>`.
   - `chapter_summary`: bắn khi chốt 1 chương (~6s–28s linh động) → BE lưu Database & FE thêm vào Timeline (`title_vi`, `summary_en`, `time_range`, `close_reason`).

### Cách C — Tích hợp trực tiếp bằng Python SDK (nếu BE viết Python)
```python
from ai_engine import PBL6AIEngine

engine = PBL6AIEngine(default_model="online_lvc_chapter_scratch")
result = engine.analyze_video_chapters(
    video_path="samples/sample_trinhcaphe_22s.mp4",
    model_key="online_lvc_chapter_scratch",
    min_sec=6.0,
    target_sec=15.0,
    max_sec=28.0,
    step_sec=1.5,
)
for ch in result["chapters"]:
    print(ch["time_range"], "|", ch["title_vi"], "|", ch["summary_en"])
```

---

## 4. Xử lý nhanh nếu gặp lỗi khi chạy trên máy khác
- **Lỗi `CORS` khi FE gọi thẳng AI từ port khác (`3000`/`5173`):** `ai_server.py` đã mở sẵn `CORSMiddleware` (`allow_origins=["*"]`), FE gọi trực tiếp được ngay.
- **Chậm trên máy không có GPU:** thêm `--device cpu` và cân nhắc dùng `step_sec=2.0` hoặc `--default-model s2vt_scratch` khi test CPU.
- **Thiếu `libGL.so.1` trên Linux:** gói đã dùng `opencv-python-headless` nên chạy sạch trên server/Docker không cần GUI.
