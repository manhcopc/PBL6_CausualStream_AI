# GÓI BÀN GIAO AI — PBL6 ONLINE LIVE VIDEO CAPTIONING (100% FROM-SCRATCH / ZERO-PRETRAIN)

> **Phạm vi bàn giao:** Toàn bộ phần **AI Microservice & Python SDK** (độc lập 100% với Frontend/Backend).
> **Cam kết học thuật:** **0% Pretrained Weights** — không dùng ImageNet, không Kinetics-400, không COCO YOLO/FasterRCNN, không CLIP/GPT-2/VLM bên thứ 3. Toàn bộ mô hình nơ-ron (`weights=None`), bộ phát hiện/theo dõi vùng chuyển động (`EMA Background + Hungarian Tracker`) và bộ tóm tắt cảnh linh động ~15s (`OnlineEventChapterizer`) đều **tự xây dựng, tự huấn luyện từ khởi tạo ngẫu nhiên**, chạy **100% offline** trên cả **NVIDIA GPU** lẫn **CPU**.

---

## 1. Kiến trúc Tích hợp Tổng thể (AI ↔ BE ↔ FE)

```mermaid
flowchart LR
    CAM["Camera RTSP / Video Upload / Webcam"] --> BE["Backend (Node.js / Java / Python)\nAuth, DB, Quản lý Camera, Lưu Video"]
    BE -->|"REST API hoặc WebSocket\n(JPEG Frame / File MP4)"| AI["AI Microservice (Gói này)\nFastAPI Port 8000\n100% From-Scratch"]
    AI -->|"JSON Realtime:\n1. micro_update (box + hành động)\n2. scene_popup (báo cảnh mới)\n3. chapter_summary (tiêu đề ~15s)"| BE
    BE -->|"Socket.IO / WS + Lưu DB"| FE["Frontend (React / Next.js / Vue)\nPopup Toast + Timeline Chương + Overlay Box"]
    FE -.->|"Tùy chọn Dev/Demo:\nGọi thẳng WS/REST AI"| AI
```

### Luồng nghiệp vụ "Popup Cảnh → Tóm tắt Tiêu đề Linh động (~15s)"
1. **Ngay khi có cảnh mới (`scene_popup`)**: AI lập tức bắn JSON thông báo (`headline_vi`, `t_sec`, `active_regions`, `initial_action`) → **FE bật Popup Toast ngay tức thì** (độ trễ `< 30 ms` trên GPU).
2. **Trong lúc cảnh đang diễn ra (`micro_update` mỗi 1.5s)**: AI cập nhật hành động hiện tại, xác suất 6 lớp, tọa độ `motion_roi_box` và danh sách vùng chuyển động `tracks`/`clusters` (dạng chuẩn hóa `[x0, y0, x1, y1] ∈ [0, 1]`) + tiến độ `active_chapter.elapsed_sec`.
3. **Đóng cảnh & Tóm tắt tiêu đề linh động (`chapter_summary`)** theo nguyên tắc cửa sổ động **`min_sec=6s` — `target_sec=15s` — `max_sec=28s`**:
   - **Ngắn hơn 15s (`6s–14s`)**: Tự động đóng sớm & xuất tiêu đề ngay nếu hết chuyển động liên tục `≥ 4.2s` hoặc hành động/số vùng chuyển động thay đổi đột ngột.
   - **Quanh 15s (`~15s`)**: Chốt cảnh gọn gàng nếu chuyển nhịp hành động nhẹ.
   - **Dài hơn 15s (`16s–28s`)**: Nếu cùng một hành động vẫn tiếp diễn đồng nhất, AI tự kéo dài cho tới điểm ngắt tự nhiên hoặc chạm trần `max_sec=28s` để không cắt ngang giữa chừng một sự kiện!

---

## 2. Cấu trúc Thư mục Gói Bàn Giao (`pbl6_ai_package/`)

```text
pbl6_ai_package/
├── README_INTEGRATION_VI.md     # Tài liệu này (Cài đặt, API, Code mẫu BE/FE, So sánh)
├── requirements.txt             # Thư viện tối giản (KHÔNG transformers, KHÔNG HuggingFace)
├── Dockerfile                   # Dành cho BE nếu muốn chạy bằng Docker
├── run_server.py                # Chạy nhanh AI server bằng 1 lệnh
├── ai_server.py                 # FastAPI Microservice (REST + Stateful Push + WebSocket + /docs)
├── ai_engine.py                 # Python SDK thuần (BE Python có thể import thẳng không qua HTTP)
├── test_client.py               # Script kiểm thử tự động 5/5 thành phần (SDK, REST, Push, WS)
├── ai_core/                     # Thư viện lõi 100% Zero-Pretrain
│   ├── config.py                # Cấu hình LVCConfig + 6 nhãn hành động + nhãn Tiếng Việt
│   ├── vocab.py                 # Vocabulary giải mã caption
│   ├── metrics.py               # Bộ đo BLEU/ROUGE/METEOR/CIDEr & Online LiveScore (LS/wLS)
│   ├── models.py                # OnlineLVCModel (arXiv:2406.14206v2): Causal TSM, 4x4 Motion-ROI,
│   │                            # Multi-Scale Pyramid, OnlineTokenMemory, Deformable Transformer
│   ├── scratch_zoo.py           # 3 kiến trúc 100% tự train: OnlineLVC, TemporalAttn, S2VT
│   ├── tracker.py               # CausalMotionBlobDetector (EMA 0-pretrain) + Hungarian Tracker + Grouping
│   └── chapterizer.py           # OnlineEventChapterizer (Popup + Tóm tắt tiêu đề linh động ~15s)
├── weights/                     # 3 file trọng số đã lược optimizer (~170 MB tổng, 100% random-init)
│   ├── online_lvc_scratch.pt    # ~64 MB — Mô hình mặc định (đóng góp chính arXiv:2406.14206v2)
│   ├── temporal_attn_scratch.pt # ~55 MB — Mô hình trung gian (Bahdanau Attention + 4x4 Motion-ROI)
│   ├── s2vt_scratch.pt          # ~51 MB — Mô hình nhẹ & nhanh nhất (15.8 ms GPU)
│   ├── vocabulary.json          # Từ điển chuẩn hóa
│   └── MANIFEST.json            # Mã băm SHA-256 kiểm chứng toàn vẹn từng checkpoint
└── samples/                     # Dữ liệu mẫu có sẵn để BE/FE test ngay
    ├── sample_trinhcaphe_22s.mp4 # Video camera quán thực tế 22 giây (640x360)
    └── sample_action_8f.npz      # Clip 8 frame 224x224 test tức thì
```

---

## 3. Hướng dẫn Cài đặt & Chạy Nhanh (3 Bước)

Yêu cầu: **Python 3.10 – 3.12**. Có NVIDIA GPU (CUDA) thì chạy `15–27 ms/bước`; nếu máy BE/FE không có GPU, hệ thống **tự động chuyển sang CPU** mà không cần sửa code.

### Bước 1: Tạo môi trường & cài thư viện
**Windows (PowerShell):**
```powershell
cd pbl6_ai_package
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Nếu máy CÓ NVIDIA GPU (CUDA 12.4) — chạy dòng này trước:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Cài các thư viện còn lại (nếu máy chỉ có CPU thì chạy thẳng dòng này):
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
cd pbl6_ai_package
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy tự kiểm thử để chắc chắn AI hoạt động 100%
```bash
python test_client.py
```
Nếu thấy dòng `ALL 5/5 VERIFICATION SUITES PASSED — PACKAGE READY FOR BE/FE HANDOFF!` là mọi thứ đã sẵn sàng.

### Bước 3: Khởi động AI Microservice
```bash
# Chạy mặc định ở port 8000 (model mặc định: online_lvc_scratch)
python run_server.py --port 8000

# Hoặc chọn model nhẹ nhất cho máy CPU yếu:
python run_server.py --port 8000 --default-model s2vt_scratch --device cpu
```
- Mở trình duyệt tới **`http://127.0.0.1:8000/docs`** (Swagger UI tự động) để BE/FE bấm **Try it out** thử trực tiếp mọi API ngay lập tức!
- Hoặc chạy bằng Docker:
  ```bash
  docker build -t pbl6-ai-service .
  docker run -p 8000:8000 pbl6-ai-service
  ```

---

## 4. Tài liệu API & Hợp đồng JSON (API Contract)

### Danh sách Endpoint
| Method | Endpoint | Mục đích | Dành cho ai |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Kiểm tra server sống, thiết bị GPU/CPU, cờ `zero_pretrain: true` | BE Healthcheck |
| `GET` | `/api/v1/models` | Lấy danh sách 3 model From-Scratch & thông số benchmark | FE dropdown chọn model |
| `POST` | `/api/v1/analyze/clip` | Phân tích 1 clip ngắn (`.mp4/.mov/.npz`) → 1 kết quả hành động + box | Test nhanh / clip ngắn |
| `POST` | `/api/v1/analyze/video-chapters` | Upload video dài (`.mp4/.mov`) → trả toàn bộ **`events` (`scene_popup` + `chapter_summary`)** & `chapters` | BE xử lý video upload |
| `POST` | `/api/v1/sessions/{camera_id}` | Khởi tạo phiên theo dõi camera live (cấu hình `min_sec`, `target_sec`, `max_sec`) | BE quản lý RTSP |
| `POST` | `/api/v1/sessions/{camera_id}/frame` | Gửi 1 ảnh JPEG/PNG (multipart) của camera | BE Worker (HTTP) |
| `POST` | `/api/v1/sessions/{camera_id}/frame-b64` | Gửi 1 ảnh base64 JSON `{image_b64, timestamp_sec}` | BE Node.js / FE |
| `POST` | `/api/v1/sessions/{camera_id}/flush` | Đóng & tóm tắt chương cuối cùng khi tắt camera | BE Worker |
| `DELETE` | `/api/v1/sessions/{camera_id}` | Hủy phiên & giải phóng RAM | BE Worker |
| `WS` | `/ws/v1/stream/{camera_id}` | Luồng hai chiều real-time: gửi frame liên tục, nhận ngay `scene_popup`, `micro_update`, `chapter_summary` | **Khuyến nghị cho Live Stream** |

### Hợp đồng JSON chuẩn của 3 loại Sự kiện

#### 1) Sự kiện `scene_popup` (Bắn NGAY khi phát hiện cảnh mới → FE bật Toast Popup)
```json
{
  "event_type": "scene_popup",
  "chapter_id": 1,
  "t_sec": 1.5,
  "time_label": "00:02",
  "is_quiet": false,
  "active_regions": 2,
  "initial_action": "walking",
  "headline_vi": "Cảnh mới #1: Phát hiện 2 vùng chuyển động (di chuyển / đi lại)",
  "preview_en": "walking"
}
```

#### 2) Sự kiện `chapter_summary` (Bắn sau ~15s linh động [6s–28s] → BE lưu DB & FE cập nhật thẻ tiêu đề chương)
```json
{
  "event_type": "chapter_summary",
  "chapter_id": 1,
  "start_sec": 0.0,
  "end_sec": 15.0,
  "duration_sec": 15.0,
  "time_range": "00:00–00:15",
  "title_vi": "2–3 đối tượng chuyển động: tương tác gần, di chuyển / đi lại",
  "summary_en": "3 moving subjects with close interaction: moving / walking in scene",
  "primary_action": "walking",
  "dominant_actions": ["walking", "sitting"],
  "active_regions_min": 1,
  "active_regions_max": 3,
  "active_regions_avg": 2.1,
  "has_interaction": true,
  "is_quiet": false,
  "severity": "active",
  "close_reason": "Đủ khung chuẩn ~15s",
  "num_steps": 10
}
```

#### 3) Sự kiện `micro_update` (Mỗi 1.5s → FE vẽ khung bounding-box `[x0, y0, x1, y1]` chuẩn hóa `0..1` lên `<video>/<canvas>`)
```json
{
  "model_key": "online_lvc_scratch",
  "zero_pretrain": true,
  "action": "walking",
  "action_vi": "Đang đi bộ / di chuyển",
  "is_silence": false,
  "confidence": 0.782,
  "active_prob": 0.841,
  "silence_prob": 0.159,
  "closed_probs": [
    {"label": "walking", "label_vi": "Đang đi bộ / di chuyển", "prob": 0.512},
    {"label": "sitting", "label_vi": "Đang ngồi", "prob": 0.214}
  ],
  "motion_roi_box": [0.18, 0.22, 0.74, 0.88],
  "latency_ms": 26.4,
  "multi_region": {
    "enabled": true,
    "detector_backend": "causal_motion_blob_ema_zero_pretrain",
    "region_count": 2,
    "tracks": [
      {"track_id": 1, "box": [0.12, 0.30, 0.34, 0.78], "score": 0.81, "cluster_id": 1}
    ],
    "clusters": [
      {
        "cluster_id": 1,
        "member_ids": [1, 2],
        "raw_box": [0.12, 0.30, 0.52, 0.80],
        "is_interaction": true,
        "action": "walking",
        "action_vi": "Đang đi bộ / di chuyển"
      }
    ]
  }
}
```

> **Lưu ý tọa độ Box cho FE:** Tất cả `box`, `raw_box`, `motion_roi_box` đều là tọa độ tương đối `[x0, y0, x1, y1]` trong đoạn `[0.0, 1.0]`. Khi vẽ lên `<canvas>` kích thước `(W, H)`, chỉ cần nhân: `px = x0 * W`, `py = y0 * H`, `pw = (x1 - x0) * W`, `ph = (y1 - y0) * H`.

---

## 5. Code Mẫu Tích hợp (Copy-Paste cho BE & FE)

### 5.1. Backend Node.js (Express) — Gửi Video Upload sang AI & Lưu Chapters vào DB
```javascript
// npm install express multer axios form-data
const express = require("express");
const multer = require("multer");
const axios = require("axios");
const FormData = require("form-data");
const fs = require("fs");

const app = express();
const upload = multer({ dest: "uploads/" });
const AI_BASE_URL = process.env.AI_BASE_URL || "http://127.0.0.1:8000";

app.post("/api/videos/analyze", upload.single("video"), async (req, res) => {
  try {
    const form = new FormData();
    form.append("file", fs.createReadStream(req.file.path), req.file.originalname);

    const { model_key = "online_lvc_scratch", min_sec = 6, target_sec = 15, max_sec = 28 } = req.query;
    const aiRes = await axios.post(
      `${AI_BASE_URL}/api/v1/analyze/video-chapters?model_key=${model_key}&min_sec=${min_sec}&target_sec=${target_sec}&max_sec=${max_sec}`,
      form,
      { headers: form.getHeaders(), maxContentLength: Infinity, maxBodyLength: Infinity }
    );

    const { events, chapters, stats } = aiRes.data;
    // TODO (BE): Lưu `chapters` vào PostgreSQL / MongoDB để FE hiển thị lịch sử & tìm kiếm
    res.json({ ok: true, stats, chapters, events });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.response?.data || err.message });
  } finally {
    if (req.file) fs.unlink(req.file.path, () => {});
  }
});
```

### 5.2. Backend Python — Đọc Camera RTSP Live & Bắn Frame qua WebSocket AI
```python
# pip install opencv-python-headless websockets
import asyncio, base64, json, time, cv2, websockets

async def stream_rtsp_to_ai(camera_id: str, rtsp_url: str, ai_ws_url: str):
    uri = f"{ai_ws_url}/ws/v1/stream/{camera_id}?model_key=online_lvc_scratch&min_sec=6&target_sec=15&max_sec=28"
    cap = cv2.VideoCapture(rtsp_url)
    async with websockets.connect(uri) as ws:
        print("AI Ready:", await ws.recv())

        async def receiver():
            async for raw in ws:
                ev = json.loads(raw)
                if ev["type"] == "scene_popup":
                    print(f"[POPUP NGAY] {ev['data']['headline_vi']}")
                    # TODO (BE): Đẩy Socket.IO / SSE tới FE để bật Toast Popup
                elif ev["type"] == "chapter_summary":
                    ch = ev["data"]
                    print(f"[TÓM TẮT ~15s] {ch['time_range']} ({ch['duration_sec']}s): {ch['title_vi']}")
                    # TODO (BE): Lưu chương vào DB & đẩy FE cập nhật Timeline

        recv_task = asyncio.create_task(receiver())
        t0 = time.monotonic()
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                # Chỉ cần gửi ~5-6 frame/giây (nhẹ băng thông, đủ 8 frame mỗi 1.5s)
                small = cv2.resize(frame, (480, 270))
                _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
                await ws.send(json.dumps({"type": "frame", "image_b64": b64, "t_sec": round(time.monotonic() - t0, 2)}))
                await asyncio.sleep(0.18)
            await ws.send(json.dumps({"type": "flush"}))
        finally:
            cap.release()
            recv_task.cancel()
```

### 5.3. Backend Python — Nhúng Trực Tiếp AI SDK (Không Cần Chạy Server Phụ)
```python
from ai_engine import PBL6AIEngine

engine = PBL6AIEngine(default_model="online_lvc_scratch")
result = engine.analyze_video_chapters(
    "samples/sample_trinhcaphe_22s.mp4",
    min_sec=6.0, target_sec=15.0, max_sec=28.0, step_sec=1.5,
)
for ch in result["chapters"]:
    print(ch["time_range"], "|", ch["title_vi"], "|", ch["close_reason"])
```

### 5.4. Frontend React / Next.js (TypeScript) — WebSocket + Popup Toast + Timeline Chương
```tsx
import { useEffect, useRef, useState } from "react";

interface ScenePopup {
  chapter_id: number;
  time_label: string;
  headline_vi: string;
  is_quiet: boolean;
}

interface ChapterSummary {
  chapter_id: number;
  time_range: string;
  duration_sec: number;
  title_vi: string;
  summary_en: string;
  close_reason: string;
  severity: "quiet" | "active" | "crowd";
}

export function usePBL6LiveAI(cameraId: string, aiWsBase = "ws://127.0.0.1:8000") {
  const wsRef = useRef<WebSocket | null>(null);
  const [popup, setPopup] = useState<ScenePopup | null>(null);
  const [chapters, setChapters] = useState<ChapterSummary[]>([]);
  const [liveStep, setLiveStep] = useState<any>(null);

  useEffect(() => {
    const ws = new WebSocket(
      `${aiWsBase}/ws/v1/stream/${cameraId}?model_key=online_lvc_scratch&min_sec=6&target_sec=15&max_sec=28`
    );
    wsRef.current = ws;

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "scene_popup") {
        setPopup(msg.data); // Hiện Popup Toast góc màn hình ngay khi bắt đầu cảnh!
      } else if (msg.type === "chapter_summary") {
        setChapters((prev) => [msg.data, ...prev]); // Chèn thẻ Tiêu đề tóm tắt (~15s) vào Timeline!
      } else if (msg.type === "micro_update") {
        setLiveStep(msg); // Cập nhật Box overlay & hành động tức thời
      }
    };
    return () => ws.close();
  }, [cameraId, aiWsBase]);

  // Gọi hàm này ~5 lần/giây từ <canvas> chụp khung hình webcam/video:
  const sendCanvasFrame = (canvas: HTMLCanvasElement, tSec: number) => {
    if (wsRef.current?.readyState !== WebSocket.OPEN) return;
    const image_b64 = canvas.toDataURL("image/jpeg", 0.72);
    wsRef.current.send(JSON.stringify({ type: "frame", image_b64, t_sec: tSec }));
  };

  return { popup, chapters, liveStep, sendCanvasFrame };
}
```

---

## 6. BẢNG SO SÁNH TOÀN DIỆN (Hỗ trợ Quyết định Kỹ thuật & Bảo vệ PBL6)

### 6.1. So sánh 3 Mô hình 100% From-Scratch có sẵn trong gói (`weights/`)
Tất cả 3 mô hình đều khởi tạo ngẫu nhiên 100% (`weights=None`, `_initialization="random"`), huấn luyện đồng bộ 60 epoch trên Kaggle T4 (4,376 clip đa nguồn, đánh giá công bằng trên 48 Charades Val + 60 Unseen Real CCTV):

| Tiêu chí | `online_lvc_scratch` *(Mặc định)* | `temporal_attn_scratch` | `s2vt_scratch` |
| :--- | :--- | :--- | :--- |
| **Kiến trúc đóng góp** | Full `arXiv:2406.14206v2`: GroupNorm ResNet-18 + Causal TSM + 4×4 Motion-ROI + Multi-Scale Pyramid + **`OnlineTokenMemory`** + Deformable Transformer + Caption Consolidation | GroupNorm ResNet-18 + Causal TSM + 4×4 Motion-ROI + Temporal GRU + **Bahdanau Attention LSTM** | GroupNorm ResNet-18 + Causal Conv1D + **2-Layer S2VT LSTM** (Baseline) |
| **Số tham số / File `.pt`** | **16.7M** (~64 MB) | **14.2M** (~55 MB) | **13.3M** (~51 MB) |
| **Độ trễ GPU (RTX 4060 FP16)** | `26.5 ms` (~38 FPS) | `20.0 ms` (~50 FPS) | **`15.8 ms`** (~63 FPS) |
| **VRAM Peak** | `891 MiB` | `830 MiB` | **`799 MiB`** |
| **Charades Val Active (36)** | `10/36 (27.8%)` | `11/36 (30.6%)` | **`12/36 (33.3%)`** |
| **Unseen CCTV Active (36)** | `5/36 (13.9%)` | **`10/36 (27.8%)`** | **`10/36 (27.8%)`** |
| **Unseen CCTV Silence (24)** | **`10/24 (41.7%)`** *(tốt)* | `0/24 (0.0%)` *(cần Motion Guard)* | **`10/24 (41.7%)`** |
| **Online `wLS` (Charades)** | `0.182` | **`0.199`** | `0.195` |
| **Bộ nhớ dài hạn đa đoạn** | **Có** (`OnlineTokenMemory`) | Không | Không |
| **Khuyến nghị dùng khi nào?** | **Demo chính & bảo vệ PBL6** (kiến trúc chuẩn paper, giữ bộ nhớ dài hạn, cân bằng Silence Gate) | Khi muốn tăng độ nhạy nhận diện hành động trên camera rộng | Khi chạy trên **CPU yếu** hoặc chạy **song song 4–8 camera** cùng lúc |

> *Lưu ý:* Trong gói bàn giao này, cả 3 mô hình đều được bảo vệ thêm bởi **Pure-Physics Zero-Pretrain Motion Silence Guard** (tính biến thiên pixel `peak_gap` + bộ lọc EMA không dùng trọng số học), giúp triệt tiêu báo động giả trên các khung hình camera hoàn toàn đứng yên!

---

### 6.2. So sánh Gói 100% Tự Train (Bàn giao chính) vs Nhánh Pretrained / Hybrid vs Frozen VLM
Bảng đối chứng khoa học từ toàn bộ thực nghiệm PBL6 (Runs `015` → `019` vs `Qwen3-VL-2B`):

| Tiêu chí | **Gói Bàn giao: 100% From-Scratch (`015` + EMA Blob)** | Nhánh Pretrained Video (`017`: Swin3D-T + Motion-ROI) | Nhánh Full-Sentence Hybrid (`019`: CLIP-ViT + Multi-ROI + GPT2/LSTM) | Frozen VLM (`Qwen3-VL-2B-Instruct`) |
| :--- | :--- | :--- | :--- | :--- |
| **Pretrained Weights bên thứ 3** | **0% (Hoàn toàn tự train & tự thiết kế)** | Kinetics-400 (Swin3D-T) | CLIP-400M + DistilGPT-2 + COCO Detector | 2.13B tham số đóng băng |
| **Đóng góp học thuật của nhóm** | **Tối đa** — tự code & train từ đầu toàn bộ Encoder, Causal TSM, Motion-ROI, Memory, Decoder, Tracker, Chapterizer | Cao — đề xuất Dual-View Motion-ROI & cân bằng miền CCTV | Rất cao — Multi-Peak 2D-NMS ROI, Causal Transformer, InfoNCE | Chỉ đóng vai trò đối chuẩn (Zero-Shot Baseline) |
| **Đầu ra ngôn ngữ** | 6 hành động chuẩn hóa + Tiêu đề chương Việt/Anh linh động ~15s | 6 hành động chuẩn hóa + Silence Gate | Câu mô tả tiếng Anh đầy đủ (8–20 từ) + Silence Gate | Câu tiếng Anh dài (~16 từ) |
| **Độ chính xác / `wLS`** | Val `27.8–33.3%`, CCTV `27.8%`, `wLS=0.199` | Val `58.3%`, Closed `66.7%`, **`wLS=0.496`** | Charades `ROUGE-L=50%`, **`wLS=0.360`**, CCTV `wLS=0.266` | Action `wLS=0.355`; Sentence **`wLS=0.100`** |
| **Lọc nền tĩnh (Silence Spec.)** | `41.7%` (neural) + **Motion Guard vật lý** | `50.0%` Val / `37.5%` CCTV | **`50.0%` Val / `58.3%` CCTV** | **`0.0%`** (Sentence — báo động giả 100%!) |
| **Tốc độ xử lý (RTX 4060)** | **`15.8 – 26.5 ms`** *(Nhanh nhất!)* | `54.1 ms` | `61 – 77 ms` (+`26 ms` COCO detector) | `308 ms` (6-class) / **`1,694 ms`** (Sentence) |
| **VRAM Peak** | **`0.8 – 0.9 GB`** *(Nhẹ nhất, chạy được CPU)* | `1.25 GB` | `1.55 – 3.17 GB` | `4.16 GB` |
| **Dung lượng gói gửi BE/FE** | **`~170 MB`** (cả 3 model, chạy 100% offline) | `~125 MB` (+tải torchvision) | `~1.15 GB` (+tải CLIP/GPT-2) | `~4.4 GB` |
| **Tính dễ triển khai cho BE/FE** | **Rất cao** (0 tải mạng, 0 lỗi transformers/HF) | Cao | Trung bình (phụ thuộc phiên bản `transformers`) | Thấp (quá chậm để live stream) |

**Kết luận kiến trúc bàn giao:** Do phần AI được bàn giao có cùng **1 chuẩn JSON API duy nhất (`scene_popup`, `chapter_summary`, `micro_update`)**, BE & FE chỉ cần tích hợp **1 lần duy nhất** vào gói **100% From-Scratch** này. Khi bảo vệ hội đồng, nhóm vừa chạy sản phẩm thật 100% tự huấn luyện nhẹ/nhanh/offline, vừa có sẵn số liệu đối chứng khoa học với Pretrained (`017`/`019`) và VLM (`Qwen3-VL-2B`)!

---

### 6.3. So sánh Bộ Phát hiện Nhiều Vùng Không-Pretrain vs Pretrained Detector

| Tiêu chí | **`CausalMotionBlobDetector` (Trong gói này — 0 Pretrain)** | `FasterRCNN-MobileNetV3-320-FPN` (Pretrained COCO) | `SSDLite320-MobileNetV3` (Pretrained COCO) |
| :--- | :--- | :--- | :--- |
| **Trọng số Pretrained** | **0 tham số** (EMA Background + Frame-Diff + Morphology) | ~19M (COCO 80 lớp) | ~3.4M (COCO 80 lớp) |
| **Tốc độ / 8-frame window** | **`< 3 ms` (CPU thuần!)** | `26.2 ms` (GPU FP16) | `124.3 ms` (GPU FP16) |
| **Phát hiện người đứng im tuyệt đối** | Không (chỉ bắt đối tượng có chuyển động) | Có | Có |
| **Lọc nền tĩnh CCTV & vật đứng yên** | **Rất tốt** (tự bỏ qua bàn ghế, tường, ma-nơ-canh) | Dễ bắt cả khách ngồi im không có sự kiện | Dễ bắt cả vùng tĩnh |
| **Tính nhân quả trực tuyến** | **100% Causal** (chỉ dùng quá khứ `t-1 → t`) | Độc lập từng frame | Độc lập từng frame |

---

### 6.4. So sánh 3 Phương thức Tích hợp giữa AI ↔ BE/FE

| Tiêu chí | Cách 1: **REST Batch Upload** (`/analyze/video-chapters`) | Cách 2: **Stateful HTTP Frame Push** (`/sessions/{cam}/frame`) | Cách 3: **WebSocket Full-Duplex** (`/ws/v1/stream/{cam}`) *(Khuyến nghị Live)* |
| :--- | :--- | :--- | :--- |
| **Cơ chế** | BE upload 1 file `.mp4/.mov` → AI xử lý hết trả 1 JSON lớn | BE gửi từng ảnh JPEG qua HTTP POST mỗi `0.2s` | Giữ 1 kết nối TCP bền vững, gửi frame liên tục & AI tự đẩy event về ngay |
| **Độ trễ Popup** | Chờ hết video (không live) | Trung bình (`~40–80 ms` gồm overhead HTTP) | **Thấp nhất (`~20–35 ms`, tức thì)** |
| **Độ khó code BE/FE** | **Dễ nhất** (10 dòng `axios.post`) | Trung bình | Trung bình (dùng chuẩn `WebSocket` có sẵn ở mọi trình duyệt & Node/Python) |
| **Tải kết nối mạng** | 1 request lớn | Nhiều HTTP handshake nếu nhiều cam | Rất gọn (1 socket/camera) |
| **Dùng khi nào?** | Người dùng **upload video quay sẵn** để tạo mục lục chương ~15s | BE không muốn dùng WebSocket (chỉ thích REST thuần) | **Camera trực tiếp (RTSP / Webcam)** cần bật **Popup cảnh tức thì + Tóm tắt ~15s live** |

---

## 7. Xử lý Sự cố Thường gặp (FAQ cho BE/FE)

1. **Lỗi CORS khi FE React gọi trực tiếp AI ở `localhost:8000`:** Server đã bật sẵn `CORSMiddleware(allow_origins=["*"])`, gọi trực tiếp được ngay.
2. **Máy BE/FE không có card NVIDIA (chỉ có CPU):** Hoàn toàn chạy được! Khởi động với `--default-model s2vt_scratch --device cpu` và gửi `~4–5 frame/giây` qua WebSocket (AI chỉ suy luận mỗi `1.5s`, CPU xử lý dư sức).
3. **Muốn chỉnh khoảng thời gian tóm tắt khác 15s (ví dụ ~10s hoặc ~20s):** Không cần sửa code AI! BE/FE chỉ cần truyền query params `?min_sec=5&target_sec=10&max_sec=20` ngay trên URL REST hoặc WebSocket.
4. **Cần kiểm tra file trọng số có bị hỏng khi gửi qua Google Drive/Zalo không:** So sánh mã SHA-256 trong `weights/MANIFEST.json` hoặc chạy `python test_client.py`.
5. **Nâng cấp nóng sang Run 020 (`online_lvc_chapter_scratch`, 100% From-Scratch, Learned Event Boundary Head + Chapter Title Transformer Decoder):** Khi train xong Run 020 trên Kaggle T4, chỉ cần chạy `python -m scripts.sync_run020_to_package --run020-dir output/pbl6_chapter_scratch_020 --test-trinhcaphe` để chép `weights/online_lvc_chapter_scratch.pt` + `weights/chapter_vocabulary.json` vào gói này rồi đổi `--default-model online_lvc_chapter_scratch`. **Toàn bộ endpoint REST/WebSocket và hợp đồng JSON (`scene_popup`, `chapter_summary`, `micro_update`) giữ nguyên 100% — BE/FE không cần sửa bất kỳ dòng code nào.**
