"""PBL6 100% From-Scratch Online LVC — Standalone FastAPI AI Microservice (REST + WebSocket).

Designed for clean separation between AI (this service) and FE/BE (teammate's services):
  - GET  /health                                  -> Service status & zero-pretrain verification
  - GET  /api/v1/models                           -> Available 100% From-Scratch models & benchmarks
  - POST /api/v1/analyze/clip                     -> Single short clip (.mp4/.mov/.npz) -> JSON action + boxes
  - POST /api/v1/analyze/video-chapters           -> Full video -> `scene_popup` + flexible ~15s `chapter_summary` JSON
  - POST /api/v1/sessions/{camera_id}             -> Create/reset stateful live stream session
  - POST /api/v1/sessions/{camera_id}/frame       -> Push 1 JPEG/PNG frame (multipart or base64 JSON) -> instant popup/chapter JSON
  - POST /api/v1/sessions/{camera_id}/flush       -> Finalize active chapter for camera
  - DELETE /api/v1/sessions/{camera_id}           -> Close session & release memory
  - WS   /ws/v1/stream/{camera_id}                -> Full-duplex real-time frame streaming & event push

Swagger OpenAPI docs available automatically at: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import asyncio
import base64
import os
import random
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict

from ai_engine import PACKAGE_ROOT, PBL6AIEngine, decode_image_bytes_to_bgr, letterbox_rgb_frame
from person_captioning import PersonHistory, summarize_observations, interval_caption


@lru_cache(maxsize=1)
def _demo_person_detector():
    from person_detection import CounterPersonDetector

    return CounterPersonDetector()


def _unletterbox_box(box: list[float], orig_w: int, orig_h: int, size: int = 224) -> list[float]:
    if orig_w <= 0 or orig_h <= 0 or len(box) != 4:
        return box
    scale = min(size / float(orig_w), size / float(orig_h))
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    x0 = float(np.clip((box[0] * size - pad_x) / max(1.0, nw), 0.0, 1.0))
    y0 = float(np.clip((box[1] * size - pad_y) / max(1.0, nh), 0.0, 1.0))
    x1 = float(np.clip((box[2] * size - pad_x) / max(1.0, nw), 0.0, 1.0))
    y1 = float(np.clip((box[3] * size - pad_y) / max(1.0, nh), 0.0, 1.0))
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _unletterbox_step(step: dict[str, Any], orig_w: int, orig_h: int) -> dict[str, Any]:
    out = dict(step)
    if out.get("motion_roi_box"):
        out["motion_roi_box"] = _unletterbox_box(out["motion_roi_box"], orig_w, orig_h)
    if isinstance(out.get("motion_roi_boxes_all"), list):
        out["motion_roi_boxes_all"] = [
            _unletterbox_box(bx, orig_w, orig_h) for bx in out["motion_roi_boxes_all"]
        ]
    if isinstance(out.get("explainability"), dict):
        exp = dict(out["explainability"])
        if exp.get("motion_roi_box"):
            exp["motion_roi_box"] = out.get("motion_roi_box", _unletterbox_box(exp["motion_roi_box"], orig_w, orig_h))
        if isinstance(exp.get("motion_roi_boxes_all"), list):
            exp["motion_roi_boxes_all"] = out.get(
                "motion_roi_boxes_all",
                [_unletterbox_box(bx, orig_w, orig_h) for bx in exp["motion_roi_boxes_all"]],
            )
        out["explainability"] = exp
    mp = out.get("multi_region")
    if isinstance(mp, dict) and mp.get("enabled"):
        mp2 = dict(mp)
        mp2["tracks"] = [
            {
                **tr,
                "box": _unletterbox_box(tr["box"], orig_w, orig_h),
                "traj_box": _unletterbox_box(tr["traj_box"], orig_w, orig_h),
            }
            for tr in mp.get("tracks", [])
        ]
        mp2["clusters"] = [
            {
                **cl,
                "raw_box": _unletterbox_box(cl["raw_box"], orig_w, orig_h),
                "crop_box": _unletterbox_box(cl["crop_box"], orig_w, orig_h),
            }
            for cl in mp.get("clusters", [])
        ]
        out["multi_region"] = mp2
    return out


def _discover_demo_videos() -> list[dict[str, Any]]:
    repo_root = PACKAGE_ROOT.parent
    # Built-in curated read-only demo sources (never modifies data/)
    roots: list[tuple[str, Path, int]] = [
        ("Sample", PACKAGE_ROOT / "samples", 20),
        ("Cafe", repo_root / "output" / "demo_trinhcaphe" / "raw" / "data-trinhcaphe", 6),
        ("Cafe-Public", repo_root / "data" / "cafe_public_pilot", 6),
        ("MEVA-CCTV", repo_root / "data" / "meva_open" / "videos", 8),
        ("IKEA-ASM", repo_root / "data" / "ikea_asm_source" / "videos", 6),
        ("MPII-Kitchen", repo_root / "data" / "mpii_cooking2", 4),
        ("Breakfast", repo_root / "data" / "breakfast_actions" / "videos" / "P05" / "cam01", 4),
    ]
    extra = os.environ.get("PBL6_VIDEO_DIRS", "")
    for part in extra.split(os.pathsep):
        part = part.strip()
        if part:
            p = Path(part)
            if p.exists():
                roots.append(("Custom", p, 20))
    seen: set[Path] = set()
    videos: list[dict[str, Any]] = []
    exts = {".mp4", ".mov", ".avi", ".mkv"}
    for tag, root, limit in roots:
        if not root.exists():
            continue
        added = 0
        for p in sorted(root.iterdir()):
            if added >= limit:
                break
            if p.is_file() and p.suffix.lower() in exts and p.stat().st_size > 150_000:
                rp = p.resolve()
                if rp in seen:
                    continue
                seen.add(rp)
                added += 1
                videos.append(
                    {
                        "id": f"vid_{len(videos) + 1:02d}",
                        "name": f"[{tag}] {p.name}" if tag != "Sample" else p.name,
                        "domain": tag,
                        "path": str(rp),
                        "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
                    }
                )
    return videos


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_key: str = "online_lvc_v2_purescratch"
    min_sec: float = 6.0
    target_sec: float = 15.0
    max_sec: float = 28.0
    step_sec: float = 1.5
    multi_region: bool = True


class FrameBase64Request(BaseModel):
    image_b64: str
    timestamp_sec: float | None = None
    force_infer: bool = False


def create_app(engine: PBL6AIEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="PBL6 Online Live Video Captioning AI Service (100% Pure-Scratch V2.5)",
        description=(
            "Microservice AI 100% Pure-PyTorch tự huấn luyện từ đầu (0% Pretrain): "
            "nhận diện hành động trực tuyến nhân quả với CausalLocalCorrelation2d, Motion-ROI Zoom, "
            "Window-16 StreamBoundary và Explainability (ROI box, boundary_prob, top_verbs/top_objects)."
        ),
        version="3.1.0",
    )

    # Open CORS so FE (React/Vue/Next.js) or BE can call directly during development/demo
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ai_engine = engine or PBL6AIEngine(
        default_model=os.environ.get("PBL6_DEFAULT_MODEL", "online_lvc_v2_purescratch"),
        device=os.environ.get("PBL6_DEVICE") or None,
    )
    app.state.engine = ai_engine

    @app.get("/health", tags=["System"])
    def health() -> dict[str, Any]:
        return ai_engine.health()

    @app.get("/api/v1/models", tags=["Models"])
    def list_models() -> dict[str, Any]:
        return {"zero_pretrain": True, "models": ai_engine.list_models()}

    @app.post("/api/v1/analyze/clip", tags=["Inference (Batch)"])
    async def analyze_clip(
        file: UploadFile = File(..., description="Short clip (.mp4, .mov, .avi, or 8-frame .npz)"),
        model_key: str = Query("online_lvc_v2_purescratch"),
        multi_region: bool = Query(True),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded file.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            if suffix == ".npz":
                with np.load(tmp_path, allow_pickle=False) as arc:
                    frames_rgb = arc["pixels"].copy()
            else:
                cap = cv2.VideoCapture(str(tmp_path))
                if not cap.isOpened():
                    raise HTTPException(status_code=400, detail="Could not decode video clip.")
                frames = []
                try:
                    while len(frames) < 64:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break
                        frames.append(letterbox_rgb_frame(frame_bgr, size=224))
                finally:
                    cap.release()
                if len(frames) < 2:
                    raise HTTPException(status_code=400, detail="Video clip has fewer than 2 decodable frames.")
                idx = np.linspace(0, len(frames) - 1, 8).round().astype(int)
                frames_rgb = np.stack([frames[i] for i in idx], axis=0)

            return ai_engine.analyze_clip(
                frames_rgb_u8=frames_rgb,
                model_key=model_key,
                multi_region=multi_region,
                reset_tracker=True,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/v1/analyze/video-chapters", tags=["Inference (Batch)"])
    async def analyze_video_chapters(
        file: UploadFile = File(..., description="Video file (.mp4, .mov, .avi)"),
        model_key: str = Query("online_lvc_v2_purescratch"),
        min_sec: float = Query(6.0, ge=2.0, le=30.0),
        target_sec: float = Query(15.0, ge=4.0, le=60.0),
        max_sec: float = Query(28.0, ge=6.0, le=120.0),
        step_sec: float = Query(1.5, ge=0.5, le=5.0),
        multi_region: bool = Query(True),
        max_duration_sec: float | None = Query(None, ge=3.0),
        include_timeline: bool = Query(True),
    ) -> dict[str, Any]:
        if not (min_sec <= target_sec <= max_sec):
            raise HTTPException(status_code=400, detail="Required: min_sec <= target_sec <= max_sec")
        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty uploaded video.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            res = ai_engine.analyze_video_chapters(
                video_path=tmp_path,
                model_key=model_key,
                min_sec=min_sec,
                target_sec=target_sec,
                max_sec=max_sec,
                step_sec=step_sec,
                multi_region=multi_region,
                max_duration_sec=max_duration_sec,
            )
            if not include_timeline:
                res["timeline"] = []
            return res
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/v1/sessions/{camera_id}", tags=["Live Camera Sessions"])
    def create_session(camera_id: str, body: SessionCreateRequest) -> dict[str, Any]:
        try:
            ai_engine.create_session(
                camera_id=camera_id,
                model_key=body.model_key,
                min_sec=body.min_sec,
                target_sec=body.target_sec,
                max_sec=body.max_sec,
                step_sec=body.step_sec,
                multi_region=body.multi_region,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "created", "camera_id": camera_id, "config": body.model_dump()}

    @app.post("/api/v1/sessions/{camera_id}/frame", tags=["Live Camera Sessions"])
    async def push_session_frame_file(
        camera_id: str,
        file: UploadFile = File(..., description="Single JPEG/PNG camera frame"),
        timestamp_sec: float | None = Query(None),
        force_infer: bool = Query(False),
    ) -> dict[str, Any]:
        sess = ai_engine.get_or_create_session(camera_id)
        raw = await file.read()
        try:
            frame_bgr = decode_image_bytes_to_bgr(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return sess.push_frame(frame_bgr, timestamp_sec=timestamp_sec, force_infer=force_infer)

    @app.post("/api/v1/sessions/{camera_id}/frame-b64", tags=["Live Camera Sessions"])
    def push_session_frame_b64(camera_id: str, body: FrameBase64Request) -> dict[str, Any]:
        sess = ai_engine.get_or_create_session(camera_id)
        b64 = body.image_b64.split(",")[-1]
        try:
            frame_bgr = decode_image_bytes_to_bgr(base64.b64decode(b64))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        return sess.push_frame(frame_bgr, timestamp_sec=body.timestamp_sec, force_infer=body.force_infer)

    @app.post("/api/v1/sessions/{camera_id}/flush", tags=["Live Camera Sessions"])
    def flush_session(camera_id: str) -> dict[str, Any]:
        sess = ai_engine.get_or_create_session(camera_id)
        return sess.flush()

    @app.delete("/api/v1/sessions/{camera_id}", tags=["Live Camera Sessions"])
    def delete_session(camera_id: str) -> dict[str, Any]:
        flushed = ai_engine.close_session(camera_id)
        return {"status": "closed", "camera_id": camera_id, "final": flushed}

    @app.websocket("/ws/v1/stream/{camera_id}")
    async def ws_live_stream(
        websocket: WebSocket,
        camera_id: str,
        model_key: str | None = None,
        min_sec: float = 6.0,
        target_sec: float = 15.0,
        max_sec: float = 28.0,
        step_sec: float = 1.5,
        multi_region: bool = True,
    ) -> None:
        """Full-duplex real-time WebSocket stream.

        Client sends EITHER:
          - Raw JPEG/PNG binary frame bytes, OR
          - JSON text: `{"type": "frame", "image_b64": "...", "t_sec": 3.0}` / `{"type": "flush"}`
        Server pushes JSON events immediately whenever inference triggers:
          - `{"type": "micro_update", "camera_id": ..., "data": ...}`
          - `{"type": "scene_popup", "camera_id": ..., "data": ...}`
          - `{"type": "chapter_summary", "camera_id": ..., "data": ...}`
        """
        await websocket.accept()
        resolved_model_key = model_key or ai_engine.default_model
        sess = ai_engine.create_session(
            camera_id=camera_id,
            model_key=resolved_model_key,
            min_sec=min_sec,
            target_sec=target_sec,
            max_sec=max_sec,
            step_sec=step_sec,
            multi_region=multi_region,
        )
        await websocket.send_json(
            {
                "type": "ready",
                "camera_id": camera_id,
                "model_key": resolved_model_key,
                "zero_pretrain": True,
                "chapter_config": {"min_sec": min_sec, "target_sec": target_sec, "max_sec": max_sec, "step_sec": step_sec},
            }
        )
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                frame_bgr = None
                t_sec = None
                force_infer = False

                if msg.get("bytes") is not None:
                    frame_bgr = decode_image_bytes_to_bgr(msg["bytes"])
                elif msg.get("text") is not None:
                    import json

                    payload = json.loads(msg["text"])
                    mtype = payload.get("type", "frame")
                    if mtype == "flush":
                        fl = sess.flush()
                        if fl["chapter_summary"] is not None:
                            await websocket.send_json(
                                {"type": "chapter_summary", "camera_id": camera_id, "data": fl["chapter_summary"]}
                            )
                        await websocket.send_json({"type": "flushed", "camera_id": camera_id, "total_chapters": fl["total_chapters"]})
                        continue
                    b64 = str(payload.get("image_b64", "")).split(",")[-1]
                    frame_bgr = decode_image_bytes_to_bgr(base64.b64decode(b64))
                    t_sec = payload.get("t_sec")
                    force_infer = bool(payload.get("force_infer", False))

                if frame_bgr is None:
                    continue

                out = sess.push_frame(frame_bgr, timestamp_sec=t_sec, force_infer=force_infer)
                if out["inferred"]:
                    if out["chapter_summary"] is not None:
                        await websocket.send_json(
                            {"type": "chapter_summary", "camera_id": camera_id, "data": out["chapter_summary"]}
                        )
                    if out["scene_popup"] is not None:
                        await websocket.send_json(
                            {"type": "scene_popup", "camera_id": camera_id, "data": out["scene_popup"]}
                        )
                    await websocket.send_json(
                        {
                            "type": "micro_update",
                            "camera_id": camera_id,
                            "data": out["micro_step"],
                            "active_chapter": out["active_chapter"],
                        }
                    )
        except WebSocketDisconnect:
            pass
        finally:
            ai_engine.close_session(camera_id)

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/demo")

    @app.get("/demo", response_class=HTMLResponse, tags=["Live Demo Playground"])
    def live_demo_page() -> HTMLResponse:
        html_path = PACKAGE_ROOT / "live_demo.html"
        if not html_path.exists():
            return HTMLResponse("<h3>live_demo.html not found</h3>", status_code=404)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/v1/demo/videos", tags=["Live Demo Playground"])
    def list_demo_videos() -> dict[str, Any]:
        vids = _discover_demo_videos()
        return {"videos": [{k: v for k, v in item.items() if k != "path"} for item in vids]}

    person_detector_load_lock = asyncio.Lock()

    @app.websocket("/ws/v1/demo-live")
    async def ws_demo_live(
        websocket: WebSocket,
        video_id: str = "random",
        model_key: str | None = None,
        min_sec: float = 6.0,
        target_sec: float = 15.0,
        max_sec: float = 28.0,
        step_sec: float = 1.5,
        person_overlay: bool = False,
        replay_sec: float | None = Query(None, gt=0),
    ) -> None:
        """Stream a random or chosen real video live in real-time through the 100% Zero-Pretrain AI."""
        await websocket.accept()
        vids = _discover_demo_videos()
        if not vids:
            await websocket.send_json({"type": "error", "message": "No sample videos found."})
            await websocket.close()
            return

        person_detector = None
        person_tracker = None
        if person_overlay:
            try:
                from online_lvc.multiperson import OnlineHungarianTracker

                async with person_detector_load_lock:
                    person_detector = await asyncio.to_thread(_demo_person_detector)
                person_tracker = OnlineHungarianTracker(iou_thresh=0.15, max_center_dist=0.08, max_age=2)
            except (ImportError, OSError, RuntimeError) as exc:
                await websocket.send_json({"type": "error", "message": f"Person detector: {exc}"})
                await websocket.close()
                return

        if video_id == "random":
            chosen = random.choice(vids)
        else:
            chosen = next((v for v in vids if v["id"] == video_id), random.choice(vids))

        vpath = Path(chosen["path"])
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            await websocket.send_json({"type": "error", "message": f"Cannot open video {vpath.name}"})
            await websocket.close()
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 15.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 854)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_est = round(n_frames / fps, 1) if n_frames > 0 else 60.0

        preview_fps = min(6.0 if person_overlay else 15.0, fps)
        disp_stride = max(1, int(round(fps / preview_fps)))
        ai_stride = max(1, int(round(fps / 5.5)))  # ~5.5 fps into 8-frame causal buffer -> 1 step / 1.5s
        scale = min(854.0 / max(1, orig_w), 480.0 / max(1, orig_h), 1.0)
        preview_w = max(2, int(round(orig_w * scale)))
        preview_h = max(2, int(round(orig_h * scale)))
        history = PersonHistory(chosen["name"])
        observations = []
        chapter_start = 0.

        cam_id = f"demo_{chosen['id']}_{int(time.time())}"
        resolved_model_key = model_key or ai_engine.default_model
        sess = ai_engine.create_session(
            camera_id=cam_id,
            model_key=resolved_model_key,
            min_sec=min_sec,
            target_sec=target_sec,
            max_sec=max_sec,
            step_sec=step_sec,
            multi_region=True,
        )

        await websocket.send_json(
            {
                "type": "meta",
                "video_id": chosen["id"],
                "video_name": chosen["name"],
                "resolution": f"{orig_w}x{orig_h}",
                "fps": round(fps, 1),
                "duration_sec": dur_est,
                "model_key": resolved_model_key,
                "zero_pretrain": True,
                "caption_external_pretrained_weights": False,
                "person_overlay_detector": "YOLO11s_COCO_counter_view" if person_overlay else None,
            }
        )

        fi = 0
        t_wall0 = time.monotonic()
        try:
            while True:
                if replay_sec is not None and fi / fps >= replay_sec:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                t_sec = fi / fps

                # Real-time pacing so user watches smooth live surveillance motion
                sleep_s = t_sec - (time.monotonic() - t_wall0)
                if sleep_s > 0.004:
                    await asyncio.sleep(min(sleep_s, 0.25))

                ai_sample = fi % ai_stride == 0
                display_frame = fi % disp_stride == 0
                small = None
                if person_detector is not None and (ai_sample or display_frame):
                    small = cv2.resize(
                        frame_bgr, (preview_w, preview_h), interpolation=cv2.INTER_AREA
                    )

                inferred = False
                if ai_sample:
                    step_res = await asyncio.to_thread(sess.push_frame, frame_bgr, t_sec)
                    inferred = step_res["inferred"]
                    if inferred:
                        if step_res["chapter_summary"] is not None:
                            chapter_summary = step_res["chapter_summary"]
                            if person_overlay:
                                chapter_summary = summarize_observations(chapter_summary, observations)
                            chapter_start = chapter_summary["evidence_end_sec"]
                            observations = [r for r in observations if r["observed_sec"] >= chapter_start]
                            await websocket.send_json(
                                {"type": "chapter_summary", "data": chapter_summary}
                            )
                        if step_res["scene_popup"] is not None:
                            await websocket.send_json(
                                {"type": "scene_popup", "data": step_res["scene_popup"]}
                            )
                        unbox_step = _unletterbox_step(step_res["micro_step"], orig_w, orig_h)
                        await websocket.send_json(
                            {
                                "type": "micro_update",
                                "data": unbox_step,
                                "active_chapter": step_res["active_chapter"],
                            }
                        )

                if inferred or display_frame:
                    if small is None:
                        small = cv2.resize(
                            frame_bgr, (preview_w, preview_h), interpolation=cv2.INTER_AREA
                        )
                    ok_j, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 74])
                    if ok_j:
                        preview = {
                            "type": "frame",
                            "t_sec": round(t_sec, 2),
                            "duration_sec": dur_est,
                            "video_name": chosen["name"],
                            "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
                        }
                        if person_detector is not None and person_tracker is not None:
                            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            detections = await asyncio.to_thread(person_detector.detect_frames, rgb[None], chosen["name"])
                            tracks = person_tracker.update(detections[0])
                            people = [
                                {
                                    "person_id": int(track.track_id),
                                    "box": [round(float(value), 4) for value in track.box],
                                    "score": round(float(track.score), 3),
                                    "occluded": track.misses > 0,
                                }
                                for track in tracks
                                if track.misses <= 1 and track.hits >= 2
                            ]
                            visible_people = [p for p in people if not p["occluded"]]
                            history.update(rgb, visible_people, t_sec, retain_missing=True)
                            for person in people:
                                if person["occluded"]:
                                    person["caption"] = "Temporarily occluded."
                                    continue
                                row = history.describe(person["person_id"], chapter_start)
                                person.update(row)
                                observations.append(row)
                            if inferred:
                                for offset in range(0, len(visible_people), 6):
                                    batch = visible_people[offset:offset+6]
                                    captioned = await asyncio.to_thread(
                                        ai_engine.caption_person_clips,
                                        np.stack([history.clip(p["person_id"], ai_engine.cfg.frames_per_segment, since=chapter_start) for p in batch]),
                                        batch, model_key,
                                    )
                                    for person, prediction in zip(batch, captioned):
                                        person["raw_model_caption"] = prediction["raw_model_caption"]
                                        person["caption_active_prob"] = prediction["caption_active_prob"]
                            preview["persons"] = people
                            preview["person_boxes"] = [person["box"] for person in people]
                            preview["group_caption"] = interval_caption(r for r in observations if r["start_sec"] >= chapter_start)
                            preview["group_start_sec"] = chapter_start
                        await websocket.send_json(preview)
                fi += 1

            fl = sess.flush(end_sec=min(fi / fps, replay_sec) if replay_sec else fi / fps)
            if fl["chapter_summary"] is not None:
                chapter_summary = fl["chapter_summary"]
                if person_overlay:
                    chapter_summary = summarize_observations(chapter_summary, observations)
                await websocket.send_json({"type": "chapter_summary", "data": chapter_summary})
            await websocket.send_json({"type": "done", "total_chapters": fl["total_chapters"]})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            cap.release()
            ai_engine.close_session(cam_id)

    return app


app = create_app()
