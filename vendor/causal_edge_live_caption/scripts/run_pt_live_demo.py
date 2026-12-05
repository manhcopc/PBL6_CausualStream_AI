"""Interactive Live Demo Server for Direction A (C1 Scene Caption + R1/R2/R3/R4 Per-Person Live System).

Serves a real-time web UI on `http://127.0.0.1:8010` running directly on local RTX 4060:
  - Frozen Infra: D-FINE-M (Apache-2.0, person + COCO objects) + CausalByteTracker (0 AGPL) + CLIP ViT-L/14 (MIT)
  - Stage 1 C1 Scene Captioner: `output/pt_c1/main_s22/best.pt` + E8 `beam3+vocab+norepeat3` (1 fps full-frame, 4s emit)
  - Stage 2 R1/R2/R3/R4 Per-Person Heads: strictly causal batched inference (1 Hz, up to 8 active people)
  - Evidence-Grounded Renderer: `render_event_caption_template` (0 unsupported details, 0 demographics, `"unclear"` abstention)

  python -m scripts.run_pt_live_demo --port 8010
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from online_lvc_pt.c1_decoding import VocabConstraint, decode_beam, load_train_vocab
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import (
    CLARITY_LABELS,
    C1PersonCaptioner,
    C1PersonConfig,
    encode_coco_nearby_multihot,
)
from online_lvc_pt.c2_event_captioner import render_event_caption_template
from online_lvc_pt.infra.clip_encoder import preprocess_frames
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.live_pipeline import (
    LivePerPersonPipeline,
    _preprocess_crop_gpu,
    _sync_cuda,
    _TrackHistory,
)
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES
from online_lvc_pt.r3_attributes import (
    R3_CARRY_ATTRS,
    extract_upper_clothing_color_from_crop,
)
from online_lvc_pt.r4_state_model import EventTableRow
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "output/pt_stage3/demo_uploads"
_UPLOAD_FILE = File(...)


def discover_demo_videos() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(p: Path, group: str) -> None:
        if not p.is_file():
            return
        key = str(p.resolve())
        if key in seen:
            return
        seen.add(key)
        items.append({"id": f"{group}:{p.name}", "label": f"[{group}] {p.name}", "path": key})

    for p in sorted((ROOT / "data/media").glob("cafe_camera_*.mp4")):
        _add(p, "Cafe CCTV")
    for p in sorted((ROOT / "data/meva_open/videos").glob("*")):
        if p.suffix.lower() in (".mp4", ".avi"):
            _add(p, "MEVA 1080p")
    anet_dir = Path("D:/datasets/activitynet_val")
    if anet_dir.is_dir():
        for p in sorted(anet_dir.glob("*.mp4"))[:12]:
            _add(p, "ActivityNet Val")
    if UPLOAD_DIR.is_dir():
        for p in sorted(UPLOAD_DIR.glob("*")):
            if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
                _add(p, "Uploaded")
    return items


class LiveDemoEngine:
    """Thread-safe live streaming engine combining C1 scene captioning + R1/R2/R3/R4 per-person tracking."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.caption_device = "cpu" if device == "mps" else device
        print("[DEMO] Loading Direction A pipeline (D-FINE-M + CLIP-L/14 + R1/R2/R3/R4)...", flush=True)
        self.pipe = LivePerPersonPipeline(
            part_a_dir=ROOT / "output/pt_n1_part_a",
            n2_dir=ROOT / "output/pt_n2",
            n3_dir=ROOT / "output/pt_n3",
            stage3_dir=ROOT / "output/pt_stage3",
            device=device,
        )

        # Load Stage 1 C1 scene captioner + E8 beam3+vocab+norepeat3 (optional if omitted)
        c1_ckpt = ROOT / "output/pt_c1/main_s22/best.pt"
        self.c1_model: C1Captioner | None = None
        self.c1_bpe: PureBPETokenizer | None = None
        self.c1_constraint: VocabConstraint | None = None
        if c1_ckpt.is_file():
            payload = torch.load(c1_ckpt, map_location="cpu", weights_only=False)
            self.c1_model = C1Captioner(C1Config(**payload["config"])).to(self.caption_device).eval()
            self.c1_model.load_state_dict(payload["model"])
            self.c1_bpe = PureBPETokenizer.load(c1_ckpt.parent / "pure_bpe_vocab.json")
            vocab_pieces, _ = load_train_vocab(ROOT / "output/pt_e8/train_vocab.json")
            self.c1_constraint = VocabConstraint(self.c1_bpe, vocab_pieces)
        else:
            print("[DEMO] Note: C1 scene checkpoint not found; running per-person C1-Person-GPT2 + R1/R2/R3/R4 only.", flush=True)

        # Load Stage 2 N4-v2 C1-Person-GPT2 (preferred: distilgpt2 + causal visual prefix, 0.14% grammar defects)
        # Fallback to N4-v1 scratch BPE C1-Person if GPT-2 checkpoint not present.
        c1p_gpt2_ckpt = ROOT / "output/pt_n4/c1_person_gpt2/best.pt"
        c1p_dir = ROOT / "output/pt_n4/c1_person"
        c1p_ckpt = c1p_dir / "best.pt"
        self.c1p_gpt2: C1PersonGPT2Captioner | None = None
        self.c1p_tok: Any = None
        self.c1p_model: C1PersonCaptioner | None = None
        if c1p_gpt2_ckpt.is_file():
            cp = torch.load(c1p_gpt2_ckpt, map_location="cpu", weights_only=False)
            lm, tok, _ = load_distilgpt2_backbone(device=self.caption_device, verify=True, unfreeze_top_blocks=0)
            self.c1p_gpt2 = C1PersonGPT2Captioner(C1PersonGPT2Config(**cp["config"]), lm).to(self.caption_device).eval()
            sd = self.c1p_gpt2.state_dict()
            for k, v in cp["state_dict_trainable"].items():
                sd[k] = v.to(self.caption_device)
            self.c1p_gpt2.load_state_dict(sd)
            self.c1p_tok = tok
            self.c1p_tight_mean = np.asarray(cp["tight_mean"], dtype=np.float32)
            self.c1p_tight_std = np.asarray(cp["tight_std"], dtype=np.float32)
            self.c1p_ctx_mean = np.asarray(cp["ctx_mean"], dtype=np.float32)
            self.c1p_ctx_std = np.asarray(cp["ctx_std"], dtype=np.float32)
            print("[DEMO] Loaded N4-v2 C1-Person-GPT2 (distilgpt2 + causal visual prefix, 0 VLM live)", flush=True)
        elif c1p_ckpt.is_file():
            cp = torch.load(c1p_ckpt, map_location="cpu", weights_only=False)
            self.c1p_model = C1PersonCaptioner(C1PersonConfig(**cp["config"])).to(self.caption_device).eval()
            self.c1p_model.load_state_dict(cp["state_dict"])
            self.c1p_bpe = PureBPETokenizer.load(c1p_dir / "pure_bpe_vocab.json")
            c1p_pieces, _ = load_train_vocab(c1p_dir / "train_vocab.json")
            self.c1p_constraint = VocabConstraint(self.c1p_bpe, c1p_pieces)
            self.c1p_tight_mean = np.asarray(cp["tight_mean"], dtype=np.float32)
            self.c1p_tight_std = np.asarray(cp["tight_std"], dtype=np.float32)
            self.c1p_ctx_mean = np.asarray(cp["ctx_mean"], dtype=np.float32)
            self.c1p_ctx_std = np.asarray(cp["ctx_std"], dtype=np.float32)
            print("[DEMO] Loaded N4 C1-Person open-vocabulary decoder (5.91M, E8 beam4+nr2, 0 VLM live)", flush=True)
        device_label = torch.cuda.get_device_name(0) if device == "cuda" else "MPS + CPU" if device == "mps" else "CPU"
        print("[DEMO] All models ready on", device_label, flush=True)

        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.worker: threading.Thread | None = None
        self.latest_jpeg: bytes = b""
        self.action_thresh: float = self.pipe.r1_unknown_thresh
        self.state: dict[str, Any] = {
            "running": False,
            "video": "",
            "timestamp_sec": 0.0,
            "duration_sec": 0.0,
            "scene_caption": "Waiting for video...",
            "scene_history": [],
            "people": [],
            "event_table": [],
            "coco_objects": [],
            "latency": {"det_ms": 0.0, "clip_ms": 0.0, "r123_ms": 0.0, "c1p_ms": 0.0, "c1_ms": 0.0, "vram_gb": 0.0},
            "action_thresh": round(self.action_thresh, 2),
        }

    @torch.no_grad()
    def _decode_c1_person_batch(
        self,
        tick_hists: list[_TrackHistory],
        ctx_hist: dict[int, list[np.ndarray]],
        coco_hist: dict[int, Counter[str]],
        img_w: int,
        img_h: int,
    ) -> tuple[list[tuple[str, str]], float]:
        """Batched strictly causal open-vocabulary C1-Person decoding (`[(caption, clarity), ...]`, latency_ms)."""
        if (self.c1p_gpt2 is None and self.c1p_model is None) or not tick_hists:
            return [], 0.0
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        k = len(tick_hists)
        coco_dim = self.c1p_gpt2.cfg.coco_dim if self.c1p_gpt2 is not None else self.c1p_model.cfg.coco_dim  # type: ignore[union-attr]
        t_arr = np.zeros((k, 8, 1024), dtype=np.float32)
        c_arr = np.zeros((k, 8, 1024), dtype=np.float32)
        tr_arr = np.zeros((k, 8, 8), dtype=np.float32)
        co_arr = np.zeros((k, coco_dim), dtype=np.float32)
        for i, h in enumerate(tick_hists):
            n = min(8, len(h.clip_cls))
            tight_seq = np.stack(h.clip_cls[-n:], axis=0)
            ctx_list = ctx_hist.get(h.track_id, h.clip_cls)[-n:]
            ctx_seq = np.stack(ctx_list, axis=0)
            boxes_seq = h.boxes[-n:]
            if n < 8:
                # Causal left-pad with earliest observed tick (no future info)
                pad_n = 8 - n
                tight_seq = np.concatenate([np.repeat(tight_seq[:1], pad_n, axis=0), tight_seq], axis=0)
                ctx_seq = np.concatenate([np.repeat(ctx_seq[:1], pad_n, axis=0), ctx_seq], axis=0)
                boxes_seq = [boxes_seq[0]] * pad_n + boxes_seq
            t_arr[i] = tight_seq
            c_arr[i] = ctx_seq
            tr_arr[i] = trajectory_features(np.asarray(boxes_seq, dtype=np.float32), img_w, img_h)
            top_coco = [lbl for lbl, _ in coco_hist.get(h.track_id, Counter()).most_common(6)]
            co_arr[i] = encode_coco_nearby_multihot(top_coco)

        t_std = torch.from_numpy((t_arr - self.c1p_tight_mean) / self.c1p_tight_std).to(self.caption_device)
        c_std = torch.from_numpy((c_arr - self.c1p_ctx_mean) / self.c1p_ctx_std).to(self.caption_device)
        tr_t = torch.from_numpy(tr_arr).to(self.caption_device)
        co_t = torch.from_numpy(co_arr).to(self.caption_device)

        out: list[tuple[str, str]] = []
        if self.c1p_gpt2 is not None:
            pref, cl_lg = self.c1p_gpt2.encode_prefix(t_std, c_std, tr_t, co_t)
            cl_ids = cl_lg.argmax(dim=-1).cpu().tolist()
            caps = self.c1p_gpt2.generate_captions(pref, self.c1p_tok, num_beams=3, no_repeat_ngram_size=3)
            for cap, ci in zip(caps, cl_ids, strict=True):
                clarity = CLARITY_LABELS[int(ci)]
                out.append(("A person is visible, activity unclear." if clarity == "unclear" else cap, clarity))
        else:
            assert self.c1p_model is not None
            mem, mm, cl_lg = self.c1p_model.encode_person(t_std, c_std, tr_t, co_t)
            cl_ids = cl_lg.argmax(dim=-1).cpu().tolist()
            b_ids = decode_beam(
                self.c1p_model, mem, mm,
                bos=int(self.c1p_bpe.bos_id), eos=int(self.c1p_bpe.eos_id),
                beam=4, length_penalty=0.9, no_repeat=2, constraint=self.c1p_constraint,
            )
            for row_ids, ci in zip(b_ids, cl_ids, strict=True):
                clarity = CLARITY_LABELS[int(ci)]
                if clarity == "unclear":
                    cap = "A person is visible, activity unclear."
                else:
                    raw = self.c1p_bpe.decode(row_ids.tolist()).strip()
                    cap = (raw[0].upper() + raw[1:]) if raw else "A person is visible, activity unclear."
                out.append((cap, clarity))
        _sync_cuda(self.device)
        return out, round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _decode_c1_scene(self, full_cls_buf: list[np.ndarray], full_ts_buf: list[float], now_ts: float) -> tuple[str, float]:
        if not full_cls_buf or self.c1_model is None or self.c1_bpe is None:
            return "", 0.0
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        feats = np.stack(full_cls_buf[-32:], axis=0)[None]  # [1, <=32, 1024]
        ts_win = np.asarray(full_ts_buf[-32:], dtype=np.float32)
        ages_np = np.maximum(0.0, float(now_ts) - ts_win)[None]  # [1, <=32]
        x = torch.from_numpy(feats).to(self.caption_device, dtype=torch.float32)
        ages = torch.from_numpy(ages_np).to(self.caption_device, dtype=torch.float32)
        mask = torch.ones((1, x.shape[1]), dtype=torch.bool, device=self.caption_device)
        elapsed = torch.tensor([float(now_ts)], dtype=torch.float32, device=self.caption_device)
        mem = self.c1_model.encode(x, ages, mask, elapsed)
        ids = decode_beam(
            self.c1_model, mem, mask,
            bos=int(self.c1_bpe.bos_id), eos=int(self.c1_bpe.eos_id),
            beam=3, no_repeat=3, constraint=self.c1_constraint,
        )[0].tolist()
        text = self.c1_bpe.decode(ids).strip()
        _sync_cuda(self.device)
        return text, round((time.perf_counter() - t0) * 1000.0, 1)

    def start_video(self, video_source: Path | str | int, action_thresh: float | None = None) -> None:
        self.stop()
        if action_thresh is not None:
            self.action_thresh = float(action_thresh)
        self.stop_evt.clear()
        self.worker = threading.Thread(target=self._run_loop, args=(video_source,), daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.stop_evt.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=3.0)
        with self.lock:
            self.state["running"] = False

    def _draw_overlay(
        self,
        bgr: np.ndarray,
        people_view: list[dict[str, Any]],
        det_out: dict[str, Any],
        ts: float,
        scene_cap: str,
        lat: dict[str, float],
    ) -> bytes:
        vis = bgr.copy()
        h, w = vis.shape[:2]
        # Draw COCO objects lightly in cyan
        for ob, ol, osc in zip(det_out["object_boxes"], det_out["object_labels"], det_out["object_scores"]):
            x1, y1, x2, y2 = [round(float(v)) for v in ob]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (220, 190, 40), 1)
            cv2.putText(vis, f"{ol} {osc:.2f}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 190, 40), 1, cv2.LINE_AA)

        # Draw tracked anonymous persons
        for p in people_view:
            x1, y1, x2, y2 = [round(float(v)) for v in p["box"]]
            is_known = p["action"] != "unknown"
            color = (70, 220, 90) if is_known else (40, 180, 250)  # green = confirmed, amber = unclear
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            act_short = p["action"].replace("person_", "").replace("_", " ") if is_known else "unclear"
            tag = f"#{p['track_id']} [{p['clothing']}] {act_short} ({p['action_conf']:.2f})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (min(w, x1 + tw + 8), y1), color, -1)
            cv2.putText(vis, tag, (x1 + 4, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

        # Bottom translucent caption + telemetry bar
        bar_h = 56
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 18, 26), -1)
        vis = cv2.addWeighted(overlay, 0.78, vis, 0.22, 0)
        hud = (
            f"t={ts:.1f}s | D-FINE {lat['det_ms']:.0f}ms | CLIP {lat['clip_ms']:.0f}ms | "
            f"R123 {lat['r123_ms']:.0f}ms | C1-P {lat['c1p_ms']:.0f}ms | C1 {lat['c1_ms']:.0f}ms | VRAM {lat['vram_gb']:.2f}GB"
        )
        cv2.putText(vis, hud, (12, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"C1 Scene: {scene_cap[:110]}", (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)

        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return enc.tobytes() if ok else b""

    def _run_loop(self, video_source: Path | str | int) -> None:
        is_live_stream = isinstance(video_source, int) or (
            isinstance(video_source, str) and video_source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        src_open: int | str = video_source if isinstance(video_source, int) else str(video_source)
        src_label = (
            f"webcam:{video_source}"
            if isinstance(video_source, int)
            else (video_source.name if isinstance(video_source, Path) else str(video_source))
        )
        cap = cv2.VideoCapture(src_open)
        if not cap.isOpened():
            with self.lock:
                self.state["running"] = False
                self.state["scene_caption"] = f"Error opening {src_label}"
            return
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 15.0
        n_frames = 0 if is_live_stream else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = n_frames / src_fps if n_frames > 0 else 0.0
        det_fps = 4.0
        step = max(1, round(src_fps / det_fps))
        clip_every_n = max(1, round(det_fps / 1.0))

        tracker = CausalByteTracker()
        histories: dict[int, _TrackHistory] = {}
        ctx_hist: dict[int, list[np.ndarray]] = {}
        coco_hist: dict[int, Counter[str]] = {}
        c1p_cache: dict[int, tuple[str, str]] = {}
        full_cls_buf: list[np.ndarray] = []
        full_ts_buf: list[float] = []
        scene_hist: deque[dict[str, Any]] = deque(maxlen=25)
        event_rows_view: list[dict[str, Any]] = []
        scene_cap = "Warming up 1 fps CLIP window..."
        lat = {"det_ms": 0.0, "clip_ms": 0.0, "r123_ms": 0.0, "c1p_ms": 0.0, "c1_ms": 0.0, "vram_gb": 0.0}
        last_people_view: list[dict[str, Any]] = []

        with self.lock:
            self.state.update({
                "running": True, "video": src_label, "timestamp_sec": 0.0, "duration_sec": round(dur, 1),
                "scene_caption": scene_cap, "scene_history": [], "people": [], "event_table": [],
            })

        frame_idx = 0
        det_tick = 0
        sec_tick = 0
        try:
            while not self.stop_evt.is_set():
                t_loop = time.perf_counter()
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    if is_live_stream:
                        time.sleep(0.25)
                        cap.release()
                        cap = cv2.VideoCapture(src_open)
                        continue
                    # Loop cleanly for continuous demo viewing
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    det_tick = 0
                    sec_tick = 0
                    tracker.reset()
                    histories.clear()
                    ctx_hist.clear()
                    coco_hist.clear()
                    c1p_cache.clear()
                    full_cls_buf.clear()
                    full_ts_buf.clear()
                    continue

                if frame_idx % step == 0:
                    ts = frame_idx / src_fps
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img_h, img_w = rgb.shape[:2]

                    _sync_cuda(self.device)
                    t0 = time.perf_counter()
                    det_out = self.pipe.detector.detect_persons_and_objects(rgb[None], person_threshold=0.25, object_threshold=0.30, batch_size=1)[0]
                    _sync_cuda(self.device)
                    lat["det_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

                    active = tracker.update(det_out["person_boxes"], det_out["person_scores"], ts)

                    if det_tick % clip_every_n == 0:
                        _sync_cuda(self.device)
                        tc0 = time.perf_counter()
                        # Full-frame CLIP for C1 scene captioner + person crops in GPU
                        full_pix = preprocess_frames(rgb[None], device=self.device).to(dtype=self.pipe.dtype)
                        full_cls = self.pipe.clip_enc.encode(full_pix)["cls"].float().cpu().numpy()[0]
                        full_cls_buf.append(full_cls)
                        full_ts_buf.append(ts)

                        chosen = sorted(active, key=lambda r: -r["score"])[: self.pipe.max_active_tracks]
                        if chosen:
                            frame_gpu = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                            pix_tight = [
                                _preprocess_crop_gpu(frame_gpu, square_padded_box(tr["box_xyxy"], img_w, img_h, pad_ratio=DEFAULT_PAD_RATIO), self.pipe.mean_t, self.pipe.std_t)
                                for tr in chosen
                            ]
                            pix_ctx = [
                                _preprocess_crop_gpu(frame_gpu, square_padded_box(tr["box_xyxy"], img_w, img_h, pad_ratio=CTX_PAD_RATIO), self.pipe.mean_t, self.pipe.std_t)
                                for tr in chosen
                            ]
                            both_cls = self.pipe.clip_enc.encode(
                                torch.cat(pix_tight + pix_ctx, dim=0).to(dtype=self.pipe.dtype)
                            )["cls"].float().cpu().numpy()
                            crop_cls = both_cls[: len(chosen)]
                            ctx_cls = both_cls[len(chosen) :]
                        else:
                            crop_cls = np.zeros((0, 1024), dtype=np.float32)
                            ctx_cls = np.zeros((0, 1024), dtype=np.float32)
                        _sync_cuda(self.device)
                        lat["clip_ms"] = round((time.perf_counter() - tc0) * 1000.0, 1)

                        # Batched strictly causal R1 + R2 + R3 + C1-Person (open-vocabulary)
                        if chosen:
                            _sync_cuda(self.device)
                            tr0 = time.perf_counter()
                            tick_hists: list[_TrackHistory] = []
                            for bi, tr in enumerate(chosen):
                                tid = tr["track_id"]
                                h = histories.setdefault(tid, _TrackHistory(track_id=tid))
                                h.timestamps.append(ts)
                                h.boxes.append([float(x) for x in tr["box_xyxy"]])
                                h.clip_cls.append(crop_cls[bi])
                                h.det_valid.append(1.0)
                                h.zones.append(zone_from_box(tr["box_xyxy"], img_w, img_h))
                                ctx_hist.setdefault(tid, []).append(ctx_cls[bi])
                                cc = coco_hist.setdefault(tid, Counter())
                                for lbl in nearby_coco_objects(tr["box_xyxy"], det_out):
                                    cc[lbl] += 1
                                x1, y1, x2, y2 = [max(0, round(float(v))) for v in tr["box_xyxy"]]
                                col, _ = extract_upper_clothing_color_from_crop(rgb[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)])
                                if col != "unknown":
                                    h.clothing_votes[col] += 1
                                tick_hists.append(h)

                            r1_b, r2_b, r3_b = self.pipe._infer_r1_r2_r3_batch(tick_hists, img_w, img_h)
                            _sync_cuda(self.device)
                            lat["r123_ms"] = round((time.perf_counter() - tr0) * 1000.0, 1)

                            # Run batched open-vocabulary C1-Person every 2 seconds (or for brand-new tracks)
                            if (self.c1p_gpt2 is not None or self.c1p_model is not None) and (sec_tick % 2 == 0 or any(h.track_id not in c1p_cache for h in tick_hists)):
                                c1p_out, c1p_ms = self._decode_c1_person_batch(tick_hists, ctx_hist, coco_hist, img_w, img_h)
                                lat["c1p_ms"] = c1p_ms
                                for h, pair in zip(tick_hists, c1p_out, strict=True):
                                    c1p_cache[h.track_id] = pair

                            pv: list[dict[str, Any]] = []
                            for bi, (tr, h) in enumerate(zip(chosen, tick_hists, strict=True)):
                                h.r1_probs.append(r1_b[bi])
                                h.r2_probs.append(r2_b[bi])
                                h.r3_probs.append(r3_b[bi])
                                # Causal smoothed action over last 3 ticks
                                p1_sm = np.mean(h.r1_probs[-3:], axis=0)
                                ai = int(p1_sm.argmax())
                                aconf = float(p1_sm[ai])
                                act_lbl = self.pipe.action_names[ai] if aconf >= self.action_thresh else "unknown"

                                oi = int(r2_b[bi].argmax())
                                oconf = float(r2_b[bi][oi])
                                obj_lbl = R2_INTERACTION_CLASSES[oi] if oconf >= self.pipe.r2_unknown_thresh else "unknown"
                                carry = [R3_CARRY_ATTRS[k] for k in range(len(R3_CARRY_ATTRS)) if float(r3_b[bi][k]) >= self.pipe.r3_thresholds[k]]
                                clothing = h.clothing_votes.most_common(1)[0][0] if h.clothing_votes else "unknown"
                                zone = h.zones[-1]
                                row = EventTableRow(
                                    track_id=h.track_id, start_sec=h.timestamps[0], end_sec=ts + 1.0,
                                    action=act_lbl, action_conf=round(aconf, 3),
                                    object_interaction=obj_lbl, object_conf=round(oconf, 3),
                                    clothing=clothing, carry_items=carry, zone=zone, n_ticks=len(h.timestamps),
                                )
                                tpl_txt = render_event_caption_template(row)
                                open_cap, open_clar = c1p_cache.get(h.track_id, (tpl_txt, "medium"))
                                pv.append({
                                    "track_id": h.track_id,
                                    "box": h.boxes[-1],
                                    "action": act_lbl,
                                    "action_conf": round(aconf, 3),
                                    "object": obj_lbl,
                                    "object_conf": round(oconf, 3),
                                    "clothing": clothing,
                                    "carry": carry,
                                    "zone": zone,
                                    "caption": open_cap,
                                    "clarity": open_clar,
                                    "template_caption": tpl_txt,
                                })
                            last_people_view = pv
                        else:
                            last_people_view = []

                        # Emit C1 scene caption every 4 seconds (exact Stage 1 protocol)
                        if sec_tick % 4 == 0:
                            c1_txt, c1_ms = self._decode_c1_scene(full_cls_buf, full_ts_buf, ts)
                            lat["c1_ms"] = c1_ms
                            if c1_txt:
                                scene_cap = c1_txt
                                scene_hist.appendleft({"t": round(ts, 1), "caption": c1_txt})

                        # Refresh R4 Event Table every 2 seconds
                        if sec_tick % 2 == 0 and histories:
                            rows_now: list[dict[str, Any]] = []
                            for tid in sorted(histories):
                                for r in self.pipe._finalize_track_rows(histories[tid]):
                                    # Respect live UI abstention threshold
                                    if r.action != "unknown" and r.action_conf < self.action_thresh:
                                        r.action = "unknown"
                                    rows_now.append({**r.to_dict(), "caption": render_event_caption_template(r)})
                            event_rows_view = rows_now[-20:]
                        sec_tick += 1

                    lat["vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2) if self.device == "cuda" else 0.0
                    jpg = self._draw_overlay(bgr, last_people_view, det_out, ts, scene_cap, lat)
                    obj_top = [f"{k}×{v}" for k, v in Counter(det_out["object_labels"]).most_common(6)]

                    with self.lock:
                        self.latest_jpeg = jpg
                        self.state.update({
                            "running": True,
                            "timestamp_sec": round(ts, 1),
                            "scene_caption": scene_cap,
                            "scene_history": list(scene_hist),
                            "people": last_people_view,
                            "event_table": event_rows_view,
                            "coco_objects": obj_top,
                            "latency": dict(lat),
                            "action_thresh": round(self.action_thresh, 2),
                        })
                    det_tick += 1
                    # Pace playback near real-time (1 / det_fps = 0.25s)
                    sleep_s = (1.0 / det_fps) - (time.perf_counter() - t_loop)
                    if sleep_s > 0.005:
                        time.sleep(sleep_s)
                frame_idx += 1
        finally:
            cap.release()


DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Direction A — Live Surveillance Captioning Demo (RTX 4060)</title>
<style>
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin: 0; background: #0d1117; color: #e6edf3; }
  header { padding: 12px 20px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 16px; color: #58a6ff; margin-right: 12px; }
  select, button, input[type=file] { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 13px; cursor: pointer; }
  button.primary { background: #238636; border-color: #2ea043; font-weight: 600; }
  button.danger { background: #da3633; border-color: #f85149; }
  .slider-box { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #8b949e; }
  main { display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; padding: 14px; height: calc(100vh - 60px); }
  .video-pane { background: #010409; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }
  .video-pane img { width: 100%; height: 100%; object-fit: contain; background: #000; }
  .metrics-bar { display: flex; gap: 12px; padding: 8px 12px; background: #161b22; border-top: 1px solid #30363d; font-size: 12px; color: #8b949e; flex-wrap: wrap; }
  .metrics-bar b { color: #79c0ff; }
  .side { display: flex; flex-direction: column; gap: 10px; overflow-y: auto; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }
  .card h2 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: #8b949e; }
  .scene-now { font-size: 15px; font-weight: 600; color: #a5d6ff; margin-bottom: 6px; }
  .hist-item { font-size: 12px; color: #8b949e; padding: 2px 0; border-bottom: 1px dashed #21262d; }
  .person { border: 1px solid #30363d; border-radius: 8px; padding: 8px; margin-bottom: 6px; background: #0d1117; }
  .person.known { border-left: 4px solid #3fb950; }
  .person.unclear { border-left: 4px solid #d29922; }
  .person .cap { font-size: 13px; color: #e6edf3; font-weight: 500; }
  .person .meta { font-size: 11px; color: #8b949e; margin-top: 3px; }
  .ev-row { font-size: 12px; padding: 4px 0; border-bottom: 1px solid #21262d; }
  .pill { display: inline-block; padding: 1px 6px; border-radius: 99px; font-size: 11px; background: #21262d; color: #79c0ff; margin-right: 4px; }
</style>
</head>
<body>
<header>
  <h1>Direction A — Live Caption AI (RTX 4060)</h1>
  <select id="vidSel"></select>
  <button class="primary" onclick="startSelected()">▶ Start</button>
  <button class="danger" onclick="stopDemo()">■ Stop</button>
  <input type="file" id="uploadFile" accept="video/*" onchange="uploadVideo()"/>
  <div class="slider-box">
    <span>Unknown τ:</span>
    <input type="range" id="tauSlider" min="0.20" max="0.75" step="0.02" value="0.46" oninput="setTau(this.value)"/>
    <b id="tauVal">0.46</b>
  </div>
</header>
<main>
  <div class="video-pane">
    <img id="streamImg" src="/stream.mjpeg" alt="Live stream"/>
    <div class="metrics-bar" id="metricsBar">Loading telemetry...</div>
  </div>
  <div class="side">
    <div class="card">
      <h2>Stage 1 — C1 Scene Caption (E8 beam3+vocab, 4s)</h2>
      <div class="scene-now" id="sceneNow">—</div>
      <div id="sceneHist"></div>
    </div>
    <div class="card">
      <h2>Stage 2 N4 — Active People (`C1-Person` Open-Vocab + R1/R2/R3, 0 VLM Live)</h2>
      <div id="cocoLine" style="margin-bottom:6px;"></div>
      <div id="peopleBox">No active tracks yet.</div>
    </div>
    <div class="card">
      <h2>R4 Event Table ([start, end), Verified Grounded)</h2>
      <div id="eventBox">Waiting for segments...</div>
    </div>
  </div>
</main>
<script>
async function loadVideos() {
  const res = await fetch('/api/videos');
  const vids = await res.json();
  const sel = document.getElementById('vidSel');
  sel.innerHTML = vids.map(v => `<option value="${encodeURIComponent(v.path)}">${v.label}</option>`).join('');
}
async function startSelected() {
  const path = decodeURIComponent(document.getElementById('vidSel').value);
  const tau = document.getElementById('tauSlider').value;
  await fetch(`/api/start?path=${encodeURIComponent(path)}&tau=${tau}`, {method: 'POST'});
}
async function stopDemo() { await fetch('/api/stop', {method: 'POST'}); }
async function setTau(v) {
  document.getElementById('tauVal').innerText = Number(v).toFixed(2);
  await fetch(`/api/tau?tau=${v}`, {method: 'POST'});
}
async function uploadVideo() {
  const f = document.getElementById('uploadFile').files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const res = await fetch('/api/upload', {method: 'POST', body: fd});
  const data = await res.json();
  await loadVideos();
  if (data.path) {
    document.getElementById('vidSel').value = encodeURIComponent(data.path);
    await startSelected();
  }
}
async function pollState() {
  try {
    const s = await (await fetch('/api/state')).json();
    const lt = s.latency;
    document.getElementById('metricsBar').innerHTML =
      `Video: <b>${s.video || '—'}</b> (${s.timestamp_sec}s / ${s.duration_sec}s) | ` +
      `D-FINE: <b>${lt.det_ms} ms</b> | CLIP: <b>${lt.clip_ms} ms</b> | R123: <b>${lt.r123_ms} ms</b> | C1-Person: <b>${lt.c1p_ms || 0} ms</b> | C1: <b>${lt.c1_ms} ms</b> | VRAM: <b>${lt.vram_gb} GB</b>`;
    document.getElementById('sceneNow').innerText = s.scene_caption || '—';
    document.getElementById('sceneHist').innerHTML = (s.scene_history || []).slice(1, 5)
      .map(h => `<div class="hist-item"><b>${h.t}s</b> — ${h.caption}</div>`).join('');
    document.getElementById('cocoLine').innerHTML = (s.coco_objects || []).map(o => `<span class="pill">${o}</span>`).join('');
    document.getElementById('peopleBox').innerHTML = (s.people || []).length ? s.people.map(p => `
      <div class="person ${p.clarity === 'unclear' ? 'unclear' : 'known'}">
        <div class="cap"><b>#${p.track_id}</b> ${p.caption}</div>
        <div class="meta">clarity=${p.clarity || '—'} | R1=${p.action} (${p.action_conf}) | R2=${p.object} (${p.object_conf}) | carry=[${(p.carry||[]).join(', ')}] | zone=${p.zone}</div>
      </div>`).join('') : '<span style="color:#8b949e;font-size:12px;">No tracked people in current frame.</span>';
    document.getElementById('eventBox').innerHTML = (s.event_table || []).slice(-8).reverse().map(e => `
      <div class="ev-row"><b>[${e.start_sec.toFixed(1)}s–${e.end_sec.toFixed(1)}s)</b> ${e.caption}</div>`).join('') || '<span style="color:#8b949e;font-size:12px;">Building segments...</span>';
  } catch (e) {}
}
loadVideos();
setInterval(pollState, 500);
</script>
</body>
</html>
"""


def create_app(engine: LiveDemoEngine) -> FastAPI:
    app = FastAPI(title="Direction A Live Caption AI Service", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DEMO_HTML

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        with engine.lock:
            running = bool(engine.state.get("running", False))
            video = str(engine.state.get("video", ""))
        c1p_mode = (
            "c1_person_gpt2"
            if engine.c1p_gpt2 is not None
            else ("c1_person_scratch_bpe" if engine.c1p_model is not None else "none")
        )
        return {
            "ok": True,
            "device": engine.device,
            "running": running,
            "video": video,
            "c1_person_mode": c1p_mode,
            "c1_scene_loaded": engine.c1_model is not None,
        }

    @app.get("/api/videos")
    def list_videos() -> list[dict[str, str]]:
        return discover_demo_videos()

    @app.get("/api/state")
    def get_state() -> JSONResponse:
        with engine.lock:
            return JSONResponse(dict(engine.state))

    @app.post("/api/start")
    def start(path: str = Query(...), tau: float = Query(0.46)) -> dict[str, Any]:
        raw = path.strip()
        if raw.isdigit():
            engine.start_video(int(raw), action_thresh=tau)
            return {"ok": True, "video": f"webcam:{raw}"}
        if raw.lower().startswith(("rtsp://", "http://", "https://")):
            engine.start_video(raw, action_thresh=tau)
            return {"ok": True, "video": raw}
        vp = Path(raw)
        if not vp.is_file():
            return {"ok": False, "error": f"File not found: {raw}"}
        engine.start_video(vp, action_thresh=tau)
        return {"ok": True, "video": vp.name}

    @app.post("/api/stop")
    def stop() -> dict[str, bool]:
        engine.stop()
        return {"ok": True}

    @app.post("/api/tau")
    def set_tau(tau: float = Query(...)) -> dict[str, float]:
        engine.action_thresh = float(tau)
        return {"action_thresh": engine.action_thresh}

    @app.post("/api/upload")
    async def upload(file: UploadFile = _UPLOAD_FILE) -> dict[str, Any]:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / (file.filename or "uploaded.mp4")
        dest.write_bytes(await file.read())
        return {"ok": True, "path": str(dest.resolve())}

    @app.get("/stream.mjpeg")
    def mjpeg() -> StreamingResponse:
        def _gen():
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Select a video and click Start", (130, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)
            _, b_jpg = cv2.imencode(".jpg", blank)
            placeholder = b_jpg.tobytes()
            while True:
                with engine.lock:
                    frame = engine.latest_jpeg or placeholder
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                time.sleep(0.12)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--auto-start", type=str, default="data/media/cafe_camera_03.mp4")
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = LiveDemoEngine(device=device)
    if args.auto_start and (ROOT / args.auto_start).is_file():
        engine.start_video(ROOT / args.auto_start)
    app = create_app(engine)
    print(f"[DEMO] Open Live Demo UI at: http://{args.host}:{args.port}/", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
