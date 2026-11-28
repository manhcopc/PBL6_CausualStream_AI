"""PBL6 100% From-Scratch Online Live Video Captioning AI Engine (Zero-Pretrain SDK).

Can be used EITHER:
  1. Directly in Python Backend (`from ai_engine import PBL6AIEngine`), OR
  2. Via the FastAPI REST + WebSocket microservice (`ai_server.py`).

100% Zero-Pretrain Architecture:
  - Neural models: `online_lvc_scratch`, `temporal_attn_scratch`, `s2vt_scratch`
    (all trained from random initialization `weights=None` on Kaggle T4).
  - Multi-region tracking: `CausalMotionBlobDetector` (EMA background subtraction,
    0 learned weights) + `OnlineHungarianTracker` + `cluster_interacting_tracks`.
  - Flexible ~15s Chapterizer: `OnlineEventChapterizer` emitting immediate `scene_popup`
    and variable-length `chapter_summary` (`min=6s, target=15s, max=28s`).
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from importlib import import_module

_core = import_module(".ai_core", package=__package__) if __package__ else import_module("ai_core")
_captions = (import_module(".person_captioning", package=__package__)
             if __package__ else import_module("person_captioning"))

CHAPTER_SCRATCH_MODEL_NAMES = _core.CHAPTER_SCRATCH_MODEL_NAMES
LABELS = _core.LABELS
PBL6_MODEL_NAMES = _core.PBL6_MODEL_NAMES
V2_MODEL_NAMES = _core.V2_MODEL_NAMES
VI_LABELS = _core.VI_LABELS
ChapterConfig = _core.ChapterConfig
LVCConfig = _core.LVCConfig
OnlineChapterStreamState = _core.OnlineChapterStreamState
OnlineEventChapterizer = _core.OnlineEventChapterizer
OnlineLVCChapterScratch = _core.OnlineLVCChapterScratch
OnlineLVCV2Config = _core.OnlineLVCV2Config
OnlineLVCV2PureScratch = _core.OnlineLVCV2PureScratch
OnlineV2StreamState = _core.OnlineV2StreamState
PureBPETokenizer = _core.PureBPETokenizer
Vocabulary = _core.Vocabulary
ZeroPretrainMultiRegionPipeline = _core.ZeroPretrainMultiRegionPipeline
build_chapter_scratch_model = _core.build_chapter_scratch_model
build_pbl6_scratch_model = _core.build_pbl6_scratch_model
build_v2_purescratch_model = _core.build_v2_purescratch_model
extract_motion_roi_clip = _core.extract_motion_roi_clip
merge_person_predictions = _captions.merge_person_predictions
prepare_person_clips = _captions.prepare_person_clips



PACKAGE_ROOT = Path(__file__).resolve().parent
NEURAL_CHAPTER_MODEL_NAMES = (*V2_MODEL_NAMES, *CHAPTER_SCRATCH_MODEL_NAMES)

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "online_lvc_v2_purescratch": {
        "title": "OnlineLVC-V2.5-PureScratch (exp013 — 100% Pure-PyTorch, 0% Pretrain, 25.4 ms)",
        "role": "Mô hình chủ lực mới nhất — CausalLocalCorrelation2d + Tighter Motion-Zoom + Window-16 StreamBoundary + Antonym NLL Margin (CIDEr 2.035 [+63% vs v4], UCA SODA_c 5.68 [4.4x PDVC])",
        "params_m": 29.62,
        "recommended": True,
        "pure_pytorch": True,
        "supports_memory": True,
        "supports_learned_boundary": True,
        "supports_full_sentence": True,
        "benchmark": {
            "zero_pretrain": True,
            "pure_pytorch": True,
            "gpu_latency_ms": 25.4,
            "vram_mib": 1150,
            "public_389_bleu4": 0.2950,
            "public_389_rouge_l": 0.5774,
            "public_389_cider": 2.0350,
            "public_389_verb_acc": 0.2416,
            "public_389_samecam": 0.6144,
            "uca_task1_cider": 18.68,
            "uca_task2_loc_f1": 17.49,
            "uca_task2_soda_c": 5.68,
        },
    },
    "online_lvc_chapter_scratch": {
        "title": "OnlineLVC-Chapter-Scratch (Run 020 — Hierarchical 100% From-Scratch, 0 Pretrain)",
        "role": "Mô hình nâng cấp Run 020 — Encoder Scratch + Learned Event Boundary Head + Chapter Title Transformer Decoder + InfoNCE",
        "params_m": 28.5,
        "recommended": True,
        "supports_memory": True,
        "supports_learned_boundary": True,
        "supports_full_sentence": True,
        "benchmark": {
            "zero_pretrain": True,
            "gpu_latency_ms": 24.0,
            "vram_mib": 1100,
        },
    },
    "online_lvc_scratch": {
        "title": "OnlineLVC-Scratch (arXiv:2406.14206v2 Full Architecture)",
        "role": "Mô hình đóng góp chính — 4x4 Motion-ROI + Causal TSM + OnlineTokenMemory + Deformable Transformer + Silence Gate",
        "params_m": 16.7,
        "recommended": True,
        "supports_memory": True,
        "benchmark": {
            "val_active_acc": 0.278,
            "cctv_active_acc": 0.139,
            "cctv_silence_spec": 0.417,
            "wLS": 0.182,
            "gpu_latency_ms": 26.5,
            "vram_mib": 891,
        },
    },
    "temporal_attn_scratch": {
        "title": "TemporalAttn-Scratch (4x4 Motion-ROI + Bahdanau Attention LSTM)",
        "role": "Mô hình trung gian — cân bằng tốc độ & độ chính xác CCTV Active (27.8%)",
        "params_m": 14.2,
        "recommended": False,
        "supports_memory": False,
        "benchmark": {
            "val_active_acc": 0.306,
            "cctv_active_acc": 0.278,
            "cctv_silence_spec": 0.0,
            "wLS": 0.199,
            "gpu_latency_ms": 20.0,
            "vram_mib": 830,
        },
    },
    "s2vt_scratch": {
        "title": "S2VT-Scratch (GroupNorm ResNet-18 + Causal Conv + 2-Layer LSTM)",
        "role": "Baseline nhẹ & nhanh nhất (15.8 ms) — phù hợp máy yếu / CPU hoặc nhiều luồng camera",
        "params_m": 13.3,
        "recommended": False,
        "supports_memory": False,
        "benchmark": {
            "val_active_acc": 0.333,
            "cctv_active_acc": 0.278,
            "cctv_silence_spec": 0.417,
            "wLS": 0.195,
            "gpu_latency_ms": 15.8,
            "vram_mib": 799,
        },
    },
}


def letterbox_rgb_frame(frame_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Convert BGR uint8 image to aspect-ratio-preserved letterboxed RGB `(size, size, 3)`."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def decode_image_bytes_to_bgr(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes (expected JPEG/PNG/WebP).")
    return img


class CameraStreamSession:
    """Stateful per-camera causal streaming session (sliding 8-frame window + ~15s chapterizer)."""

    def __init__(
        self,
        engine: "PBL6AIEngine",
        camera_id: str,
        model_key: str = "online_lvc_scratch",
        min_sec: float = 6.0,
        target_sec: float = 15.0,
        max_sec: float = 28.0,
        step_sec: float = 1.5,
        multi_region: bool = True,
        window_frames: int = 8,
    ):
        self.engine = engine
        self.camera_id = camera_id
        self.model_key = model_key
        self.step_sec = max(0.5, float(step_sec))
        self.multi_region = bool(multi_region)
        self.window_frames = max(4, int(window_frames))

        self.buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=self.window_frames)
        self.mp_pipeline = ZeroPretrainMultiRegionPipeline(max_clusters=3)
        self.chapterizer = OnlineEventChapterizer(
            ChapterConfig(
                min_sec=float(min_sec),
                target_sec=float(target_sec),
                max_sec=float(max_sec),
                step_sec=self.step_sec,
            )
        )
        self._mem_tokens: torch.Tensor | None = None
        self._mem_weights: torch.Tensor | None = None
        self._chapter_state: Any = (
            OnlineV2StreamState() if model_key in V2_MODEL_NAMES else OnlineChapterStreamState()
        )
        self._start_wall: float | None = None
        self._last_infer_t: float = -1e9
        self._last_infer_frame_count: int = 0
        self._frames_received: int = 0
        self._steps_emitted: int = 0
        self._stable_caption: str = ""
        self._pending_caption: str = ""
        self._pending_streak: int = 0
        self._lock = threading.Lock()

    @staticmethod
    def _caption_jaccard(a: str, b: str) -> float:
        stop = {"a", "an", "the", "is", "are", "in", "on", "at", "to", "of", "near", "by", "person", "people"}
        ta = {w.strip(".,!?") for w in a.lower().split() if len(w.strip(".,!?")) > 1} - stop
        tb = {w.strip(".,!?") for w in b.lower().split() if len(w.strip(".,!?")) > 1} - stop
        if not ta or not tb:
            return 0.0
        return float(len(ta & tb)) / float(len(ta | tb))

    def reset(self) -> None:
        with self._lock:
            self.buffer.clear()
            self.mp_pipeline.reset()
            self.chapterizer.reset()
            self._mem_tokens = None
            self._mem_weights = None
            self._chapter_state = (
                OnlineV2StreamState() if self.model_key in V2_MODEL_NAMES else OnlineChapterStreamState()
            )
            self._start_wall = None
            self._last_infer_t = -1e9
            self._last_infer_frame_count = 0
            self._frames_received = 0
            self._steps_emitted = 0
            self._stable_caption = ""
            self._pending_caption = ""
            self._pending_streak = 0

    def push_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float | None = None,
        force_infer: bool = False,
    ) -> dict[str, Any]:
        """Push one raw BGR frame into the causal ring buffer; triggers AI inference every `step_sec`."""
        with self._lock:
            now = time.monotonic()
            if self._start_wall is None:
                self._start_wall = now
            t_sec = float(timestamp_sec) if timestamp_sec is not None else float(now - self._start_wall)

            rgb224 = letterbox_rgb_frame(frame_bgr, size=224)
            self.buffer.append((t_sec, rgb224))
            self._frames_received += 1

            ready_frames = len(self.buffer) >= self.window_frames
            due_time = (self._steps_emitted == 0) or ((t_sec - self._last_infer_t) >= self.step_sec - 1e-6)
            if not (ready_frames and (due_time or force_infer)):
                return {
                    "camera_id": self.camera_id,
                    "t_sec": round(t_sec, 2),
                    "frames_received": self._frames_received,
                    "inferred": False,
                    "micro_step": None,
                    "scene_popup": None,
                    "chapter_summary": None,
                    "active_chapter": None,
                }

            window = list(self.buffer)
            clip = np.stack([frame for _, frame in window], axis=0)
            # The new step begins at the first sample beyond the preceding inference window.
            fresh_count = self._frames_received - self._last_infer_frame_count
            first_new = max(0, len(window) - fresh_count)
            has_neural_chapters = self.model_key in NEURAL_CHAPTER_MODEL_NAMES
            res, mem_t, mem_w = self.engine._infer_clip_internal(
                frames_rgb_u8=clip,
                model_key=self.model_key,
                multi_region=self.multi_region,
                mp_pipeline=self.mp_pipeline if self.multi_region else None,
                reset_tracker=False,
                prev_memory=self._mem_tokens,
                prev_weights=self._mem_weights,
                chapter_state=self._chapter_state if has_neural_chapters else None,
            )
            self._mem_tokens = mem_t
            self._mem_weights = mem_w
            self._last_infer_t = t_sec
            self._last_infer_frame_count = self._frames_received
            self._steps_emitted += 1

            # Causal temporal anti-jitter hysteresis (instant reset on scene boundary >= 0.52)
            if res["is_silence"]:
                self._stable_caption = ""
                self._pending_caption = ""
                self._pending_streak = 0
            else:
                cur_cap = str(res["caption"]).strip()
                bnd_p = float(res.get("boundary_prob") or 0.0)
                act_p = float(res.get("active_prob") or 0.0)
                if not self._stable_caption or bnd_p >= 0.52:
                    self._stable_caption = cur_cap
                    self._pending_caption = ""
                    self._pending_streak = 0
                elif self._caption_jaccard(cur_cap, self._stable_caption) >= 0.55:
                    res["caption"] = self._stable_caption
                    res["action_vi"] = self._stable_caption
                    self._pending_caption = ""
                    self._pending_streak = 0
                elif (
                    act_p >= 0.82
                    or self._pending_streak >= 1
                    or (self._pending_caption and self._caption_jaccard(cur_cap, self._pending_caption) >= 0.50)
                ):
                    self._stable_caption = cur_cap
                    self._pending_caption = ""
                    self._pending_streak = 0
                else:
                    self._pending_caption = cur_cap
                    self._pending_streak += 1
                    res["caption"] = self._stable_caption
                    res["action_vi"] = self._stable_caption

            decode_fn = None
            if has_neural_chapters:
                def _decode_and_reset() -> str:
                    cap_str = self.engine.decode_chapter_summary(self.model_key, self._chapter_state)
                    self._chapter_state.reset_chapter_memory()
                    return cap_str
                decode_fn = _decode_and_reset

            obs = {
                "t_sec": t_sec,
                "step_start_sec": window[first_new][0],
                "region_count": res["multi_region"]["region_count"] if res["multi_region"]["enabled"] else (0 if res["is_silence"] else 1),
                "global_action": res["action"],
                "global_sentence": res["caption"],
                "is_silence": res["is_silence"],
                "confidence": res["confidence"],
                "cluster_details": res["multi_region"].get("clusters", []) if res["multi_region"]["enabled"] else [],
                "boundary_prob": res.get("boundary_prob"),
                "decode_chapter_fn": decode_fn,
            }
            ch_out = self.chapterizer.push(obs)
            if has_neural_chapters:
                self.engine.record_chapter_step(self.model_key, self._chapter_state, clip[first_new:])
            res["t_sec"] = round(t_sec, 2)
            res["step_index"] = self._steps_emitted

            return {
                "camera_id": self.camera_id,
                "t_sec": round(t_sec, 2),
                "frames_received": self._frames_received,
                "inferred": True,
                "micro_step": res,
                "scene_popup": ch_out["scene_popup"],
                "chapter_summary": ch_out["chapter_summary"],
                "active_chapter": ch_out["active_chapter"],
            }

    def flush(self, *, end_sec: float | None = None) -> dict[str, Any]:
        """Finalize and summarize the currently open chapter cleanly."""
        with self._lock:
            neural_sum = None
            if self.model_key in NEURAL_CHAPTER_MODEL_NAMES and self._chapter_state.chapter_rich_tokens:
                neural_sum = self.engine.decode_chapter_summary(self.model_key, self._chapter_state)
                self._chapter_state.reset_chapter_memory()
            if end_sec is None and self.buffer:
                end_sec = self.buffer[-1][0]
            summary = self.chapterizer.flush(neural_summary_en=neural_sum, end_sec=end_sec)
            return {
                "camera_id": self.camera_id,
                "chapter_summary": summary,
                "total_chapters": len(self.chapterizer.completed),
                "chapters": list(self.chapterizer.completed),
            }


class PBL6AIEngine:
    """Thread-safe 100% Zero-Pretrain Online Video Captioning & Chapterizing Engine."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        default_model: str = "online_lvc_v2_purescratch",
        motion_silence_thresh: float = 0.028,
    ):
        self.weights_dir = Path(weights_dir) if weights_dir else (PACKAGE_ROOT / "weights")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.default_model = default_model
        self.motion_silence_thresh = float(motion_silence_thresh)

        vocab_path = self.weights_dir / "vocabulary.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Missing vocabulary file: {vocab_path}")
        self.vocab = Vocabulary.from_json(vocab_path)
        self.label_ids = [self.vocab.lookup[lbl] for lbl in LABELS]
        self.cfg = LVCConfig(dropout=0.2, foreground_threshold=0.35)

        manifest_path = self.weights_dir / "MANIFEST.json"
        self.manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )

        self.available_ckpts: dict[str, Path] = {}
        for key in (*V2_MODEL_NAMES, *CHAPTER_SCRATCH_MODEL_NAMES, *PBL6_MODEL_NAMES):
            p = self.weights_dir / f"{key}.pt"
            if p.exists():
                self.available_ckpts[key] = p
        if not self.available_ckpts:
            raise FileNotFoundError(f"No 100% from-scratch checkpoints (*.pt) found in {self.weights_dir}")
        if self.default_model not in self.available_ckpts:
            self.default_model = next(iter(self.available_ckpts))

        chapter_vocab_path = self.weights_dir / "chapter_vocabulary.json"
        self.chapter_vocab: Vocabulary | None = (
            Vocabulary.from_json(chapter_vocab_path) if chapter_vocab_path.exists() else None
        )
        v2_bpe_path = self.weights_dir / "pure_bpe_vocab.json"
        self.v2_bpe: PureBPETokenizer | None = (
            PureBPETokenizer.load(v2_bpe_path) if v2_bpe_path.exists() else None
        )

        self._models: dict[str, torch.nn.Module] = {}
        self._model_meta: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, CameraStreamSession] = {}
        self._lock = threading.Lock()
        self._shared_mp = ZeroPretrainMultiRegionPipeline(max_clusters=3)

    def health(self) -> dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else None
        vram_mib = (
            round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 1)
            if self.device == "cuda"
            else 0.0
        )
        return {
            "status": "ok",
            "package": "pbl6-online-lvc-ai",
            "version": "1.0.0",
            "zero_pretrain": True,
            "online_causal": True,
            "detector_backend": "causal_motion_blob_ema_zero_pretrain",
            "device": self.device,
            "gpu_name": gpu_name,
            "fp16_enabled": self.use_fp16,
            "vram_allocated_mib": vram_mib,
            "default_model": self.default_model,
            "available_models": list(self.available_ckpts.keys()),
            "loaded_models": list(self._models.keys()),
            "active_sessions": list(self._sessions.keys()),
        }

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key, path in self.available_ckpts.items():
            info = dict(MODEL_CATALOG.get(key, {}))
            info.update(
                {
                    "key": key,
                    "zero_pretrain": True,
                    "initialization": "random",
                    "loaded": key in self._models,
                    "file_size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
                }
            )
            out.append(info)
        return out

    def get_model(self, model_key: str | None = None) -> torch.nn.Module:
        key = model_key or self.default_model
        if key not in self.available_ckpts:
            raise KeyError(f"Unknown model '{key}'. Available: {list(self.available_ckpts.keys())}")
        with self._lock:
            if key in self._models:
                return self._models[key]
            ckpt_path = self.available_ckpts[key]
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and payload.get("initialization") not in (
                None,
                "random",
                "random_100pct_zero_pretrain",
                "random_100pct_zero_pretrain_pure_pytorch",
            ):
                raise ValueError(f"Checkpoint {ckpt_path} is not 100% from-scratch random-init!")
            state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

            if key in V2_MODEL_NAMES:
                if self.v2_bpe is None:
                    raise FileNotFoundError(f"Missing pure_bpe_vocab.json in {self.weights_dir}")
                raw_cfg = payload.get("cfg") if isinstance(payload, dict) else None
                if isinstance(raw_cfg, dict):
                    valid_fields = set(OnlineLVCV2Config.__dataclass_fields__.keys())
                    cfg_v2 = OnlineLVCV2Config(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
                else:
                    cfg_v2 = OnlineLVCV2Config(vocab_size=len(self.v2_bpe))
                model = build_v2_purescratch_model(cfg=cfg_v2)
                model.load_compatible_state_dict(state)
                model.to(self.device).eval()
                dummy = torch.zeros((1, self.cfg.frames_per_segment, 3, 224, 224), device=self.device)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_fp16, cache_enabled=False):
                        _ = model.predict_sentences(dummy, self.v2_bpe, beam_size=1, max_words=8)
            elif key in CHAPTER_SCRATCH_MODEL_NAMES:
                dim = int(payload.get("dim", 384)) if isinstance(payload, dict) else 384
                dec_layers = int(payload.get("dec_layers", 3)) if isinstance(payload, dict) else 3
                bow_size = int(payload.get("bow_size", 512)) if isinstance(payload, dict) else 512
                v_obj = self.chapter_vocab or self.vocab
                v_size = int(payload.get("vocab_size", len(v_obj.words))) if isinstance(payload, dict) else len(v_obj.words)
                model = build_chapter_scratch_model(
                    vocab_size=v_size,
                    cfg=LVCConfig(dim=dim, dropout=0.2),
                    max_words=32,
                    bow_size=bow_size,
                    dec_layers=dec_layers,
                    seed=17,
                )
                model.load_state_dict(state)
                model.to(self.device).eval()
                dummy = torch.zeros((1, self.cfg.frames_per_segment, 3, 224, 224), device=self.device)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                        _ = model.predict_sentences(dummy, v_obj, beam_size=1, max_words=8)
            else:
                model = build_pbl6_scratch_model(key, len(self.vocab.words), self.cfg, seed=17)
                model.load_state_dict(state)
                model.to(self.device).eval()
                # Single warmup pass so steady-state latency is clean
                dummy = torch.zeros((1, self.cfg.frames_per_segment, 3, 224, 224), device=self.device)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                        _ = model.predict_segments(dummy, self.vocab)
            if self.device == "cuda":
                torch.cuda.synchronize()

            self._models[key] = model
            self._model_meta[key] = {
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "epoch": payload.get("epoch") if isinstance(payload, dict) else None,
            }
            return model

    @torch.inference_mode()
    def record_chapter_step(
        self, model_key: str, state: Any, frames_rgb_u8: np.ndarray
    ) -> None:
        model = self.get_model(model_key)
        if not isinstance(model, (OnlineLVCChapterScratch, OnlineLVCV2PureScratch)):
            return
        idx = np.linspace(0, len(frames_rgb_u8) - 1, self.cfg.frames_per_segment).round().astype(int)
        frames = torch.from_numpy(frames_rgb_u8[idx]).to(self.device).permute(0, 3, 1, 2)
        frames = frames.unsqueeze(0).float() / 127.5 - 1.0
        amp_dtype = torch.bfloat16 if isinstance(model, OnlineLVCV2PureScratch) else torch.float16
        with self._lock:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_fp16, cache_enabled=False):
                model.record_chapter_step(frames, state)

    @torch.inference_mode()
    def decode_chapter_summary(self, model_key: str, state: Any) -> str:
        model = self.get_model(model_key)
        if isinstance(model, OnlineLVCV2PureScratch):
            if self.v2_bpe is None:
                return ""
            with self._lock:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_fp16, cache_enabled=False):
                    return model.decode_chapter_from_state(
                        state, self.v2_bpe, beam_size=3, max_words=32, grounded_decode=True
                    )
        if not isinstance(model, OnlineLVCChapterScratch):
            return ""
        v_obj = self.chapter_vocab or self.vocab
        with self._lock:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                return model.decode_chapter_from_state(state, v_obj, beam_size=3, max_words=28)

    @torch.inference_mode()
    def caption_person_regions(
        self,
        frames_rgb_u8: np.ndarray,
        people: list[dict[str, Any]],
        model_key: str = "online_lvc_v2_purescratch",
    ) -> list[dict[str, Any]]:
        """Generate one temporal caption for each detector-aligned person crop."""
        if not people:
            return []
        people = people[:6]
        clips = prepare_person_clips(
            frames_rgb_u8,
            [person["box"] for person in people],
            frames_per_segment=self.cfg.frames_per_segment,
        )
        return self.caption_person_clips(clips, people, model_key)

    @torch.inference_mode()
    def caption_person_clips(self, clips, people, model_key):
        model = self.get_model(model_key)
        if not isinstance(model, (OnlineLVCChapterScratch, OnlineLVCV2PureScratch)):
            return merge_person_predictions(people, [])

        batch = (
            torch.from_numpy(np.ascontiguousarray(clips))
            .to(self.device, non_blocking=True)
            .permute(0, 1, 4, 2, 3)
            .float()
            / 127.5
            - 1.0
        )
        if isinstance(model, OnlineLVCV2PureScratch):
            if self.v2_bpe is None:
                return merge_person_predictions(people, [])
            with self._lock:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_fp16, cache_enabled=False):
                    predictions = model.predict_sentences(
                        batch,
                        self.v2_bpe,
                        beam_size=1,
                        max_words=28,
                        act_threshold=0.0,
                        input_mode=1,
                        grounded_decode=True,
                    )
            return merge_person_predictions(people, predictions)
        vocab = self.chapter_vocab or self.vocab
        with self._lock:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                # A confirmed person remains captionable when stationary. The scene
                # activity gate measures motion, not whether a person is visible.
                predictions = model.predict_sentences(batch, vocab, beam_size=1, max_words=28, act_threshold=0.0)
        return merge_person_predictions(people, predictions)

    @torch.inference_mode()
    def _infer_clip_internal(
        self,
        frames_rgb_u8: np.ndarray,
        model_key: str | None = None,
        multi_region: bool = True,
        mp_pipeline: ZeroPretrainMultiRegionPipeline | None = None,
        reset_tracker: bool = True,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
        chapter_state: OnlineChapterStreamState | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None]:
        key = model_key or self.default_model
        model = self.get_model(key)

        if frames_rgb_u8.ndim != 4 or frames_rgb_u8.shape[-1] != 3:
            raise ValueError(f"Expected (T, H, W, 3) RGB uint8 clip, got {frames_rgb_u8.shape}")
        if frames_rgb_u8.shape[0] != self.cfg.frames_per_segment:
            idx = np.linspace(0, frames_rgb_u8.shape[0] - 1, self.cfg.frames_per_segment).round().astype(int)
            frames_rgb_u8 = frames_rgb_u8[idx]
        if frames_rgb_u8.shape[1] != 224 or frames_rgb_u8.shape[2] != 224:
            frames_rgb_u8 = np.stack(
                [cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR) for f in frames_rgb_u8], axis=0
            )

        mp_info: dict[str, Any] | None = None
        clip_batch = [frames_rgb_u8]
        if multi_region:
            pipe = mp_pipeline or self._shared_mp
            mp_info = pipe.analyze_clip(frames_rgb_u8, reset_tracker=reset_tracker)
            for cl in mp_info["clusters"]:
                clip_batch.append(cl["crop_frames"])

        x_batch = (
            torch.from_numpy(np.ascontiguousarray(np.stack(clip_batch, axis=0)))
            .to(self.device, non_blocking=True)
            .permute(0, 1, 4, 2, 3)
            .float()
            / 127.5
            - 1.0
        )

        # --- Hot-Swap Branch: OnlineLVC-V2-PureScratch & Run 020 OnlineLVCChapterScratch (same JSON contract!) ---
        if isinstance(model, (OnlineLVCChapterScratch, OnlineLVCV2PureScratch)):
            is_v2 = isinstance(model, OnlineLVCV2PureScratch)
            v_obj = self.v2_bpe if is_v2 else (self.chapter_vocab or self.vocab)
            amp_dtype = torch.bfloat16 if is_v2 else torch.float16
            with self._lock:
                if self.device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_fp16, cache_enabled=False):
                    if chapter_state is not None:
                        if is_v2:
                            step_res = model.step_causal_stream(
                                x_batch[:1], chapter_state, v_obj, beam_size=1, record_chapter=False, grounded_decode=True
                            )
                        else:
                            step_res = model.step_causal_stream(
                                x_batch[:1], chapter_state, v_obj, beam_size=1, record_chapter=False
                            )
                    else:
                        if is_v2:
                            s0 = model.predict_sentences(x_batch[:1], v_obj, beam_size=1, grounded_decode=True)[0]
                        else:
                            s0 = model.predict_sentences(x_batch[:1], v_obj, beam_size=1)[0]
                        step_res = {**s0, "start_prob": 0.0, "end_prob": 0.0, "shift_prob": 0.0, "boundary_prob": 0.0}
                    if x_batch.shape[0] > 1:
                        if is_v2:
                            cluster_preds = model.predict_sentences(
                                x_batch[1:], v_obj, beam_size=1, max_words=16, input_mode=1, grounded_decode=True
                            )
                        else:
                            cluster_preds = model.predict_sentences(x_batch[1:], v_obj, beam_size=1, max_words=16)
                    else:
                        cluster_preds = []
                if self.device == "cuda":
                    torch.cuda.synchronize()
                model_ms = (time.perf_counter() - t0) * 1000.0

            raw_cap = str(step_res["caption"]).strip()
            act_p = float(step_res["active_prob"])
            sil_p = float(step_res["silence_prob"])
            peak_gap = float(step_res["motion_stats"][1]) if len(step_res.get("motion_stats", [])) >= 2 else 0.0
            zoom_conf = float(step_res["motion_stats"][2]) if len(step_res.get("motion_stats", [])) >= 3 else 0.0
            roi_box = step_res["roi_box"]

            reg_cnt = mp_info["region_count"] if mp_info is not None else 0
            # Pure-physics Zero-Pretrain Silence Guard:
            # Preserve high-confidence (`act_p >= 0.78`) wide-angle neural detections (e.g. distant MEVA/MPII actors
            # smaller than EMA blob area) unless frames are literally static (`peak_gap < 0.004`).
            true_sensor_static = (peak_gap < 0.004) or (
                (peak_gap < self.motion_silence_thresh) and (not multi_region or reg_cnt == 0) and act_p < 0.78
            )
            weak_diffuse_noise = (
                multi_region and reg_cnt == 0 and act_p < 0.68 and (peak_gap < 0.14 or zoom_conf < 0.015)
            )
            motion_static = true_sensor_static or weak_diffuse_noise
            motion_override = bool(motion_static and raw_cap.lower() != "silence")
            is_silence = bool(step_res["is_silence"] or motion_override)
            final_cap = "silence" if is_silence else raw_cap
            # Map free sentence to closest canonical label for backwards-compatible UI badges
            low_c = final_cap.lower()
            mapped_act = "silence" if is_silence else next((lb for lb in LABELS if lb[:4] in low_c), "walking")
            final_conf = float(max(sil_p, 1.0 - peak_gap * 5.0)) if motion_override else float(act_p if not is_silence else sil_p)

            mp_payload: dict[str, Any] = {"enabled": False, "region_count": 0, "clusters": [], "tracks": []}
            if mp_info is not None:
                cluster_outs = []
                for ci, cl in enumerate(mp_info["clusters"]):
                    cr = cluster_preds[ci] if ci < len(cluster_preds) else {"caption": "silence", "silence_prob": 1.0}
                    c_cap = str(cr["caption"]).strip()
                    c_sil = float(cr["silence_prob"])
                    cluster_outs.append(
                        {
                            "cluster_id": cl["cluster_id"],
                            "member_ids": cl["member_ids"],
                            "raw_box": cl["raw_box"],
                            "crop_box": cl["crop_box"],
                            "is_interaction": cl["is_interaction"],
                            "motion_energy": cl["motion_energy"],
                            "action": c_cap,
                            "action_vi": "No notable activity" if c_cap.lower() == "silence" else c_cap,
                            "is_silence": c_cap.lower() == "silence",
                            "active_prob": round(1.0 - c_sil, 3),
                        }
                    )
                mp_payload = {
                    "enabled": True,
                    "detector_backend": mp_info["detector_backend"],
                    "region_count": mp_info["region_count"],
                    "cluster_count": len(cluster_outs),
                    "detect_ms": mp_info["detect_ms"],
                    "tracks": mp_info["tracks"],
                    "clusters": cluster_outs,
                }

            total_ms = model_ms + (mp_info["detect_ms"] if mp_info is not None else 0.0)
            ranked = [
                {"label": lbl, "label_vi": lbl.capitalize(), "prob": round(act_p if lbl == mapped_act else (1.0 - act_p) / 5.0, 4)}
                for lbl in LABELS
            ]
            ranked.sort(key=lambda item: item["prob"], reverse=True)
            output = {
                "model_key": key,
                "zero_pretrain": True,
                "action": mapped_act,
                "caption": final_cap,
                "action_vi": "Quiet scene — no notable motion" if is_silence else final_cap,
                "raw_model_action": raw_cap,
                "motion_silence_override": motion_override,
                "is_silence": is_silence,
                "confidence": round(float(np.clip(final_conf, 0.0, 1.0)), 4),
                "active_prob": round(act_p, 4),
                "silence_prob": round(sil_p, 4),
                "boundary_prob": round(float(step_res.get("boundary_prob", 0.0)), 4),
                "start_prob": round(float(step_res.get("start_prob", 0.0)), 4),
                "end_prob": round(float(step_res.get("end_prob", 0.0)), 4),
                "shift_prob": round(float(step_res.get("shift_prob", 0.0)), 4),
                "closed_top1": ranked[0]["label"],
                "closed_probs": ranked,
                "motion_roi_box": roi_box,
                "motion_roi_boxes_all": step_res.get("roi_boxes_all", [roi_box]),
                "motion_peak_gap": round(peak_gap, 4),
                "motion_zoom_conf": round(zoom_conf, 4),
                "top_verbs": step_res.get("top_verbs", []),
                "top_objects": step_res.get("top_objects", []),
                "top_verbs_scored": step_res.get("top_verbs_scored", []),
                "top_objects_scored": step_res.get("top_objects_scored", []),
                "explainability": {
                    "motion_roi_box": roi_box,
                    "motion_roi_boxes_all": step_res.get("roi_boxes_all", [roi_box]),
                    "motion_peak_gap": round(peak_gap, 4),
                    "motion_zoom_conf": round(zoom_conf, 4),
                    "boundary_prob": round(float(step_res.get("boundary_prob", 0.0)), 4),
                    "start_prob": round(float(step_res.get("start_prob", 0.0)), 4),
                    "end_prob": round(float(step_res.get("end_prob", 0.0)), 4),
                    "shift_prob": round(float(step_res.get("shift_prob", 0.0)), 4),
                    "active_prob": round(act_p, 4),
                    "top_verbs": step_res.get("top_verbs_scored")
                    or [{"label": v, "prob": None} for v in step_res.get("top_verbs", [])],
                    "top_objects": step_res.get("top_objects_scored")
                    or [{"label": o, "prob": None} for o in step_res.get("top_objects", [])],
                },
                "pure_pytorch": is_v2,
                "latency_ms": round(total_ms, 2),
                "model_latency_ms": round(model_ms, 2),
                "fps_equiv": round(1000.0 / max(1e-3, total_ms), 1),
                "multi_region": mp_payload,
            }
            return output, chapter_state.mem_tokens if chapter_state else None, chapter_state.mem_weights if chapter_state else None

        # Pad/broadcast previous OnlineTokenMemory only for global stream (index 0) when batch > 1
        use_mem_t = prev_memory if (prev_memory is not None and x_batch.shape[0] == 1) else None
        use_mem_w = prev_weights if (prev_weights is not None and x_batch.shape[0] == 1) else None

        with self._lock:
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                pred = model.predict_segments(
                    x_batch, self.vocab, prev_memory=use_mem_t, prev_weights=use_mem_w
                )
                bos = torch.ones((1, 1), dtype=torch.long, device=self.device)
                best_q = pred["fg_logits"][0:1].argmax(dim=-1)
                best_ctx = pred["cap_context"][0:1, best_q[0]]
                first_logits = model.caption_logits(best_ctx, bos)[0, 0].float()
                probs6 = F.softmax(first_logits[self.label_ids], dim=-1).cpu().tolist()
            if self.device == "cuda":
                torch.cuda.synchronize()
            model_ms = (time.perf_counter() - t0) * 1000.0

            _, motion_stats, roi_boxes = extract_motion_roi_clip(x_batch[:1])
            roi_box = [round(float(v), 4) for v in roi_boxes[0].cpu().tolist()]
            peak_gap = float(motion_stats[0, 1].cpu())
            zoom_conf = float(motion_stats[0, 2].cpu())

        res0 = pred["results"][0]
        raw_cap = str(res0["top_caption"]).strip().lower()
        sil_p = float(res0["silence_prob"])
        act_p = float(max(0.0, min(1.0, 1.0 - sil_p)))
        ranked = sorted(
            [{"label": lbl, "label_vi": VI_LABELS[lbl], "prob": round(float(p), 4)} for lbl, p in zip(LABELS, probs6)],
            key=lambda item: item["prob"],
            reverse=True,
        )

        # Pure-physics Zero-Pretrain Silence Guard: if pixel motion is truly static AND 0 motion blobs -> silence
        reg_cnt = mp_info["region_count"] if mp_info is not None else 0
        motion_static = (peak_gap < self.motion_silence_thresh) and (not multi_region or reg_cnt == 0)
        motion_override = bool(motion_static and raw_cap != "silence")
        final_action = "silence" if (raw_cap == "silence" or motion_override) else raw_cap
        is_silence = final_action == "silence"
        final_conf = float(max(sil_p, 1.0 - peak_gap * 5.0)) if motion_override else float(res0["top_confidence"])

        mp_payload: dict[str, Any] = {"enabled": False, "region_count": 0, "clusters": [], "tracks": []}
        if mp_info is not None:
            cluster_outs = []
            for ci, cl in enumerate(mp_info["clusters"]):
                cr = pred["results"][ci + 1]
                c_act = str(cr["top_caption"]).strip().lower()
                c_sil = float(cr["silence_prob"])
                cluster_outs.append(
                    {
                        "cluster_id": cl["cluster_id"],
                        "member_ids": cl["member_ids"],
                        "raw_box": cl["raw_box"],
                        "crop_box": cl["crop_box"],
                        "is_interaction": cl["is_interaction"],
                        "motion_energy": cl["motion_energy"],
                        "action": c_act,
                        "action_vi": VI_LABELS.get(c_act, c_act),
                        "is_silence": c_act == "silence",
                        "active_prob": round(1.0 - c_sil, 3),
                    }
                )
            mp_payload = {
                "enabled": True,
                "detector_backend": mp_info["detector_backend"],
                "region_count": mp_info["region_count"],
                "cluster_count": len(cluster_outs),
                "detect_ms": mp_info["detect_ms"],
                "tracks": mp_info["tracks"],
                "clusters": cluster_outs,
            }

        total_ms = model_ms + (mp_info["detect_ms"] if mp_info is not None else 0.0)
        new_mem_t = pred["mem_tokens"][:1].detach() if pred.get("mem_tokens") is not None else None
        new_mem_w = pred["mem_weights"][:1].detach() if pred.get("mem_weights") is not None else None

        output = {
            "model_key": key,
            "zero_pretrain": True,
            "action": final_action,
            "caption": final_action,
            "action_vi": VI_LABELS.get(final_action, final_action),
            "raw_model_action": raw_cap,
            "motion_silence_override": motion_override,
            "is_silence": is_silence,
            "confidence": round(float(np.clip(final_conf, 0.0, 1.0)), 4),
            "active_prob": round(act_p, 4),
            "silence_prob": round(sil_p, 4),
            "closed_top1": ranked[0]["label"],
            "closed_probs": ranked,
            "motion_roi_box": roi_box,
            "motion_roi_boxes_all": [roi_box],
            "motion_peak_gap": round(peak_gap, 4),
            "motion_zoom_conf": round(zoom_conf, 4),
            "boundary_prob": 0.0,
            "start_prob": 0.0,
            "end_prob": 0.0,
            "shift_prob": 0.0,
            "top_verbs": [ranked[0]["label"]] if ranked else [],
            "top_objects": [],
            "explainability": {
                "motion_roi_box": roi_box,
                "motion_roi_boxes_all": [roi_box],
                "motion_peak_gap": round(peak_gap, 4),
                "motion_zoom_conf": round(zoom_conf, 4),
                "boundary_prob": 0.0,
                "start_prob": 0.0,
                "end_prob": 0.0,
                "shift_prob": 0.0,
                "active_prob": round(act_p, 4),
                "top_verbs": [{"label": item["label"], "prob": item["prob"]} for item in ranked[:3]],
                "top_objects": [],
            },
            "latency_ms": round(total_ms, 2),
            "model_latency_ms": round(model_ms, 2),
            "fps_equiv": round(1000.0 / max(1e-3, total_ms), 1),
            "multi_region": mp_payload,
        }
        return output, new_mem_t, new_mem_w

    def analyze_clip(
        self,
        frames_rgb_u8: np.ndarray,
        model_key: str | None = None,
        multi_region: bool = True,
        reset_tracker: bool = True,
    ) -> dict[str, Any]:
        """Run one causal inference step on `(T, H, W, 3)` RGB uint8 frames."""
        out, _, _ = self._infer_clip_internal(
            frames_rgb_u8=frames_rgb_u8,
            model_key=model_key,
            multi_region=multi_region,
            reset_tracker=reset_tracker,
        )
        return out

    def analyze_video_chapters(
        self,
        video_path: str | Path,
        model_key: str | None = None,
        min_sec: float = 6.0,
        target_sec: float = 15.0,
        max_sec: float = 28.0,
        step_sec: float = 1.5,
        multi_region: bool = True,
        max_duration_sec: float | None = None,
    ) -> dict[str, Any]:
        """Process a video sequentially (strictly causal) and emit `scene_popup` + flexible ~15s `chapter_summary` events."""
        key = model_key or self.default_model
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {vpath}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Sample ~5.33 frames/sec so 8 frames cover ~1.5s causal segment cleanly
        target_sample_fps = max(3.0, min(fps, self.cfg.frames_per_segment / max(0.5, step_sec)))
        stride = max(1, int(round(fps / target_sample_fps)))

        session = CameraStreamSession(
            engine=self,
            camera_id=vpath.stem,
            model_key=key,
            min_sec=min_sec,
            target_sec=target_sec,
            max_sec=max_sec,
            step_sec=step_sec,
            multi_region=multi_region,
            window_frames=self.cfg.frames_per_segment,
        )

        events: list[dict[str, Any]] = []
        timeline: list[dict[str, Any]] = []
        latencies: list[float] = []
        t_start = time.perf_counter()
        frame_idx = 0

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                t_sec = frame_idx / fps
                if max_duration_sec is not None and t_sec > float(max_duration_sec):
                    break
                if frame_idx % stride == 0:
                    step_res = session.push_frame(frame_bgr, timestamp_sec=t_sec)
                    if step_res["inferred"]:
                        ms = step_res["micro_step"]
                        latencies.append(float(ms["latency_ms"]))
                        timeline.append(ms)
                        if step_res["chapter_summary"] is not None:
                            events.append(step_res["chapter_summary"])
                        if step_res["scene_popup"] is not None:
                            events.append(step_res["scene_popup"])
                frame_idx += 1
        finally:
            cap.release()

        duration_sec = frame_idx / fps
        if max_duration_sec is not None:
            duration_sec = min(duration_sec, float(max_duration_sec))
        flushed = session.flush(end_sec=duration_sec)
        if flushed["chapter_summary"] is not None:
            events.append(flushed["chapter_summary"])

        total_proc_sec = time.perf_counter() - t_start
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        return {
            "meta": {
                "source": vpath.name,
                "model_key": key,
                "zero_pretrain": True,
                "detector_backend": "causal_motion_blob_ema_zero_pretrain",
                "fps": round(fps, 2),
                "resolution": f"{width}x{height}",
                "decoded_frames": frame_idx,
                "duration_sec": round(duration_sec, 1),
                "chapter_config": {
                    "min_sec": min_sec,
                    "target_sec": target_sec,
                    "max_sec": max_sec,
                    "step_sec": step_sec,
                },
            },
            "events": events,
            "chapters": flushed["chapters"],
            "timeline": timeline,
            "stats": {
                "steps": len(timeline),
                "chapters_count": len(flushed["chapters"]),
                "popups_count": sum(1 for e in events if e.get("event_type") == "scene_popup"),
                "avg_step_latency_ms": round(avg_lat, 2),
                "total_process_sec": round(total_proc_sec, 2),
                "realtime_speedup_x": round(duration_sec / max(1e-3, total_proc_sec), 2),
            },
        }

    # --- Stateful multi-camera session management for BE/FE live streams ---
    def create_session(
        self,
        camera_id: str,
        model_key: str | None = None,
        min_sec: float = 6.0,
        target_sec: float = 15.0,
        max_sec: float = 28.0,
        step_sec: float = 1.5,
        multi_region: bool = True,
    ) -> CameraStreamSession:
        key = model_key or self.default_model
        if key not in self.available_ckpts:
            raise KeyError(f"Unknown model '{key}'. Available: {list(self.available_ckpts.keys())}")
        sess = CameraStreamSession(
            engine=self,
            camera_id=camera_id,
            model_key=key,
            min_sec=min_sec,
            target_sec=target_sec,
            max_sec=max_sec,
            step_sec=step_sec,
            multi_region=multi_region,
        )
        self._sessions[camera_id] = sess
        return sess

    def get_or_create_session(self, camera_id: str, **kwargs) -> CameraStreamSession:
        if camera_id not in self._sessions:
            return self.create_session(camera_id, **kwargs)
        return self._sessions[camera_id]

    def close_session(self, camera_id: str) -> dict[str, Any] | None:
        sess = self._sessions.pop(camera_id, None)
        if sess is None:
            return None
        return sess.flush()
