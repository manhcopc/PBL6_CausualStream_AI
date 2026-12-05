"""Frame-push adapter for the pinned causal-edge live pipeline.

Upstream's demo owns VideoCapture and one global session. This adapter keeps its
models shared while each CausalStream session owns an independent tracker and
causal history. It never reads a video path or exposes the upstream demo API.
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

VENDOR_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "causal_edge_live_caption"
REQUIRED_FILES = (
    "output/pt_n1_part_a/N1_PART_A_REPORT.json",
    "output/pt_n1_part_a/r1a_app_temporal_causal.pt",
    "output/pt_n1_part_a/r1a_traj_only_ema.pt",
    "output/pt_n2/r2_late_gated_det.pt",
    "output/pt_n2/r3_causal_temporal_det.pt",
    "output/pt_n3/r4_causal_trained.pt",
    "output/pt_stage3/c2_event_captioner.pt",
    "output/pt_c1/main_s22/best.pt",
    "output/pt_c1/main_s22/pure_bpe_vocab.json",
    "output/pt_e8/train_vocab.json",
    "output/pt_n4/c1_person_gpt2/best.pt",
)


def assets_available() -> bool:
    return all((VENDOR_ROOT / name).is_file() for name in REQUIRED_FILES)


@dataclass
class EdgeStream:
    tracker: Any
    histories: dict[int, Any] = field(default_factory=dict)
    context_histories: dict[int, list[Any]] = field(default_factory=dict)
    object_histories: dict[int, Counter[str]] = field(default_factory=dict)
    person_caption_cache: dict[int, tuple[str, str]] = field(default_factory=dict)
    emitted_person_captions: dict[int, str] = field(default_factory=dict)
    full_features: list[Any] = field(default_factory=list)
    full_times: list[float] = field(default_factory=list)
    last_clip_ms: int = -1
    last_scene_ms: int = -1
    last_timestamp_ms: int = -1
    last_frame_index: int = -1
    scene_caption: str = ""
    people_details: dict[int, dict[str, Any]] = field(default_factory=dict)


class CausalEdgeLiveRuntime:
    def __init__(self, device: str, max_active_tracks: int = 4) -> None:
        self.device = device
        self.max_active_tracks = max_active_tracks
        self.engine: Any = None
        self.streams: dict[str, EdgeStream] = {}

    def load(self) -> None:
        if not assets_available():
            raise FileNotFoundError("Causal-edge live checkpoints or metadata are missing")
        if str(VENDOR_ROOT) not in sys.path:
            sys.path.insert(0, str(VENDOR_ROOT))
        from scripts.download_weights import WEIGHTS
        from scripts.run_pt_live_demo import LiveDemoEngine

        for item in WEIGHTS:
            if item["preset"] != "live":
                continue
            path = VENDOR_ROOT / str(item["rel_path"])
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Causal-edge checkpoint failed SHA-256: {path.name}")
        self.engine = LiveDemoEngine(device=self.device)
        self.engine.pipe.max_active_tracks = self.max_active_tracks

    def initialize_session(self, session_id: str) -> None:
        from online_lvc_pt.infra.tracker_causal import CausalByteTracker

        self.streams[session_id] = EdgeStream(tracker=CausalByteTracker())

    def release_session(self, session_id: str) -> None:
        self.streams.pop(session_id, None)

    def close(self) -> None:
        self.streams.clear()
        if self.engine is not None:
            self.engine.stop()
        self.engine = None

    def process_frame(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch
        from online_lvc_pt.infra.clip_encoder import preprocess_frames
        from online_lvc_pt.infra.tracker_causal import zone_from_box
        from online_lvc_pt.live_pipeline import _preprocess_crop_gpu, _TrackHistory
        from online_lvc_pt.meva_crops import DEFAULT_PAD_RATIO, square_padded_box
        from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES
        from online_lvc_pt.r3_attributes import (
            R3_CARRY_ATTRS,
            extract_upper_clothing_color_from_crop,
        )
        from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects

        if self.engine is None or session_id not in self.streams:
            raise RuntimeError("Causal-edge session is not ready")
        state = self.streams[session_id]
        if frame_index <= state.last_frame_index or timestamp_ms <= state.last_timestamp_ms:
            raise ValueError("Frames must have increasing indices and timestamps")
        start = perf_counter()
        bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        now_sec = timestamp_ms / 1000.0
        pipe = self.engine.pipe
        det_out = pipe.detector.detect_persons_and_objects(
            rgb[None], person_threshold=0.25, object_threshold=0.30, batch_size=1
        )[0]
        active = state.tracker.update(det_out["person_boxes"], det_out["person_scores"], now_sec)
        persons: list[dict[str, Any]] = []
        for track in active:
            box = np.asarray(track["box_xyxy"], dtype=np.float64)
            norm = np.clip(box / [width, height, width, height], 0.0, 1.0)
            if norm[0] >= norm[2] or norm[1] >= norm[3]:
                continue
            track_id = int(track["track_id"])
            persons.append({
                "track_id": f"E{track_id}", "generation": 0,
                "bbox": tuple(float(value) for value in norm),
                "bbox_timestamp_ms": timestamp_ms,
                **state.people_details.get(track_id, {}),
            })

        events: list[dict[str, Any]] = []
        if state.last_clip_ms < 0 or timestamp_ms - state.last_clip_ms >= 1000:
            full_pixels = preprocess_frames(rgb[None], device=self.device).to(dtype=pipe.dtype)
            full_feature = pipe.clip_enc.encode(full_pixels)["cls"].float().cpu().numpy()[0]
            state.full_features.append(full_feature)
            state.full_times.append(now_sec)
            chosen = sorted(active, key=lambda item: -item["score"])[: self.max_active_tracks]
            if chosen:
                frame_tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                tight = [
                    _preprocess_crop_gpu(
                        frame_tensor,
                        square_padded_box(track["box_xyxy"], width, height, pad_ratio=DEFAULT_PAD_RATIO),
                        pipe.mean_t, pipe.std_t,
                    )
                    for track in chosen
                ]
                context = [
                    _preprocess_crop_gpu(
                        frame_tensor,
                        square_padded_box(track["box_xyxy"], width, height, pad_ratio=CTX_PAD_RATIO),
                        pipe.mean_t, pipe.std_t,
                    )
                    for track in chosen
                ]
                features = pipe.clip_enc.encode(torch.cat(tight + context, dim=0).to(dtype=pipe.dtype))["cls"].float().cpu().numpy()
                tick_histories = []
                for index, track in enumerate(chosen):
                    tid = int(track["track_id"])
                    history = state.histories.setdefault(tid, _TrackHistory(track_id=tid))
                    history.timestamps.append(now_sec)
                    history.boxes.append([float(v) for v in track["box_xyxy"]])
                    history.clip_cls.append(features[index])
                    history.det_valid.append(1.0)
                    history.zones.append(zone_from_box(track["box_xyxy"], width, height))
                    state.context_histories.setdefault(tid, []).append(features[index + len(chosen)])
                    nearby = state.object_histories.setdefault(tid, Counter())
                    for label in nearby_coco_objects(track["box_xyxy"], det_out):
                        nearby[label] += 1
                    x1, y1, x2, y2 = [max(0, round(float(v))) for v in track["box_xyxy"]]
                    color, _ = extract_upper_clothing_color_from_crop(rgb[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)])
                    if color != "unknown":
                        history.clothing_votes[color] += 1
                    tick_histories.append(history)

                action_probs, role_probs, carry_probs = pipe._infer_r1_r2_r3_batch(tick_histories, width, height)
                tick_number = len(state.full_times) - 1
                new_track = any(history.track_id not in state.person_caption_cache for history in tick_histories)
                if tick_number % 2 == 0 or new_track:
                    captions, _ = self.engine._decode_c1_person_batch(
                        tick_histories, state.context_histories, state.object_histories, width, height
                    )
                    for history, caption in zip(tick_histories, captions, strict=True):
                        state.person_caption_cache[history.track_id] = caption

                for index, history in enumerate(tick_histories):
                    history.r1_probs.append(action_probs[index])
                    history.r2_probs.append(role_probs[index])
                    history.r3_probs.append(carry_probs[index])
                    action_smoothed = np.mean(history.r1_probs[-3:], axis=0)
                    action_index = int(action_smoothed.argmax())
                    confidence = float(action_smoothed[action_index])
                    action = pipe.action_names[action_index] if confidence >= self.engine.action_thresh else "unknown"
                    role_index = int(role_probs[index].argmax())
                    role = R2_INTERACTION_CLASSES[role_index] if float(role_probs[index][role_index]) >= pipe.r2_unknown_thresh else "unknown"
                    carry = [name for offset, name in enumerate(R3_CARRY_ATTRS)
                             if float(carry_probs[index][offset]) >= pipe.r3_thresholds[offset]]
                    caption, clarity = state.person_caption_cache.get(history.track_id, ("", "unclear"))
                    state.people_details[history.track_id] = {
                        "action": action, "action_conf": round(confidence, 3),
                        "role": role, "carry": carry, "caption": caption, "clarity": clarity,
                    }
                    if caption and caption != state.emitted_person_captions.get(history.track_id):
                        state.emitted_person_captions[history.track_id] = caption
                        events.append({
                            "kind": "person_caption", "track_id": f"E{history.track_id}",
                            "start_ms": int(history.timestamps[0] * 1000), "end_ms": timestamp_ms,
                            "caption": caption,
                            "payload": {"track_id": f"E{history.track_id}", "action": action,
                                        "action_conf": round(confidence, 3), "role": role,
                                        "carry": carry, "clarity": clarity},
                        })

            if state.last_scene_ms < 0 or timestamp_ms - state.last_scene_ms >= 4000:
                scene, _ = self.engine._decode_c1_scene(state.full_features, state.full_times, now_sec)
                if scene and scene != state.scene_caption:
                    state.scene_caption = scene
                    events.append({
                        "kind": "scene_caption", "start_ms": timestamp_ms, "end_ms": timestamp_ms,
                        "caption": scene, "payload": {"source": "C1-ActivityNet"},
                    })
                state.last_scene_ms = timestamp_ms
            state.last_clip_ms = timestamp_ms

        # Reattach current attributes after the slower 1 Hz analysis tick.
        for person in persons:
            person.update(state.people_details.get(int(person["track_id"][1:]), {}))
        state.last_timestamp_ms = timestamp_ms
        state.last_frame_index = frame_index
        return {"persons": persons, "events": events,
                "inference_ms": round((perf_counter() - start) * 1000, 2)}

    def finalize(self, session_id: str) -> list[dict[str, Any]]:
        if self.engine is None or session_id not in self.streams:
            return []
        state = self.streams[session_id]
        events = []
        for track_id, history in sorted(state.histories.items()):
            for row in self.engine.pipe._finalize_track_rows(history):
                caption, audit = self.engine.pipe.c2_model.generate_caption(
                    row, self.engine.pipe.c2_tok, verify=True
                )
                end_ms = min(state.last_timestamp_ms, max(0, round(row.end_sec * 1000)))
                start_ms = min(end_ms, max(0, round(row.start_sec * 1000)))
                events.append({
                    "kind": "action_event", "track_id": f"E{track_id}",
                    "start_ms": start_ms, "end_ms": end_ms, "caption": caption,
                    "payload": {"track_id": f"E{track_id}", "action": row.action,
                                "action_conf": row.action_conf, "role": row.object_interaction,
                                "carry": row.carry_items, "zone": row.zone,
                                "faithful": audit.get("faithful", False)},
                })
        return events
