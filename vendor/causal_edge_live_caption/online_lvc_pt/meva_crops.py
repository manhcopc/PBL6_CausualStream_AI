"""MEVA KPF person-box parsing, 13%-padded square tube cropping, detector matching, and trajectory features.

Pure Python and NumPy only (no pretrained model imports). Implements the person-crop geometry
specified in `docs/DE_XUAT_HUONG_A_PRETRAIN.md` §2 (union box over event window, +13% margin,
squared, cropped from full-resolution frame) and detector recall evaluation for Stage 2 N0/N1.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import yaml

from scripts.fetch_meva_kf1_subset import LABELS

MIN_EVENT_FRAMES = 8
DEFAULT_NUM_FRAMES = 8
DEFAULT_PAD_RATIO = 0.13
_GEOM_RX = re.compile(r"'g0': '(-?\d+) (-?\d+) (-?\d+) (-?\d+)'.*?'id1': (\d+).*?'ts0': (\d+)")


def sample_frame_indices(lo: int, hi: int, n_frames: int = DEFAULT_NUM_FRAMES) -> list[int]:
    """Deterministic `n_frames` evenly spaced integer indices inside inclusive `[lo, hi]`."""
    if hi < lo:
        raise ValueError(f"invalid frame interval [{lo}, {hi}]")
    return [int(x) for x in np.linspace(lo, hi, n_frames, dtype=np.int64)]


def parse_kpf_person_ids(types_text: str) -> set[int]:
    """Extract all track `id1` labeled as `person` from a Kitware `*.types.yml` blob."""
    person_ids: set[int] = set()
    for row in yaml.safe_load(types_text) or []:
        t = row.get("types") if isinstance(row, dict) else None
        if not t:
            continue
        cset = t.get("cset3") or {}
        if any(str(k).lower() == "person" and float(v) > 0 for k, v in cset.items()):
            person_ids.add(int(t["id1"]))
    return person_ids


def parse_kpf_geom_fast(geom_text: str, keep_ids: set[int] | None = None) -> dict[int, dict[int, list[int]]]:
    """Fast regex parser for Kitware `*.geom.yml` -> `{id1: {ts0: [x1, y1, x2, y2]}}`."""
    boxes: dict[int, dict[int, list[int]]] = {}
    for m in _GEOM_RX.finditer(geom_text):
        tid = int(m.group(5))
        if keep_ids is not None and tid not in keep_ids:
            continue
        ts = int(m.group(6))
        boxes.setdefault(tid, {})[ts] = [int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))]
    return boxes


def _nearest_box_at_frame(track_boxes: dict[int, list[int]], target_ts: int, lo: int, hi: int) -> list[int] | None:
    if target_ts in track_boxes:
        return track_boxes[target_ts]
    in_span = [ts for ts in track_boxes if lo <= ts <= hi]
    if not in_span:
        return None
    best_ts = min(in_span, key=lambda ts: (abs(ts - target_ts), ts))
    return track_boxes[best_ts]


def union_boxes(boxes: Sequence[Sequence[float]]) -> list[float]:
    """Axis-aligned union `[min x1, min y1, max x2, max y2]` of non-empty boxes."""
    if not boxes:
        raise ValueError("union_boxes requires at least one box")
    x1 = min(float(b[0]) for b in boxes)
    y1 = min(float(b[1]) for b in boxes)
    x2 = max(float(b[2]) for b in boxes)
    y2 = max(float(b[3]) for b in boxes)
    return [x1, y1, x2, y2]


def extract_video_events_with_boxes(
    activities_text: str,
    types_text: str,
    geom_text: str,
    n_frames: int = DEFAULT_NUM_FRAMES,
) -> list[dict[str, Any]]:
    """Parse one MEVA video's KPF blobs into labeled events with sampled frames and GT person boxes."""
    person_ids = parse_kpf_person_ids(types_text)
    if not person_ids:
        return []
    boxes_by_id = parse_kpf_geom_fast(geom_text, keep_ids=person_ids)
    events: list[dict[str, Any]] = []
    for row in yaml.safe_load(activities_text) or []:
        act = row.get("act") if isinstance(row, dict) else None
        if not act or act.get("src_status", "good") != "good":
            continue
        act_pids = [int(a["id1"]) for a in act.get("actors", []) if int(a["id1"]) in person_ids]
        if not act_pids:
            continue
        for name, val in (act.get("act2") or {}).items():
            if name not in LABELS or float(val) <= 0:
                continue
            for idx, span in enumerate(act.get("timespan") or []):
                lo, hi_ex = map(int, span["tsr0"])
                hi = hi_ex - 1
                if lo < 0 or hi_ex - lo < MIN_EVENT_FRAMES:
                    continue
                frame_ids = sample_frame_indices(lo, hi, n_frames)
                frame_boxes: list[list[float]] = []
                valid_frame_boxes: list[list[float]] = []
                for ts in frame_ids:
                    at_ts = [b for pid in act_pids if (b := _nearest_box_at_frame(boxes_by_id.get(pid, {}), ts, lo, hi))]
                    if at_ts:
                        ub = union_boxes(at_ts)
                        frame_boxes.append(ub)
                        valid_frame_boxes.append(ub)
                    else:
                        frame_boxes.append([0.0, 0.0, 0.0, 0.0])
                if not valid_frame_boxes:
                    continue
                tube = union_boxes(valid_frame_boxes)
                # Fill any missing individual frame slot with the event's union tube so every frame has a box.
                filled_boxes = [b if (b[2] > b[0] and b[3] > b[1]) else list(tube) for b in frame_boxes]
                events.append({
                    "event_id": f"{act['id2']}_{idx}",
                    "label": name,
                    "lo": lo,
                    "hi": hi,
                    "frame_indices": frame_ids,
                    "gt_frame_boxes": [[round(v, 1) for v in b] for b in filled_boxes],
                    "gt_tube_box": [round(v, 1) for v in tube],
                    "n_person_actors": len(act_pids),
                })
    return events


def square_padded_box(
    box: Sequence[float],
    img_w: int,
    img_h: int,
    pad_ratio: float = DEFAULT_PAD_RATIO,
) -> tuple[int, int, int, int]:
    """Expand `box` by `pad_ratio` (default 13%), square around center, and clamp to `[0, img_w] x [0, img_h]`."""
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    x1, x2 = max(0.0, min(x1, img_w - 1.0)), max(1.0, min(x2, float(img_w)))
    y1, y2 = max(0.0, min(y1, img_h - 1.0)), max(1.0, min(y2, float(img_h)))
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side_i = max(1, min(min(img_w, img_h), round(max(bw, bh) * (1.0 + pad_ratio))))
    ix1 = max(0, min(round(cx - 0.5 * side_i), img_w - side_i))
    iy1 = max(0, min(round(cy - 0.5 * side_i), img_h - side_i))
    return ix1, iy1, ix1 + side_i, iy1 + side_i


def crop_frame_rgb(frame_u8: np.ndarray, box: Sequence[float], pad_ratio: float = DEFAULT_PAD_RATIO) -> np.ndarray:
    """Crop full-resolution `[H, W, 3]` RGB frame using `square_padded_box`."""
    h, w = frame_u8.shape[:2]
    x1, y1, x2, y2 = square_padded_box(box, w, h, pad_ratio=pad_ratio)
    return np.ascontiguousarray(frame_u8[y1:y2, x1:x2])


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Standard axis-aligned IoU between two `[x1, y1, x2, y2]` boxes."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def size_bucket(box: Sequence[float]) -> str:
    """Stratify person GT boxes by height in pixels (small <64, medium 64-128, large >=128)."""
    h = float(box[3]) - float(box[1])
    if h < 64.0:
        return "small"
    if h < 128.0:
        return "medium"
    return "large"


def match_detector_tube(
    gt_frame_boxes: Sequence[Sequence[float]],
    det_boxes_per_frame: Sequence[np.ndarray],
    iou_match_thresh: float = 0.3,
) -> dict[str, Any]:
    """Match detected person boxes to an event's GT frame boxes and compute per-frame recall & tube box.

    For each frame, finds the detected person box with highest IoU against the GT box.
    Records recall at IoU >= 0.5 and >= 0.3 (overall and per height bucket), and builds the
    detector-derived union tube over all matched frames (falling back to None if no frame matched).
    """
    matched_boxes: list[list[float] | None] = []
    ious: list[float] = []
    recall_counts = {
        "total": 0, "hit_05": 0, "hit_03": 0,
        "small_total": 0, "small_hit_05": 0, "small_hit_03": 0,
        "medium_total": 0, "medium_hit_05": 0, "medium_hit_03": 0,
        "large_total": 0, "large_hit_05": 0, "large_hit_03": 0,
    }
    for gt_b, dets in zip(gt_frame_boxes, det_boxes_per_frame):
        best_iou, best_box = 0.0, None
        for d in dets:
            ov = box_iou(gt_b, d)
            if ov > best_iou:
                best_iou, best_box = ov, [float(x) for x in d[:4]]
        ious.append(best_iou)
        bkt = size_bucket(gt_b)
        recall_counts["total"] += 1
        recall_counts[f"{bkt}_total"] += 1
        if best_iou >= 0.5:
            recall_counts["hit_05"] += 1
            recall_counts[f"{bkt}_hit_05"] += 1
        if best_iou >= 0.3:
            recall_counts["hit_03"] += 1
            recall_counts[f"{bkt}_hit_03"] += 1
        matched_boxes.append(best_box if (best_box is not None and best_iou >= iou_match_thresh) else None)

    valid = [b for b in matched_boxes if b is not None]
    tube = union_boxes(valid) if valid else None
    filled = [b if b is not None else (list(tube) if tube is not None else [0.0, 0.0, 0.0, 0.0]) for b in matched_boxes]
    return {
        "det_tube_box": tube,
        "det_frame_boxes": filled,
        "det_matched": [b is not None for b in matched_boxes],
        "event_matched": tube is not None,
        "frame_ious": ious,
        "recall_counts": recall_counts,
    }


def trajectory_features(boxes: Sequence[Sequence[float]], img_w: int, img_h: int) -> np.ndarray:
    """Compute causal [T, 8] normalized box kinematics: [cx, cy, w, h, dcx, dcy, dw, dh] (t=0 delta is 0)."""
    w_f, h_f = max(1.0, float(img_w)), max(1.0, float(img_h))
    t_len = len(boxes)
    out = np.zeros((t_len, 8), dtype=np.float32)
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if x2 <= x1 or y2 <= y1:
            continue
        out[i, 0] = 0.5 * (x1 + x2) / w_f
        out[i, 1] = 0.5 * (y1 + y2) / h_f
        out[i, 2] = (x2 - x1) / w_f
        out[i, 3] = (y2 - y1) / h_f
    if t_len > 1:
        # Causal backward difference: step t uses only step t and step t - 1.
        out[1:, 4:8] = out[1:, 0:4] - out[:-1, 0:4]
    return out


def merge_recall_counts(items: Iterable[dict[str, int]]) -> dict[str, Any]:
    """Aggregate recall counts across events/videos and compute recall rates."""
    keys = (
        "total", "hit_05", "hit_03",
        "small_total", "small_hit_05", "small_hit_03",
        "medium_total", "medium_hit_05", "medium_hit_03",
        "large_total", "large_hit_05", "large_hit_03",
    )
    agg = {k: 0 for k in keys}
    for row in items:
        for k in keys:
            agg[k] += int(row.get(k, 0))
    rates = {
        "recall_05": round(agg["hit_05"] / max(1, agg["total"]), 4),
        "recall_03": round(agg["hit_03"] / max(1, agg["total"]), 4),
        "small_recall_05": round(agg["small_hit_05"] / max(1, agg["small_total"]), 4),
        "medium_recall_05": round(agg["medium_hit_05"] / max(1, agg["medium_total"]), 4),
        "large_recall_05": round(agg["large_hit_05"] / max(1, agg["large_total"]), 4),
    }
    return {"counts": agg, "rates": rates}
