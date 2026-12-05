"""Stage 3 Infrastructure: Clean 2-stage ByteTrack-style strictly causal multi-person tracker (0 AGPL).

Pure NumPy + SciPy (`linear_sum_assignment`) implementation following ByteTrack's 2-stage association
(high-confidence detections first, then low-confidence recovery for brief occlusions) with a simple
causal constant-velocity box predictor. All track state lives strictly in memory during a session
and is never persisted to disk (DE_XUAT_HUONG_A_PRETRAIN.md §0.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from online_lvc_pt.meva_crops import box_iou


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1)], dtype=np.float32)


def _cxcywh_to_xyxy(st: np.ndarray) -> np.ndarray:
    cx, cy, w, h = float(st[0]), float(st[1]), max(1.0, float(st[2])), max(1.0, float(st[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


def zone_from_box(box_xyxy: np.ndarray | list[float], img_w: int, img_h: int) -> str:
    """Map a person bounding box to a coarse, camera-agnostic spatial zone label."""
    cx = 0.5 * (float(box_xyxy[0]) + float(box_xyxy[2])) / max(1.0, float(img_w))
    cy = 0.5 * (float(box_xyxy[1]) + float(box_xyxy[3])) / max(1.0, float(img_h))
    if cx < 0.12 or cx > 0.88 or cy < 0.10 or cy > 0.92:
        return "scene_edge"
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "background" if cy < 0.38 else ("foreground" if cy > 0.68 else "midground")
    return f"{horiz}_{vert}"


@dataclass
class CausalTrackState:
    track_id: int
    box_xyxy: np.ndarray
    score: float
    last_ts: float
    vel_cxcywh: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    age: int = 1
    missed: int = 0

    def predict_box(self) -> np.ndarray:
        """Strictly causal 1-step constant-velocity box prediction."""
        cur = _xyxy_to_cxcywh(self.box_xyxy)
        pred = cur + self.vel_cxcywh * (0.7 ** self.missed)
        pred[2:] = np.maximum(pred[2:], 2.0)
        return _cxcywh_to_xyxy(pred)

    def update(self, box_xyxy: np.ndarray, score: float, ts: float, alpha: float = 0.6) -> None:
        prev = _xyxy_to_cxcywh(self.box_xyxy)
        curr = _xyxy_to_cxcywh(box_xyxy)
        obs_vel = curr - prev
        self.vel_cxcywh = alpha * obs_vel + (1.0 - alpha) * self.vel_cxcywh
        self.box_xyxy = np.asarray(box_xyxy, dtype=np.float32)
        self.score = float(score)
        self.last_ts = float(ts)
        self.hits += 1
        self.age += 1
        self.missed = 0


def _iou_matrix(tracks: list[CausalTrackState], dets: np.ndarray) -> np.ndarray:
    if not tracks or len(dets) == 0:
        return np.zeros((len(tracks), len(dets)), dtype=np.float32)
    mat = np.zeros((len(tracks), len(dets)), dtype=np.float32)
    for i, tr in enumerate(tracks):
        pb = tr.predict_box()
        for j in range(len(dets)):
            mat[i, j] = box_iou(pb, dets[j])
    return mat


def _match_hungarian(
    tracks: list[CausalTrackState],
    dets: np.ndarray,
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or len(dets) == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))
    iou_m = _iou_matrix(tracks, dets)
    cost = 1.0 - iou_m
    row_ind, col_ind = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    u_tr = set(range(len(tracks)))
    u_dt = set(range(len(dets)))
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if iou_m[r, c] >= iou_thresh:
            matched.append((r, c))
            u_tr.discard(r)
            u_dt.discard(c)
    return matched, sorted(u_tr), sorted(u_dt)


class CausalByteTracker:
    """Strictly causal 2-stage ByteTrack-style tracker assigning anonymous session-only integer track IDs."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.20,
        iou_high: float = 0.25,
        iou_low: float = 0.15,
        max_missed: int = 12,
        min_hits: int = 1,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_high = iou_high
        self.iou_low = iou_low
        self.max_missed = max_missed
        self.min_hits = min_hits
        self._next_id = 1
        self._tracks: list[CausalTrackState] = []
        self.total_updates = 0
        self.total_matches = 0
        self.total_spawned = 0

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self.total_updates = 0
        self.total_matches = 0
        self.total_spawned = 0

    def update(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        timestamp_sec: float,
    ) -> list[dict[str, Any]]:
        """Process one frame's detections causally -> list of active matched track observations."""
        self.total_updates += 1
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        sc = np.asarray(scores, dtype=np.float32).reshape(-1)

        hi_m = sc >= self.high_thresh
        lo_m = (sc >= self.low_thresh) & (~hi_m)
        hi_boxes, hi_sc = boxes[hi_m], sc[hi_m]
        lo_boxes, lo_sc = boxes[lo_m], sc[lo_m]

        # Stage 1: match high-confidence detections to all live tracks
        m1, u_tr1, u_hi = _match_hungarian(self._tracks, hi_boxes, self.iou_high)
        matched_ids: set[int] = set()
        for ti, di in m1:
            self._tracks[ti].update(hi_boxes[di], float(hi_sc[di]), timestamp_sec)
            matched_ids.add(self._tracks[ti].track_id)
            self.total_matches += 1

        # Stage 2: match low-confidence detections to remaining unmatched tracks
        rem_tracks = [self._tracks[i] for i in u_tr1]
        m2, u_tr2_rel, _ = _match_hungarian(rem_tracks, lo_boxes, self.iou_low)
        for rel_i, di in m2:
            tr = rem_tracks[rel_i]
            tr.update(lo_boxes[di], float(lo_sc[di]), timestamp_sec)
            matched_ids.add(tr.track_id)
            self.total_matches += 1

        # Age unmatched tracks and prune expired ones
        for rel_i in u_tr2_rel:
            tr = rem_tracks[rel_i]
            tr.age += 1
            tr.missed += 1
        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]

        # Spawn new anonymous tracks from unmatched high-confidence detections
        for di in u_hi:
            tid = self._next_id
            self._next_id += 1
            tr = CausalTrackState(track_id=tid, box_xyxy=hi_boxes[di].copy(), score=float(hi_sc[di]), last_ts=timestamp_sec)
            self._tracks.append(tr)
            matched_ids.add(tid)
            self.total_spawned += 1

        active: list[dict[str, Any]] = []
        for tr in self._tracks:
            if tr.track_id in matched_ids and tr.hits >= self.min_hits:
                active.append({
                    "track_id": tr.track_id,
                    "box_xyxy": tr.box_xyxy.copy(),
                    "score": tr.score,
                    "hits": tr.hits,
                    "age": tr.age,
                })
        active.sort(key=lambda r: r["track_id"])
        return active
