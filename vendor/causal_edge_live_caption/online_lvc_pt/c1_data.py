"""C1 data contract: live emission points, their Live Score reference sets, and causal feature windows.

Emission points follow the live inference grid (`scripts/lvc_infer_activitynet.segment_windows`, Δt = 120 frames
at the 30 fps convention = 4 s): one sentence per segment [s, e), emitted at e. The training targets of a
segment are exactly the sentences Live Score compares it with: every ground-truth event whose tIoU with the
segment is >= 0.001 (`scripts/lvc_live_score.TIOU`). Segments overlapping no event are scored against a random
string by the toolkit, so they carry no learnable target and are skipped in training.

E5 prefix: `prev_refs` is the reference set of the previous segment of the same video (empty for the first
segment and after a segment that overlaps no event); training conditions on one of them, live inference on the
sentence the model itself emitted for the previous segment.

A feature window for emission time e contains the 1 fps frames with frame_pts <= e (causal) and target time in
(e - W, e]; `ages` = e - time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DELTA_SEC = 120 / 30.0
LS_TIOU = 0.001


def segment_windows(duration: float, step: float = DELTA_SEC) -> list[tuple[float, float]]:
    """Same grid as `scripts.lvc_infer_activitynet.segment_windows` (kept dependency-free on purpose)."""
    n = max(1, math.ceil(duration / step - 1e-6))
    return [(i * step, min(duration, (i + 1) * step)) for i in range(n)]


def lattice_elapsed(emit_time: float, step: float = DELTA_SEC) -> float:
    """Elapsed time given to the model, snapped down to the delta-t lattice: the last (partial) segment ends at
    the video duration, and feeding that raw value would tell the model where the video ends."""
    return math.floor(emit_time / step + 1e-9) * step


def tiou(a: tuple[float, float] | list[float], b: tuple[float, float] | list[float]) -> float:
    """The LVC toolkit's tIoU (also the official dense-captioning one)."""
    inter = max(0.0, min(b[1], a[1]) - max(b[0], a[0]))
    union = min(max(b[1], a[1]) - min(b[0], a[0]), b[1] - b[0] + a[1] - a[0])
    return inter / (union + 1e-8)


@dataclass(frozen=True)
class Sample:
    vid: str
    seg_start: float
    seg_end: float
    refs: tuple[str, ...]
    prev_refs: tuple[str, ...] = ()


def build_samples(ann: dict[str, dict], vids: list[str], step: float = DELTA_SEC) -> list[Sample]:
    samples: list[Sample] = []
    for vid in vids:
        a = ann.get(vid)
        if a is None:
            continue
        prev: tuple[str, ...] = ()
        for s, e in segment_windows(float(a["duration"]), step):
            refs = tuple(a["sentences"][i] for i, ts in enumerate(a["timestamps"]) if tiou((s, e), ts) >= LS_TIOU)
            if refs:
                samples.append(Sample(vid, s, e, refs, prev))
            prev = refs
    return samples


@dataclass
class FeatureBank:
    feats: dict[str, np.ndarray]
    times: dict[str, np.ndarray]
    pts: dict[str, np.ndarray]

    @classmethod
    def from_arrays(cls, data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> FeatureBank:
        return cls({v: d[0] for v, d in data.items()}, {v: d[1] for v, d in data.items()},
                   {v: d[2] for v, d in data.items()})

    @classmethod
    def from_dir(cls, root: Path, vids: list[str], key: str = "cls") -> FeatureBank:
        data = {}
        for vid in vids:
            p = Path(root) / f"{vid}.npz"
            if p.exists():
                with np.load(p, allow_pickle=False) as z:
                    data[vid] = (z[key].astype(np.float16), z["times"].astype(np.float32),
                                 z["frame_pts"].astype(np.float32))
        return cls.from_arrays(data)

    def __contains__(self, vid: str) -> bool:
        return vid in self.feats

    @property
    def dim(self) -> int:
        return int(next(iter(self.feats.values())).shape[1])


def window_features(bank: FeatureBank, vid: str, emit_time: float, window_sec: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(features [L, D], ages [L]) of the frames visible at `emit_time`; one zero frame if none is."""
    times, pts = bank.times[vid], bank.pts[vid]
    sel = np.nonzero((pts <= emit_time) & (times > emit_time - window_sec))[0]
    if sel.size == 0:
        return np.zeros((1, bank.feats[vid].shape[1]), np.float32), np.zeros(1, np.float32)
    return bank.feats[vid][sel].astype(np.float32), (emit_time - times[sel]).astype(np.float32)
