"""Causal 1 fps frame sampling and the per-video feature file format (no pretrained weights here).

Sampling rule: for every target time t = k / fps (k = 0, 1, ...) up to the last decoded frame, take the latest
frame whose timestamp is <= t (exact rational comparison on the stream clock, no tolerance). A target before the first frame takes the first frame and records its real
timestamp. Each file stores `times` (targets) and `frame_pts` (the frame actually used), so a consumer that only
uses features with `frame_pts <= t_emit` is causal by construction.

File: `<vid>.npz` with `cls` [T, D] fp16, `proj` [T, P] fp16, `times` [T] fp32, `frame_pts` [T] fp32, `meta` (json).
"""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


class CausalFrameSampler:
    """Streams (pts, frame) pairs in time order and emits (target_time, frame_pts, frame) at `fps`."""

    def __init__(self, fps: float = 1.0):
        self.step = 1 / Fraction(fps).limit_denominator(1000)
        self.k = 0
        self.prev: tuple[Fraction, Any] | None = None

    def _target(self) -> Fraction:
        return self.k * self.step

    def push(self, pts: float | Fraction, frame: Any) -> list[tuple[float, float, Any]]:
        """Exact comparisons (no tolerance): a frame is used for target t only if its pts <= t."""
        p = Fraction(pts)
        out: list[tuple[float, float, Any]] = []
        while self._target() < p:
            if self.prev is None:  # target before the first frame: use it, keep its real pts
                out.append((float(self._target()), float(p), frame))
            else:
                out.append((float(self._target()), float(self.prev[0]), self.prev[1]))
            self.k += 1
        self.prev = (p, frame)
        return out

    def finish(self) -> list[tuple[float, float, Any]]:
        if self.prev is None:
            return []
        out: list[tuple[float, float, Any]] = []
        while self._target() <= self.prev[0]:
            out.append((float(self._target()), float(self.prev[0]), self.prev[1]))
            self.k += 1
        return out


def decode_causal_frames(path: Path, fps: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frames [T, H, W, 3] uint8 RGB, target times [T], frame pts [T]) for one video, decoded once."""
    import av

    sampler = CausalFrameSampler(fps)
    picked: list[tuple[float, float, Any]] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = Fraction(stream.time_base) if stream.time_base else None
        rate = Fraction(stream.average_rate) if stream.average_rate else Fraction(25)
        for i, frame in enumerate(container.decode(stream)):
            # exact rational timestamp from the stream clock; decode order index only if a frame has no pts
            pts = Fraction(frame.pts) * time_base if (frame.pts is not None and time_base) else i / rate
            picked += [(t, p, f.to_ndarray(format="rgb24")) for t, p, f in sampler.push(pts, frame)]
        picked += [(t, p, f.to_ndarray(format="rgb24")) for t, p, f in sampler.finish()]
    if not picked:
        raise ValueError(f"no decodable frames in {path}")
    frames = np.stack([f for _, _, f in picked])
    return frames, np.array([t for t, _, _ in picked], np.float32), np.array([p for _, p, _ in picked], np.float32)


def save_video_features(out_dir: Path, vid: str, cls: np.ndarray, proj: np.ndarray, times: np.ndarray,
                        frame_pts: np.ndarray, meta: dict[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{vid}.npz"
    tmp = out_dir / f"{vid}.tmp{os.getpid()}.npz"
    np.savez(tmp, cls=np.asarray(cls, np.float16), proj=np.asarray(proj, np.float16),
             times=np.asarray(times, np.float32), frame_pts=np.asarray(frame_pts, np.float32),
             meta=np.array(json.dumps(meta)))
    os.replace(tmp, final)
    return final


def load_video_features(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {k: (z[k].item() if k == "meta" else z[k]) for k in z.files}
