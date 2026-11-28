"""Pinned ByteTrack adapter returning observed detections, never ghost boxes."""

import math
from dataclasses import dataclass

import numpy as np

from .multi_actor import ActorKey


@dataclass(frozen=True)
class TrackedPerson:
    actor: ActorKey
    box: tuple
    detector_score: float
    observed_pts: float


class PersonTracker:
    def __init__(
        self,
        source_id,
        *,
        session_epoch=0,
        rate=5,
        lost_seconds=2,
        appearance_guard=False,
        appearance_limit=0.35,
    ):
        if (
            not isinstance(source_id, str)
            or not source_id
            or type(session_epoch) is not int
            or session_epoch < 0
            or not math.isfinite(rate)
            or rate <= 0
            or not math.isfinite(lost_seconds)
            or lost_seconds <= 0
            or type(appearance_guard) is not bool
            or type(appearance_limit) not in (int, float)
            or not math.isfinite(appearance_limit)
            or not 0 < appearance_limit <= 1
        ):
            raise ValueError("Source, epoch and positive tracking times required")
        from importlib.metadata import version

        if version("trackers") != "2.6.1" or version("supervision") != "0.31.3":
            raise ValueError("Pinned trackers2.6.1/supervision0.31.3 required")
        import supervision as sv
        import trackers

        self.source_id = source_id
        self.session_epoch = session_epoch
        self.rate = rate
        self.lost_seconds = lost_seconds
        self.appearance_guard, self.appearance_limit = (
            appearance_guard,
            appearance_limit,
        )
        self._sv = sv
        self._factory = trackers.ByteTrackTracker
        self._create()

    def _create(self):
        # Upstream buffer is expressed in30FPS frames, not update calls.
        self._tracker = self._factory(
            frame_rate=self.rate,
            lost_track_buffer=max(1, math.ceil(30 * self.lost_seconds)),
            track_activation_threshold=0.5,
            minimum_consecutive_frames=2,
            high_conf_det_threshold=0.5,
            minimum_iou_threshold=0.1,
        )
        self._last_pts = -1.0
        self._seen = {}
        self._generations = {}
        self._frame = None
        self._appearance_history = {}
        self.last_association_audit = []
        self._gate = None
        if self.appearance_guard:
            from .person_association import AppearanceGate

            self._gate = AppearanceGate(
                lambda: self._tracker.tracks, self.appearance_limit
            )
            self._tracker.iou = self._gate

    def update_frame(self, boxes, scores, pts, frame):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 1
        ):
            raise ValueError("Actual uint8 BGR frame required")
        self._frame = frame
        try:
            return self.update(boxes, scores, pts)
        finally:
            self._frame = None
            if self._gate is not None:
                self.last_association_audit = list(self._gate.audit)
                self._gate.end()

    def update(self, boxes, scores, pts):
        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        if (
            type(pts) not in (int, float)
            or not math.isfinite(pts)
            or pts < 0
            or pts <= self._last_pts
            or boxes.ndim != 2
            or boxes.shape[1] != 4
            or scores.shape != (len(boxes),)
            or not np.isfinite(boxes).all()
            or not np.isfinite(scores).all()
            or (boxes < 0).any()
            or (scores < 0).any()
            or (scores > 1).any()
            or (boxes[:, 2:] <= boxes[:, :2]).any()
        ):
            raise ValueError(
                "Increasing real PTS and finite observed boxes/scores required"
            )
        detections = self._sv.Detections(
            xyxy=boxes.copy(),
            confidence=scores.copy(),
            class_id=np.zeros(len(boxes), dtype=int),
        )
        if self.appearance_guard:
            if self._frame is None:
                raise ValueError("Current frame required by guarded tracker")
            h, w = self._frame.shape[:2]
            if (
                len(boxes)
                and (boxes[:, [0, 2]] > w).any()
                or len(boxes)
                and (boxes[:, [1, 3]] > h).any()
            ):
                raise ValueError("Observed boxes must lie in current frame")
            self._appearance_history = {
                i: v
                for i, v in self._appearance_history.items()
                if pts - v[1] <= self.lost_seconds
            }
            self._gate.begin(
                self._frame,
                {i: (v[0], v[2]) for i, v in self._appearance_history.items()},
                boxes,
                scores,
            )
        tracked = self._tracker.update(detections, timestamp=float(pts))
        self._last_pts = float(pts)
        result = []
        if tracked.tracker_id is None:
            return result
        for i, identifier in enumerate(tracked.tracker_id):
            identifier = int(identifier)
            if identifier < 0:
                continue
            last = self._seen.get(identifier)
            if last is not None and pts - last > self.lost_seconds:
                self._generations[identifier] = self._generations.get(identifier, 0) + 1
            self._seen[identifier] = pts
            if self._gate is not None:
                signature = self._gate.signature(tracked.xyxy[i])
                if signature is not None:
                    self._appearance_history[identifier] = (
                        signature,
                        pts,
                        tracked.xyxy[i].copy(),
                    )
            actor = ActorKey(
                self.source_id,
                self.session_epoch,
                identifier,
                self._generations.get(identifier, 0),
            )
            result.append(
                TrackedPerson(
                    actor,
                    tuple(map(float, tracked.xyxy[i])),
                    float(tracked.confidence[i]),
                    float(pts),
                )
            )
        return result

    def reset(self, session_epoch):
        if type(session_epoch) is not int or session_epoch <= self.session_epoch:
            raise ValueError("Session epoch must advance")
        self.session_epoch = session_epoch
        self._create()
