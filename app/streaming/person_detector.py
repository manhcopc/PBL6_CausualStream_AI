"""CPU YOLOX and pinned PersonStream075 ByteTrack for observed person boxes.

Boxes do not establish action labels or caption accuracy. Track IDs belong to
one AI stream; the package tracker tracks generation after a lost identity.
"""

from threading import Lock

from app.inference.personstream.multi_person_tracking import PersonTracker
from app.schemas.streaming import DetectedPerson
from app.streaming.personstream_yolox import TinyPersonDetector


class PersonDetector:
    def __init__(self, model_path: str) -> None:
        import cv2
        import numpy as np

        self._detector = TinyPersonDetector(model_path)
        self._cv2 = cv2
        self._np = np
        self._trackers: dict[str, PersonTracker] = {}
        self._lock = Lock()

    def forget(self, stream_id: str) -> None:
        with self._lock:
            self._trackers.pop(stream_id, None)

    def detect(self, stream_id: str, payload: bytes, timestamp_ms: int) -> list[DetectedPerson]:
        with self._lock:
            return self._detect(stream_id, payload, timestamp_ms)

    def _detect(self, stream_id: str, payload: bytes, timestamp_ms: int) -> list[DetectedPerson]:
        image = self._cv2.imdecode(
            self._np.frombuffer(payload, dtype=self._np.uint8), self._cv2.IMREAD_COLOR
        )
        if image is None:
            raise ValueError("Invalid image for person detector")
        boxes, scores = self._detector.detect(image, score_threshold=0.05)
        height, width = image.shape[:2]
        tracker = self._trackers.get(stream_id)
        if tracker is None:
            tracker = PersonTracker(stream_id, rate=5, lost_seconds=2, appearance_guard=True)
            self._trackers[stream_id] = tracker
        observed = tracker.update_frame(boxes, scores, timestamp_ms / 1000, image)
        result = []
        for person in observed:
            normalized = tuple(float(value) for value in self._np.clip(
                self._np.asarray(person.box) / self._np.array([width, height, width, height]), 0, 1
            ))
            if normalized[0] >= normalized[2] or normalized[1] >= normalized[3]:
                continue
            result.append(DetectedPerson(
                track_id=f"P{person.actor.track_id}", generation=person.actor.generation,
                bbox=normalized,
                bbox_timestamp_ms=timestamp_ms,
            ))
        return result
