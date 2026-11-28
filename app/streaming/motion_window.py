from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageChops

from app.core.errors import ServiceError

SAMPLE_INTERVAL_MS = 500
SEGMENT_DURATION_MS = 5_000
BATCH_DURATION_MS = 3 * SEGMENT_DURATION_MS
MAX_MOTION_GAP_MS = 2_000
MOTION_PIXEL_DELTA = 18
MOTION_PIXEL_FRACTION = 0.03

Snapshot = tuple[int, bytes]


@dataclass(frozen=True)
class MotionWindow:
    start_ms: int = 0
    samples: tuple[Snapshot, ...] = ()
    thumbnail: Image.Image | None = None
    has_motion: bool = False

    def add(self, timestamp_ms: int, frame: bytes) -> tuple["MotionWindow", "MotionWindow | None"]:
        previous_ms = self.samples[-1][0] if self.samples else None
        if previous_ms is not None and timestamp_ms // SAMPLE_INTERVAL_MS == previous_ms // SAMPLE_INTERVAL_MS:
            return self, None

        try:
            with Image.open(BytesIO(frame)) as image:
                image.draft("L", (64, 36))
                thumbnail = image.resize((64, 36)).convert("L")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ServiceError("INVALID_FRAME", "Frame could not be decoded for motion detection.", 422) from exc

        motion = False
        if (
            self.thumbnail is not None and previous_ms is not None
            and timestamp_ms - previous_ms <= MAX_MOTION_GAP_MS
        ):
            histogram = ImageChops.difference(self.thumbnail, thumbnail).histogram()
            motion = sum(histogram[MOTION_PIXEL_DELTA:]) >= thumbnail.width * thumbnail.height * MOTION_PIXEL_FRACTION

        batch_start = timestamp_ms // BATCH_DURATION_MS * BATCH_DURATION_MS
        snapshot = (timestamp_ms, frame)
        if batch_start != self.start_ms:
            completed = self if self.has_motion else None
            return MotionWindow(batch_start, (snapshot,), thumbnail, motion), completed

        return MotionWindow(batch_start, (*self.samples, snapshot), thumbnail, self.has_motion or motion), None
