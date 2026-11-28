"""COCO localization with a full-scene pass and a magnified counter pass."""
from pathlib import Path
from threading import Lock

import numpy as np


COUNTER_VIEWS = {
    "20261030092623888_AA6127371_hcDownloadP_03_3_video.mov": (0, 0, .44, .75),
    "20261102195439609_AA6127371_hcDownloadP_04_4_video.mov": (.53, 0, 1, .40),
    "20261102194600741_AA6127371_hcDownloadP_THU NGAN_5_video.mov": (.25, .08, .78, .65),
}


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / max(1e-8, area_a+area_b-intersection)


def merge_detections(detections):
    """Suppress duplicate full-scene/tile boxes, preserving neighboring people."""
    kept = []
    for box, score in sorted(detections, key=lambda row: -row[1]):
        if all(overlap(box, other) < .45 for other, _ in kept):
            kept.append((box, score))
    return kept


class CounterPersonDetector:
    def __init__(self):
        import torch
        from ultralytics import YOLO

        weights = Path(__file__).resolve().parents[1] / "models/yolo11s.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.model = YOLO(str(weights))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.lock = Lock()

    def detect_frames(self, frames_rgb_u8, video_name=""):
        outputs = []
        with self.lock:
            for frame in frames_rgb_u8:
                h, w = frame.shape[:2]
                regions = [(0, 0, 1, 1)]
                if video_name in COUNTER_VIEWS:
                    regions.append(COUNTER_VIEWS[video_name])
                detections = []
                for left, top, right, bottom in regions:
                    x0, y0, x1, y1 = int(left*w), int(top*h), int(right*w), int(bottom*h)
                    # Ultralytics expects BGR arrays.
                    image = np.ascontiguousarray(frame[y0:y1, x0:x1, ::-1])
                    result = self.model.predict(image, classes=[0], conf=.35, iou=.45,
                                                imgsz=1280, device=self.device, verbose=False)[0]
                    for box, score in zip(result.boxes.xyxyn.cpu().tolist(),
                                          result.boxes.conf.cpu().tolist()):
                        mapped = [x0/w+box[0]*(x1-x0)/w, y0/h+box[1]*(y1-y0)/h,
                                  x0/w+box[2]*(x1-x0)/w, y0/h+box[3]*(y1-y0)/h]
                        detections.append((mapped, float(score)))
                outputs.append(merge_detections(detections))
        return outputs
