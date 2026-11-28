"""CPU-only detector adapter for the pinned YOLOX 0.1.1rc0 Tiny ONNX.

Use the current official ONNX demo's BGR 0..255 preprocessing for this exact
asset hash. The release-tag source contains an incompatible legacy RGB path.
This adapter never downloads weights, starts a GPU or assigns action labels.
"""

import hashlib
import math
import time
from pathlib import Path

import cv2
import numpy as np

TINY_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"


def tiny_input(image):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Nonempty uint8 BGR frame required")
    height, width = image.shape[:2]
    ratio = min(416 / height, 416 / width)
    resized = cv2.resize(
        image,
        (max(1, int(width * ratio)), max(1, int(height * ratio))),
        interpolation=cv2.INTER_LINEAR,
    )
    padded = np.full((416, 416, 3), 114, np.float32)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(
        padded.transpose(2, 0, 1)[None], dtype=np.float32
    ), ratio


def decode_person_boxes(
    raw, *, ratio, source_shape, score_threshold=0.1, nms_threshold=0.45, audit=None
):
    raw = np.asarray(raw)
    if raw.shape != (1, 3549, 85) or not np.isfinite(raw).all():
        raise ValueError("Expected finite undecoded Tiny logits (1,3549,85)")
    if (
        not math.isfinite(ratio)
        or ratio <= 0
        or len(source_shape) != 2
        or min(source_shape) <= 0
    ):
        raise ValueError("Valid source geometry and resize ratio required")
    if not 0 <= score_threshold <= 1 or not 0 <= nms_threshold <= 1:
        raise ValueError("Threshold outside probability range")
    if audit is not None:
        if not isinstance(audit, dict):
            raise ValueError("Optional detector audit must be a dictionary")
        audit.clear()
        audit.update(
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            pre_nms_boxes=[],
            pre_nms_scores=[],
            proposal_indices=[],
            kept_indices=[],
            suppressed=[],
        )
    grids = []
    scales = []
    for stride in (8, 16, 32):
        axis = np.arange(416 // stride)
        x, y = np.meshgrid(axis, axis)
        grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
        scales.append(np.full((len(axis) ** 2, 1), stride))
    grid = np.concatenate(grids)
    scale = np.concatenate(scales)
    scores = raw[0, :, 4] * raw[0, :, 5]  # COCO class0 = person
    selected = scores > score_threshold
    if not selected.any():
        return np.empty((0, 4), np.float32), np.empty(0, np.float32)
    logits = raw[0, selected, :4].astype(np.float64)
    centers = (logits[:, :2] + grid[selected]) * scale[selected]
    with np.errstate(over="ignore"):
        sizes = np.exp(logits[:, 2:4]) * scale[selected]
    boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1) / ratio
    if not np.isfinite(boxes).all():
        raise ValueError("Nonfinite decoded detector geometry")
    height, width = source_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    scores = scores[selected][valid]
    proposal_indices = np.flatnonzero(selected)[valid]
    if audit is not None:
        audit.update(
            pre_nms_boxes=boxes.tolist(),
            pre_nms_scores=scores.tolist(),
            proposal_indices=proposal_indices.tolist(),
        )
    order = np.argsort(-scores, kind="stable")
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    while len(order):
        current = order[0]
        keep.append(current)
        rest = order[1:]
        intersection = np.maximum(
            0,
            np.minimum(boxes[current, 2:], boxes[rest, 2:])
            - np.maximum(boxes[current, :2], boxes[rest, :2])
            + 1,
        ).prod(axis=1)
        overlap = intersection / (areas[current] + areas[rest] - intersection)
        if audit is not None:
            audit["suppressed"].extend(
                {
                    "proposal_index": int(proposal_indices[index]),
                    "kept_by": int(proposal_indices[current]),
                    "iou": float(value),
                }
                for index, value in zip(rest, overlap)
                if value > nms_threshold
            )
        order = rest[overlap <= nms_threshold]
    if audit is not None:
        audit["kept_indices"] = proposal_indices[keep].tolist()
    return boxes[keep].astype(np.float32), scores[keep].astype(np.float32)


class TinyPersonDetector:
    def __init__(self, path, *, threads=2):
        path = Path(path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != TINY_SHA256:
                raise ValueError("Pinned YOLOX Tiny model hash mismatch")
        if type(threads) is not int or threads < 1:
            raise ValueError("Positive CPU thread count required")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU execution provider required")
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, 416, 416]:
            raise ValueError("Pinned detector input shape differs")
        self.calls = 0
        self.last_seconds = None

    def detect(self, image, *, score_threshold=0.1, audit=None):
        start = time.perf_counter()
        tensor, ratio = tiny_input(image)
        raw = self.session.run(None, {self.input.name: tensor})[0]
        result = decode_person_boxes(
            raw,
            ratio=ratio,
            source_shape=image.shape[:2],
            score_threshold=score_threshold,
            audit=audit,
        )
        self.calls += 1
        self.last_seconds = time.perf_counter() - start
        return result
