"""CPU-only experimental same-instant scene/detail view, never a runtime default.

The detail crop comes from actual native pixels and a causal four-box union.
No peers are erased and body-box retention does not prove hand ownership.
"""

import hashlib
import itertools
import json
import math
from copy import copy
from pathlib import Path

import cv2
import numpy as np

from .multi_actor import union_roi
from .person_role_captioner import PersonRoleProcessor
from .person_stream_views import inspect_window


class TargetDetailProcessor(PersonRoleProcessor):
    def __init__(self, processor):
        super().__init__(processor, marked_target=True)
        self.instruction = (
            "Each tile shows the same instant: FULL SCENE and TARGET DETAIL. "
            "Follow the same person inside the cyan rectangle in every tile. "
            "Describe only that person's visible actions; if hand/object ownership "
            "is unclear, reply UNKNOWN. Keep the recipient role if clear. "
            "Use one short English sentence."
        )


class TargetDetailCaptioner:
    """Opt-in facade for caller-owned verified weights; never loads a model."""

    input_view = "target_detail"

    def __init__(self, resident):
        from .person_stream_replay import Resident075Captioner

        Resident075Captioner(resident)
        self._view = copy(resident)
        self._view.processor = TargetDetailProcessor(resident.processor)
        self.instruction_sha256 = hashlib.sha256(
            self._view.processor.instruction.encode()
        ).hexdigest()

    def __call__(self, grid, timestamps):
        return {
            **self._view.generate(grid, timestamps),
            "caption_origin": "full075-target-detail-v1",
        }


def _panel(canvas, frame, box, source, rect, label):
    """Return native-to-global-grid transform; draw only on the output canvas."""
    x0, y0, x1, y1 = source
    left, top, right, bottom = rect
    roi = frame[y0:y1, x0:x1]
    scale = min((right - left) / roi.shape[1], (bottom - top - 16) / roi.shape[0])
    w, h = max(1, round(roi.shape[1] * scale)), max(1, round(roi.shape[0] * scale))
    x = left + (right - left - w) // 2
    y = top + 16 + (bottom - top - 16 - h) // 2
    canvas[y : y + h, x : x + w] = cv2.resize(roi, (w, h), interpolation=cv2.INTER_AREA)
    sx, sy = w / roi.shape[1], h / roi.shape[0]
    fh, fw = frame.shape[:2]
    a = (round(x + (box[0] * fw - x0) * sx), round(y + (box[1] * fh - y0) * sy))
    b = (
        min(x + w - 1, round(x + (box[2] * fw - x0) * sx)),
        min(y + h - 1, round(y + (box[3] * fh - y0) * sy)),
    )
    cv2.rectangle(canvas, a, b, (255, 255, 0), 1)
    cv2.putText(
        canvas,
        label,
        (left + 2, top + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (255, 255, 255),
        1,
    )
    return {
        "source_x0": x0,
        "source_y0": y0,
        "source_x1": x1,
        "source_y1": y1,
        "offset_x": x,
        "offset_y": y,
        "scale_x": sx,
        "scale_y": sy,
        "width": w,
        "height": h,
    }


def target_detail_grid(frames, boxes, peers):
    roi = union_roi(boxes, margin=0.25)
    check = inspect_window(boxes, roi, peers)
    if (
        len(frames) != 4
        or any(
            not isinstance(f, np.ndarray)
            or f.dtype != np.uint8
            or f.ndim != 3
            or f.shape[2] != 3
            or min(f.shape[:2]) < 1
            for f in frames
        )
        or len({f.shape for f in frames}) != 1
    ):
        raise ValueError("Four actual consistent native BGR frames required")
    h, w = frames[0].shape[:2]
    crop = (
        math.floor(roi[0] * w),
        math.floor(roi[1] * h),
        math.ceil(roi[2] * w),
        math.ceil(roi[3] * h),
    )
    canvas = np.zeros((672, 672, 3), np.uint8)
    portrait = h > w
    details = []
    for i, (frame, box) in enumerate(zip(frames, boxes, strict=True)):
        x, y = (i % 2) * 336, (i // 2) * 336
        if portrait:
            scene_rect = (x, y + 20, x + 108, y + 336)
            detail_rect = (x + 112, y + 20, x + 336, y + 336)
        else:
            scene_rect = (x, y + 20, x + 336, y + 124)
            detail_rect = (x, y + 128, x + 336, y + 336)
        scene = _panel(
            canvas, frame, box, (0, 0, w, h), scene_rect, "SCENE TARGET"
        )
        detail = _panel(
            canvas, frame, box, crop, detail_rect, "DETAIL TARGET"
        )
        cv2.putText(
            canvas,
            f"[{i + 1}]",
            (x + 2, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
        details.append(
            {
                "scene": scene,
                "detail": detail,
                "crop_bounds_px": list(crop),
                "detail_target_width_px": (box[2] - box[0]) * w * detail["scale_x"],
                "detail_target_height_px": (box[3] - box[1]) * h * detail["scale_y"],
            }
        )
    overlaps = []
    for box, others in zip(boxes, peers, strict=True):
        band = (box[0], box[1] + 0.4 * (box[3] - box[1]), box[2], box[3])
        for peer in others:
            overlap = max(0.0, min(band[2], peer[2]) - max(band[0], peer[0])) * max(
                0.0, min(band[3], peer[3]) - max(band[1], peer[1])
            )
            overlaps.append(overlap / ((band[2] - band[0]) * (band[3] - band[1])))
    return canvas, {
        **check,
        "view": "target_detail",
        "target_marker": "CYAN_BOX_TARGET_BOTH_VIEWS",
        "marker_labels": ["SCENE TARGET", "DETAIL TARGET"],
        "policy": "same-instant-native-detail-v1-dev",
        "layout": "side_by_side" if portrait else "stacked",
        "detail_roi": list(roi),
        "frames": details,
        "source_frame_hashes": [
            hashlib.sha256(f.tobytes()).hexdigest() for f in frames
        ],
        "max_peer_lowerband_overlap_fraction": max(overlaps, default=0),
        "ownership_confirmed": False,
        "semantic_status": "UNVERIFIED",
        "reference_status": "UNREVIEWED_NEW_INPUT",
        "admitted_to_model": False,
    }


def lock_detail_references(records):
    """Bind NEW view-specific AI review; old image/action labels cannot inherit."""
    from .person_stream_evaluation import _status

    if not records:
        raise ValueError("New detail references required")
    expected = hashlib.sha256(
        TargetDetailProcessor(object()).instruction.encode()
    ).hexdigest()
    seen = set()
    for row in records:
        _status(row)
        pts = row.get("frame_timestamps_ms", [])
        diagnostics = row.get("diagnostics", {})
        new_marked_view = row.get("input_kind") == "MARKED_FULLSCENE_AND_TARGET_DETAIL_SAME_INSTANT"
        if (
            row.get("input_kind") not in {
                "FULLSCENE_AND_TARGET_DETAIL_SAME_INSTANT",
                "MARKED_FULLSCENE_AND_TARGET_DETAIL_SAME_INSTANT",
            }
            or (new_marked_view and diagnostics.get("target_marker") != "CYAN_BOX_TARGET_BOTH_VIEWS")
            or row.get("view_instruction_sha256") != expected
            or row.get("inherited_crop_reference") is not False
            or row.get("inherited_target_reference") is not False
            or row.get("human_reviewed") is not False
            or row.get("admitted_to_075") is not False
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
            or len(pts) != 4
            or any(
                type(t) not in (int, float) or not math.isfinite(t) or t < 0
                for t in pts
            )
            or not all(a < b for a, b in itertools.pairwise(pts))
            or pts[-1] != row.get("cutoff_ms")
            or diagnostics.get("view") != "target_detail"
            or len(diagnostics.get("source_frame_hashes", [])) != 4
        ):
            raise ValueError("New exact same-instant view/prompt/reference required")
        with Path(row["grid_file"]).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row.get("grid_sha256") or digest in seen:
            raise ValueError("Changed or duplicate new reference image")
        seen.add(digest)
    content = json.dumps(
        records, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()
    return {
        "records": len(records),
        "unknown": sum(r["reference_status"] == "UNKNOWN" for r in records),
        "content_sha256": hashlib.sha256(content).hexdigest(),
        "old_references_inherited": False,
        "human_reviewed": False,
        "semantic_model_accuracy": None,
    }
