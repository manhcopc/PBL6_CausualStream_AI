"""CPU negative appearance gate on pinned ByteTrack's public IoU extension.

Color compatibility never supplies identity or matches disjoint boxes. This is
an opt-in discontinuity experiment, not learned re-ID or action verification.
"""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackers.utils.iou import BaseIoU, IoU


def body_signature(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = x1 - x0, y1 - y0
    left, top = int(x0 + 0.2 * dx), int(y0 + 0.15 * dy)
    right, bottom = max(left + 1, int(x1 - 0.2 * dx)), max(top + 1, int(y1 - 0.15 * dy))
    crop = frame[max(0, top) : min(h, bottom), max(0, left) : min(w, right)]
    if crop.size < 24:
        return None
    pixels = (
        crop[:: max(1, crop.shape[0] // 64), :: max(1, crop.shape[1] // 64)].astype(
            np.int16
        )
        // 64
    )
    bins = pixels[..., 0] * 16 + pixels[..., 1] * 4 + pixels[..., 2]
    counts = np.bincount(bins.ravel(), minlength=64).astype(float)
    return counts / counts.sum()


class AppearanceGate(BaseIoU):
    def __init__(self, tracks, limit):
        self.tracks = tracks
        self.limit = limit
        self.geometry = IoU()
        self.frame = None
        self.history = {}
        self.predictions = None
        self.current = {}
        self.audit = []

    def begin(self, frame, history, boxes, scores):
        self.frame = frame
        self.history = history
        self.predictions = None
        self.current = {}
        self.audit = []
        self.observed_boxes = boxes
        self.observed_scores = scores
        self.current_scores = {
            tuple(map(float, b)): float(s) for b, s in zip(boxes, scores)
        }
        self.fallback_matrix = None

    def end(self):
        self.frame = None
        self.history = {}
        self.predictions = None
        self.current = {}
        self.observed_boxes = None
        self.observed_scores = None
        self.current_scores = {}
        self.fallback_matrix = None

    def _unique_fallback(self, identifier, candidate):
        if self.fallback_matrix is None:
            self.fallback_ids = list(self.history)
            matrix = np.zeros((len(self.fallback_ids), len(self.observed_boxes)), float)
            bonus = min(matrix.shape) + 1
            for row, i in enumerate(self.fallback_ids):
                signature, box = self.history[i]
                ious = self.geometry.compute(np.asarray([box]), self.observed_boxes)[0]
                for col, other in enumerate(self.observed_boxes):
                    if (
                        self.observed_scores[col] < 0.1
                        or ious[col] < 0.1
                        or other[3] - other[1] < 0.4 * (box[3] - box[1])
                    ):
                        continue
                    current = self.signature(other)
                    if current is None:
                        continue
                    distance = math.sqrt(
                        max(0.0, 1 - float(np.sqrt(signature * current).sum()))
                    )
                    if distance <= self.limit:
                        matrix[row, col] = (
                            bonus + 0.5 * ious[col] + 0.5 * (1 - distance)
                        )
            self.fallback_matrix = matrix
            rr, cc = linear_sum_assignment(matrix, maximize=True)
            self.fallback_pairs = set(zip(map(int, rr), map(int, cc)))
            self.fallback_total = float(matrix[rr, cc].sum())
        row = self.fallback_ids.index(identifier)
        columns = [
            i for i, b in enumerate(self.observed_boxes) if np.array_equal(b, candidate)
        ]
        if len(columns) != 1:
            return False
        col = columns[0]
        if (row, col) not in self.fallback_pairs or self.fallback_matrix[row, col] <= 0:
            return False
        alternative = self.fallback_matrix.copy()
        alternative[row, col] = 0
        rr, cc = linear_sum_assignment(alternative, maximize=True)
        return self.fallback_total - float(alternative[rr, cc].sum()) >= 0.05

    def signature(self, box):
        key = tuple(map(float, box))
        if key not in self.current:
            self.current[key] = body_signature(self.frame, box)
        return self.current[key]

    def _compute(self, boxes_1, boxes_2):
        geometry = self.geometry.compute(boxes_1, boxes_2)
        # Keep the original IoU admissibility floor. Appearance ranks CURRENT
        # spatial hypotheses; it cannot create a match across disjoint boxes.
        # Unknown appearance is neutral. These are assignment utilities, never
        # detector confidences returned to the caller.
        similarities = np.where(
            geometry >= 0.1, 0.1 + 0.9 * (0.5 * geometry + 0.25), 0.0
        )
        if self.frame is None:
            raise ValueError("Current frame required for association")
        if self.predictions is None:
            self.predictions = {}
            self.ordered_predictions = []
            for track in self.tracks():
                key = tuple(map(float, track.get_state_bbox()))
                self.predictions.setdefault(key, []).append(track.tracker_id)
                self.ordered_predictions.append((key, track.tracker_id))
        ordered = [tuple(map(float, b)) for b in boxes_1] == [
            k for k, _ in self.ordered_predictions
        ]
        for row, box in enumerate(boxes_1):
            ids = (
                [self.ordered_predictions[row][1]]
                if ordered
                else self.predictions.get(tuple(map(float, box)), [])
            )
            if len(ids) > 1 and any(i in self.history for i in ids):
                similarities[row] = 0
                self.audit.append(
                    {
                        "track_id": None,
                        "box": box.tolist(),
                        "reason": "ambiguous_prediction_identity",
                    }
                )
                continue
            if len(ids) != 1 or ids[0] not in self.history:
                continue
            previous, last_box = self.history[ids[0]]
            last_geometry = self.geometry.compute(np.asarray([last_box]), boxes_2)[0]
            for col, candidate in enumerate(boxes_2):
                if geometry[row, col] < 0.1 and last_geometry[col] < 0.1:
                    continue
                current = self.signature(candidate)
                if current is None:
                    continue
                distance = math.sqrt(
                    max(0.0, 1 - float(np.sqrt(previous * current).sum()))
                )
                effective_geometry = float(geometry[row, col])
                if effective_geometry < 0.1:
                    if distance > self.limit:
                        continue
                    if not self._unique_fallback(ids[0], candidate):
                        continue
                    effective_geometry = 0.8 * float(last_geometry[col])
                    self.audit.append(
                        {
                            "track_id": int(ids[0]),
                            "box": candidate.tolist(),
                            "reason": "last_observation_fallback",
                            "last_observed_box": last_box.tolist(),
                        }
                    )
                utility = 0.5 * effective_geometry + 0.5 * (1 - distance)
                similarities[row, col] = 0.1 + 0.9 * utility
                alternative = None
                if (
                    distance > self.limit
                    and self.current_scores.get(tuple(map(float, candidate)), 0) >= 0.5
                ):
                    other_geometry = self.geometry.compute(
                        box[None], self.observed_boxes
                    )[0]
                    for n, other in enumerate(self.observed_boxes):
                        if (
                            not 0.1 <= self.observed_scores[n] < 0.5
                            or other_geometry[n] < 0.1
                            or np.array_equal(other, candidate)
                            or other[3] - other[1] < 0.4 * (box[3] - box[1])
                        ):
                            continue
                        signature = self.signature(other)
                        if signature is None:
                            continue
                        other_distance = math.sqrt(
                            max(0.0, 1 - float(np.sqrt(previous * signature).sum()))
                        )
                        if (
                            other_distance <= self.limit
                            and 0.5 * other_geometry[n] + 0.5 * (1 - other_distance)
                            > utility + 0.05
                        ):
                            alternative = other.tolist()
                            break
                # Ordinary pose/clothing/background changes alone do not reject
                # geometry. Prefer a credible CURRENT competing observation;
                # only completely disjoint color support is rejected outright.
                if alternative is not None or distance > 0.999:
                    similarities[row, col] = 0
                    self.audit.append(
                        {
                            "track_id": int(ids[0]),
                            "box": candidate.tolist(),
                            "distance": distance,
                            "reason": "competing_observation"
                            if alternative is not None
                            else "disjoint_color_support",
                            "alternative_box": alternative,
                        }
                    )
                elif distance > self.limit:
                    self.audit.append(
                        {
                            "track_id": int(ids[0]),
                            "box": candidate.tolist(),
                            "reason": "joint_similarity",
                            "geometry_iou": float(geometry[row, col]),
                            "distance": distance,
                            "assignment_utility": float(similarities[row, col]),
                        }
                    )
        return similarities
