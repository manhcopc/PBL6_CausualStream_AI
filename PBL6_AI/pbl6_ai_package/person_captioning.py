"""Helpers for scene-level and per-person captions in the live café demo."""

from __future__ import annotations

from typing import Any
from collections import deque

import cv2
import numpy as np


def crop_observation(frame, box, size=224, padding=0.16):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = (x1-x0)*padding, (y1-y0)*padding
    left, top = max(0, int((x0-dx)*w)), max(0, int((y0-dy)*h))
    right, bottom = min(w, int(np.ceil((x1+dx)*w))), min(h, int(np.ceil((y1+dy)*h)))
    if right <= left or bottom <= top:
        raise ValueError("Empty person crop")
    return cv2.resize(frame[top:bottom, left:right], (size, size))


_COUNTER_POLYGONS = {
    # Normalized torso positions adjacent to the counter, traced on the three fixed views.
    "20261030092623888_AA6127371_hcDownloadP_03_3_video.mov":
        [(0.06,.33),(.47,.12),(.48,.26),(.09,.59)],
    "20261102195439609_AA6127371_hcDownloadP_04_4_video.mov":
        [(.57,.0),(.93,.08),(.90,.29),(.58,.12)],
    "20261102194600741_AA6127371_hcDownloadP_THU NGAN_5_video.mov":
        [(.38,.13),(.64,.13),(.65,.43),(.41,.48)],
}


class PersonHistory:
    """Per-session, contiguous detections. Each crop uses its own frame's box."""

    def __init__(self, video_name=""):
        self.tracks = {}
        self.counter = np.array(_COUNTER_POLYGONS.get(video_name, []), dtype=np.float32)

    def update(self, frame, people, timestamp, retain_missing=False):
        current = {pid:rows for pid,rows in self.tracks.items()
                   if retain_missing and timestamp-rows[-1][0]<=.75}
        for person in people:
            pid, box = person["person_id"], person["box"]
            history = self.tracks.get(pid, deque())
            if history and timestamp - history[-1][0] > 1:
                history.clear()
            while history and timestamp - history[0][0] > 4:
                history.popleft()
            history.append((timestamp, box, crop_observation(frame, box)))
            current[pid] = history
        self.tracks = current

    def clip(self, pid, count, since=None):
        history = [row for row in self.tracks[pid] if since is None or row[0]>=since]
        if not history:
            raise ValueError("No person observations inside this interval")
        return np.stack([history[i][2] for i in np.linspace(0, len(history)-1, count).round().astype(int)])

    def describe(self, pid, since):
        history = [row for row in self.tracks[pid] if row[0] >= since]
        centers = [(row[1][0] + row[1][2]) * .5 for row in history]
        delta = centers[-1] - centers[0]
        box = history[-1][1]
        torso = (centers[-1], box[1] + .45*(box[3]-box[1]))
        at_counter = self.counter.size and cv2.pointPolygonTest(self.counter,torso,False) > 0
        horizontal_threshold = max(.055, .65*(box[2]-box[0]))
        travel = float(np.abs(np.diff(centers)).sum())
        if (len(history) >= 3 and history[-1][0]-history[0][0] >= .6
                and abs(delta) >= horizontal_threshold and abs(delta) >= .65*travel):
            direction = "right" if delta > 0 else "left"
            caption = f"Moves toward the {direction} of the frame."
            if at_counter:
                caption = f"Moves toward the {direction} beside the counter."
        elif at_counter:
            caption = "Visible beside the counter. Action unclear."
        else:
            position = ("on the left side" if centers[-1] < .34 else
                        "on the right side" if centers[-1] > .67 else "near the center")
            caption = f"Visible {position} of the frame. Action unclear."
        return dict(person_id=pid, caption=caption, start_sec=history[0][0], observed_sec=history[-1][0])


def interval_caption(rows):
    times = {}
    moves = {}
    counter = False
    for r in rows:
        t = r["observed_sec"]
        times.setdefault(t,set()).add(r["person_id"])
        counter |= "beside the counter" in r["caption"]
        for side in ("left","right"):
            if r["caption"].startswith("Moves toward the " + side):
                moves.setdefault(side,[]).append(t)
    if not times:
        return "No person was clearly detected during this interval."
    many = any(len(ids)>1 for ids in times.values())
    scene = "Multiple people were in view." if many else "A person was in view."
    if counter:
        scene = ("Multiple people were in view, including someone beside the counter."
                 if many else "A person was visible beside the counter.")
    sides = sorted(moves,key=lambda side:min(moves[side]))
    if len(sides)==1:
        scene += f" A person moved toward the {sides[0]}."
    elif len(sides)==2:
        if max(moves[sides[0]]) < min(moves[sides[1]]):
            scene += f" Movement was first visible toward the {sides[0]} and later toward the {sides[1]}."
        else:
            scene += " Movement was visible in both directions."
    return scene


def summarize_observations(chapter, observations):
    selected = {}
    start = chapter.get("evidence_start_sec", chapter["start_sec"])
    end = chapter.get("evidence_end_sec", chapter["end_sec"])
    evidence = []
    for row in observations:
        if start <= row["start_sec"] <= row["observed_sec"] < end:
            key = (row["person_id"], row["caption"])
            selected[key] = row
            evidence.append(row)
    rows = sorted(selected.values(), key=lambda r: r["observed_sec"])
    summary = interval_caption(evidence)
    return dict(chapter, raw_model_summary_en=chapter.get("summary_en", ""), summary_en=summary,
                person_captions=rows, summary_source="detected_people_aggregation")


def build_group_caption_en(person_count: int) -> str:
    """Return a conservative scene caption based on visible café staff count."""
    if person_count <= 0:
        return "No staff member is clearly visible in the preparation area."
    if person_count == 1:
        return "One staff member is working in the café preparation area."
    if person_count == 2:
        return "Two staff members are working at separate stations in the café preparation area."
    return (
        "Several staff members are working in a café preparation area. "
        "Some are gathered around the central counter, while others are working at nearby stations."
    )


def build_person_caption_en(box: list[float]) -> str:
    """Describe a person using detector-supported position only."""
    center_x = (float(box[0]) + float(box[2])) * 0.5
    if center_x < 0.34:
        return "A staff member is working on the left side of the preparation area."
    if center_x < 0.67:
        return "A staff member is working near the central counter."
    return "A staff member is working at the station on the right."


def enrich_chapter_summary(
    chapter: dict[str, Any],
    group_caption: str | None,
    people: list[dict[str, Any]],
) -> dict[str, Any]:
    """Use the chapter's detected-person aggregate while retaining decoder diagnostics."""
    if not group_caption or not people:
        return chapter
    enriched = dict(chapter)
    enriched["raw_model_summary_en"] = str(chapter.get("summary_en", ""))
    enriched["summary_en"] = group_caption
    enriched["person_captions"] = [dict(person) for person in people]
    enriched["summary_source"] = "detected_people_aggregation"
    return enriched


def prepare_person_clips(
    frames_rgb_u8: np.ndarray,
    boxes: list[list[float]],
    *,
    frames_per_segment: int = 8,
    out_size: int = 224,
    padding_ratio: float = 0.08,
) -> np.ndarray:
    """Crop one temporal clip per normalized person box."""
    if frames_rgb_u8.ndim != 4 or frames_rgb_u8.shape[-1] != 3:
        raise ValueError(f"Expected (T,H,W,3) RGB frames, got {frames_rgb_u8.shape}")
    if not boxes:
        return np.empty((0, frames_per_segment, out_size, out_size, 3), dtype=np.uint8)

    temporal_idx = np.linspace(0, frames_rgb_u8.shape[0] - 1, frames_per_segment).round().astype(int)
    frames = frames_rgb_u8[temporal_idx]
    _, height, width, _ = frames.shape
    clips: list[np.ndarray] = []
    for box in boxes:
        x0, y0, x1, y1 = [float(value) for value in box]
        pad_x = (x1 - x0) * padding_ratio
        pad_y = (y1 - y0) * padding_ratio
        px0 = max(0, min(width - 2, int(round((x0 - pad_x) * width))))
        py0 = max(0, min(height - 2, int(round((y0 - pad_y) * height))))
        px1 = max(px0 + 2, min(width, int(round((x1 + pad_x) * width))))
        py1 = max(py0 + 2, min(height, int(round((y1 + pad_y) * height))))
        clip = np.stack(
            [
                cv2.resize(frame[py0:py1, px0:px1], (out_size, out_size), interpolation=cv2.INTER_LINEAR)
                for frame in frames
            ]
        )
        clips.append(clip)
    return np.stack(clips)


def merge_person_predictions(
    people: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach model captions without changing detector identity or geometry."""
    merged: list[dict[str, Any]] = []
    for index, person in enumerate(people):
        prediction = predictions[index] if index < len(predictions) else {}
        raw_caption = str(prediction.get("caption", "")).strip()
        merged.append(
            {
                **person,
                "caption": build_person_caption_en(person["box"]),
                "raw_model_caption": raw_caption,
                "caption_active_prob": round(float(prediction.get("active_prob", 0.0)), 3),
            }
        )
    return merged
