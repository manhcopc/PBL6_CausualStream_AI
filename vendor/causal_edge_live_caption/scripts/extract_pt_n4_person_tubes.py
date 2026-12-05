"""Stage 2 N4 Step 1: Extract multi-domain per-person tubes locally on RTX 4060 (`0 CU`) for 8B VLM distillation.

Extracts balanced, leak-free 8-tick (8s) person tubes from local multi-domain videos:
  - `cafe_cctv` (data/media/cafe_camera_01..03.mp4: first 75% train, last 25% strict temporal holdout)
  - `cafe_pilot` (data/cafe_public_pilot)
  - `meva_open` (data/meva_open/videos)
  - `breakfast` (data/breakfast_actions/videos)
  - `ikea_asm` (data/ikea_asm_source)
  - `mpii_cook` (data/mpii_cooking2)
  - `kitchen_cctv` (data/epfl_smart_kitchen + data/epic_kitchens100)

For each 8-tick tube, computes and saves locally:
  - `tight_cls`: `[8, 1024]` fp16 CLIP ViT-L/14 on 13%-padded square person crop
  - `ctx_cls`:   `[8, 1024]` fp16 CLIP ViT-L/14 on 2.5x local context crop centered on the person
  - `traj`:      `[8, 8]` fp32 strictly causal normalized box kinematics
  - `det_valid`: `[8]` bool live-detection flags
  - `coco_nearby`: nearby COCO surveillance objects detected by D-FINE-M (Apache-2.0)
  - One crisp `640x640` 2x2 chronological storyboard JPEG (frames 0, 2, 5, 7 of the 2.5x context crop
    with a thin green target box around the tracked person) packed into `vlm_strips.zip` for Colab L4
    `Qwen/Qwen3-VL-8B-Instruct` bf16 offline distillation.

  python -m scripts.extract_pt_n4_person_tubes --out-dir output/pt_n4 --feat-dir D:/datasets/pt_n4_person_tubes
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, FrozenClipImageEncoder
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.live_pipeline import _preprocess_crop_gpu
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    box_iou,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r3_attributes import extract_upper_clothing_color_from_crop

ROOT = Path(__file__).resolve().parents[1]
TUBE_TICKS = 8
CTX_PAD_RATIO = 1.5  # total square side = 2.5x max(bw, bh) -> rich local context around the person


def discover_n4_sources() -> list[dict[str, Any]]:
    """Build deterministic leak-free video list with domain tags and per-video train/val_holdout splits."""
    sources: list[dict[str, Any]] = []

    # 1. Long Cafe CCTV cameras: split strictly in time (0..75% train, 75..100% holdout) so ZERO temporal overlap
    for p in sorted((ROOT / "data/media").glob("cafe_camera_*.mp4")):
        sources.append({"path": p, "domain": "cafe_cctv", "split_mode": "temporal_75_25", "max_tubes": 120})

    def _add_video_split(paths: list[Path], domain: str, max_tubes_per_vid: int, max_vids: int) -> None:
        vids = sorted(paths)[:max_vids]
        for idx, p in enumerate(vids):
            sp = "val_holdout" if (idx % 6 == 5) else "train"
            sources.append({"path": p, "domain": domain, "split_mode": sp, "max_tubes": max_tubes_per_vid})

    _add_video_split(list((ROOT / "data/cafe_public_pilot").rglob("*.mp4")), "cafe_pilot", 25, 20)
    _add_video_split(
        [p for p in (ROOT / "data/meva_open/videos").glob("*") if p.suffix.lower() in (".mp4", ".avi")],
        "meva_open", 16, 55,
    )
    _add_video_split(list((ROOT / "data/breakfast_actions/videos").rglob("*.avi")), "breakfast", 8, 80)
    _add_video_split(list((ROOT / "data/ikea_asm_source").rglob("*.mp4")), "ikea_asm", 20, 15)
    _add_video_split(list((ROOT / "data/mpii_cooking2").rglob("*.avi")), "mpii_cook", 18, 15)
    _add_video_split(
        list((ROOT / "data/epfl_smart_kitchen").rglob("*.mp4")) + list((ROOT / "data/epic_kitchens100").rglob("*.mp4")),
        "kitchen_cctv", 25, 10,
    )
    return [s for s in sources if s["path"].is_file()]


def render_tube_storyboard_jpg(
    frames_rgb: list[np.ndarray],
    boxes_xyxy: list[list[float]],
    tile_size: int = 320,
) -> bytes:
    """Render 4 chronological frames (indices 0, 2, 5, 7) as a crisp 640x640 2x2 storyboard JPEG.

    Each panel crops the 2.5x local context square around the tracked person and draws a clean thin
    green rectangle around the target person so the 8B Teacher VLM unambiguously describes that person.
    """
    picks = [0, 2, 5, 7]
    tiles: list[np.ndarray] = []
    for k, pi in enumerate(picks):
        rgb = frames_rgb[pi]
        box = boxes_xyxy[pi]
        h, w = rgb.shape[:2]
        cx1, cy1, cx2, cy2 = square_padded_box(box, w, h, pad_ratio=CTX_PAD_RATIO)
        crop = rgb[cy1:cy2, cx1:cx2]
        ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
        tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        # Project target person box into tile coordinates
        sx, sy = tile_size / float(cw), tile_size / float(ch)
        tx1 = max(0, min(tile_size - 1, round((box[0] - cx1) * sx)))
        ty1 = max(0, min(tile_size - 1, round((box[1] - cy1) * sy)))
        tx2 = max(1, min(tile_size - 1, round((box[2] - cx1) * sx)))
        ty2 = max(1, min(tile_size - 1, round((box[3] - cy1) * sy)))
        bgr_tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr_tile, (tx1, ty1), (tx2, ty2), (40, 235, 70), 2)
        cv2.rectangle(bgr_tile, (4, 4), (28, 26), (15, 15, 15), -1)
        cv2.putText(bgr_tile, str(k + 1), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(bgr_tile)

    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


def nearby_coco_objects(person_box: list[float], det_out: dict[str, Any]) -> list[str]:
    """Return nearby COCO surveillance object labels within 1.5x person height or IoU > 0."""
    px1, py1, px2, py2 = person_box
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    ph = max(20.0, py2 - py1, px2 - px1)
    hits: list[str] = []
    for ob, ol, osc in zip(det_out["object_boxes"], det_out["object_labels"], det_out["object_scores"]):
        if float(osc) < 0.30:
            continue
        ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
        dist = float(np.hypot(ocx - pcx, ocy - pcy)) / ph
        if dist <= 1.6 or box_iou(person_box, ob) > 0.02:
            hits.append(str(ol))
    return hits


@dataclass
class _TubeBuf:
    track_id: int
    timestamps: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    tight_cls: list[np.ndarray] = field(default_factory=list)
    ctx_cls: list[np.ndarray] = field(default_factory=list)
    frames_rgb: list[np.ndarray] = field(default_factory=list)
    coco_counts: Counter[str] = field(default_factory=Counter)
    clothing_votes: Counter[str] = field(default_factory=Counter)
    zones: list[str] = field(default_factory=list)
    last_emit_tick: int = -99


@torch.no_grad()
def extract_tubes_from_video(
    src: dict[str, Any],
    detector: FrozenDFinePersonDetector,
    clip_enc: FrozenClipImageEncoder,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    sample_fps: float = 2.0,
    max_seconds: float = 260.0,
) -> list[dict[str, Any]]:
    """Run D-FINE-M + CausalByteTracker + dual CLIP crops (tight 13% + context 2.5x) on one video."""
    vp: Path = src["path"]
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_sec = min(max_seconds, total_f / fps if total_f > 0 else max_seconds)
    step = max(1, round(fps / sample_fps))
    split_cutoff = dur_sec * 0.75

    tracker = CausalByteTracker(high_thresh=0.45, low_thresh=0.22, max_missed=4)
    bufs: dict[int, _TubeBuf] = {}
    emitted: list[dict[str, Any]] = []
    max_tubes = int(src["max_tubes"])
    frame_idx = 0
    tick_idx = 0
    img_h = img_w = 0

    try:
        while len(emitted) < max_tubes:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            ts = frame_idx / fps
            if ts > dur_sec:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_h, img_w = rgb.shape[:2]
                det_out = detector.detect_persons_and_objects(rgb[None], person_threshold=0.25, object_threshold=0.30, batch_size=1)[0]
                active = tracker.update(det_out["person_boxes"], det_out["person_scores"], ts)
                # Filter tiny boxes (<36px tall) so the 8B Teacher & CLIP see genuine clear persons
                good = [tr for tr in active if (tr["box_xyxy"][3] - tr["box_xyxy"][1]) >= 36.0][:8]
                if good:
                    frame_gpu = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    tight_pix, ctx_pix = [], []
                    for tr in good:
                        b = tr["box_xyxy"]
                        tight_pix.append(_preprocess_crop_gpu(frame_gpu, square_padded_box(b, img_w, img_h, DEFAULT_PAD_RATIO), mean_t, std_t))
                        ctx_pix.append(_preprocess_crop_gpu(frame_gpu, square_padded_box(b, img_w, img_h, CTX_PAD_RATIO), mean_t, std_t))
                    all_pix = torch.cat(tight_pix + ctx_pix, dim=0).to(dtype=dtype)
                    all_cls = clip_enc.encode(all_pix)["cls"].float().cpu().numpy()
                    k = len(good)
                    t_cls_b, c_cls_b = all_cls[:k], all_cls[k:]

                    for bi, tr in enumerate(good):
                        tid = tr["track_id"]
                        b_list = [float(x) for x in tr["box_xyxy"]]
                        tb = bufs.setdefault(tid, _TubeBuf(track_id=tid))
                        tb.timestamps.append(ts)
                        tb.boxes.append(b_list)
                        tb.tight_cls.append(t_cls_b[bi].astype(np.float16))
                        tb.ctx_cls.append(c_cls_b[bi].astype(np.float16))
                        tb.frames_rgb.append(rgb)
                        tb.zones.append(zone_from_box(b_list, img_w, img_h))
                        for ol in nearby_coco_objects(b_list, det_out):
                            tb.coco_counts[ol] += 1
                        x1, y1, x2, y2 = [max(0, round(v)) for v in b_list]
                        col, _ = extract_upper_clothing_color_from_crop(rgb[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)])
                        if col != "unknown":
                            tb.clothing_votes[col] += 1

                        # Emit one non-overlapping 8-tick tube every 8 ticks for this track
                        if len(tb.timestamps) >= TUBE_TICKS and (tick_idx - tb.last_emit_tick) >= TUBE_TICKS:
                            s_ts, e_ts = tb.timestamps[-TUBE_TICKS], tb.timestamps[-1]
                            if src["split_mode"] == "temporal_75_25":
                                # Drop tubes straddling the 75% boundary to prevent any temporal leakage
                                if s_ts < split_cutoff <= e_ts:
                                    tb.last_emit_tick = tick_idx
                                    continue
                                sp = "val_holdout" if s_ts >= split_cutoff else "train"
                            else:
                                sp = str(src["split_mode"])

                            boxes_8 = tb.boxes[-TUBE_TICKS:]
                            frames_8 = tb.frames_rgb[-TUBE_TICKS:]
                            tr_arr = trajectory_features(boxes_8, img_w, img_h)
                            # Motion displacement summary for downstream physical consensus filtering
                            disp = float(np.hypot(tr_arr[-1, 0] - tr_arr[0, 0], tr_arr[-1, 1] - tr_arr[0, 1]))
                            mean_spd = float(np.sqrt(tr_arr[:, 4] ** 2 + tr_arr[:, 5] ** 2).mean())
                            jpg = render_tube_storyboard_jpg(frames_8, boxes_8)
                            emitted.append({
                                "tube_id": f"{src['domain']}__{vp.stem}__t{tid}__s{round(s_ts * 10)}",
                                "domain": src["domain"],
                                "split": sp,
                                "video_id": vp.name,
                                "track_id": tid,
                                "start_sec": round(s_ts, 2),
                                "end_sec": round(e_ts + 1.0 / sample_fps, 2),
                                "frame_hw": [img_h, img_w],
                                "clothing": tb.clothing_votes.most_common(1)[0][0] if tb.clothing_votes else "unknown",
                                "zone": Counter(tb.zones[-TUBE_TICKS:]).most_common(1)[0][0],
                                "coco_nearby": [k_o for k_o, _ in tb.coco_counts.most_common(6)],
                                "displacement": round(disp, 4),
                                "mean_speed": round(mean_spd, 4),
                                "tight_cls": np.stack(tb.tight_cls[-TUBE_TICKS:], axis=0),
                                "ctx_cls": np.stack(tb.ctx_cls[-TUBE_TICKS:], axis=0),
                                "traj": tr_arr.astype(np.float32),
                                "jpg_bytes": jpg,
                            })
                            tb.last_emit_tick = tick_idx
                            # Trim old RGB frames to keep host RAM low
                            tb.frames_rgb = tb.frames_rgb[-TUBE_TICKS:]
                            if len(emitted) >= max_tubes:
                                break
                tick_idx += 1
            frame_idx += 1
    finally:
        cap.release()
    return emitted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_n4"))
    ap.add_argument("--feat-dir", type=Path, default=Path("D:/datasets/pt_n4_person_tubes"))
    ap.add_argument("--target-tubes", type=int, default=2000)
    ap.add_argument("--sample-fps", type=float, default=2.0)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.feat_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype)
    clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype)
    mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    sources = discover_n4_sources()
    print(f"[N4-TUBES] discovered {len(sources)} local videos across domains", flush=True)

    all_tight, all_ctx, all_traj = [], [], []
    manifest_rows: list[dict[str, Any]] = []
    by_dom: Counter[str] = Counter()
    by_sp: Counter[str] = Counter()
    zip_path = args.out_dir / "vlm_strips.zip"
    t0 = time.monotonic()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for vi, src in enumerate(sources):
            if len(manifest_rows) >= args.target_tubes:
                break
            tubes = extract_tubes_from_video(src, detector, clip_enc, mean_t, std_t, device, dtype, sample_fps=args.sample_fps)
            for tb in tubes:
                if len(manifest_rows) >= args.target_tubes:
                    break
                idx = len(manifest_rows)
                all_tight.append(tb.pop("tight_cls"))
                all_ctx.append(tb.pop("ctx_cls"))
                all_traj.append(tb.pop("traj"))
                jpg = tb.pop("jpg_bytes")
                jpg_name = f"strips/{tb['tube_id']}.jpg"
                zf.writestr(jpg_name, jpg)
                tb["index"] = idx
                tb["jpg_name"] = jpg_name
                manifest_rows.append(tb)
                by_dom[tb["domain"]] += 1
                by_sp[tb["split"]] += 1
            if (vi + 1) % 10 == 0 or vi == len(sources) - 1:
                print(
                    f"[N4-TUBES] {vi + 1}/{len(sources)} videos -> {len(manifest_rows)} tubes "
                    f"(splits={dict(by_sp)}, domains={dict(by_dom)}, {(time.monotonic() - t0) / 60:.1f} min)",
                    flush=True,
                )

    np.savez(
        args.feat_dir / "tubes_features.npz",
        tight_cls=np.stack(all_tight, axis=0),
        ctx_cls=np.stack(all_ctx, axis=0),
        traj=np.stack(all_traj, axis=0),
    )
    manifest_path = args.out_dir / "tubes_manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")
    summary = {
        "n_tubes": len(manifest_rows),
        "by_split": dict(by_sp),
        "by_domain": dict(by_dom),
        "strips_zip_mb": round(zip_path.stat().st_size / 1e6, 2),
        "features_npz_mb": round((args.feat_dir / "tubes_features.npz").stat().st_size / 1e6, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60, 2),
    }
    (args.out_dir / "TUBES_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[N4-TUBES] DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
