"""Stage 3: End-to-end strictly causal live per-person recognition -> Event Table -> C2 captioning pipeline.

Connects frozen pretrained infrastructure (`online_lvc_pt/infra/`: Apache-2.0 D-FINE-M, clean 0-AGPL
CausalByteTracker, MIT CLIP ViT-L/14) with all 5 self-trained causal modules (`R1`, `R2`, `R3`, `R4`, `C2`).
Zero VLM on the live path (DE_XUAT_HUONG_A_PRETRAIN.md §0.4). Zero demographic inference (§0.2).
All track state stays strictly in memory during the session.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.c2_event_captioner import (
    C2Config,
    C2EvidenceCaptionDecoder,
    C2WordTokenizer,
    summarize_interval_from_event_table,
)
from online_lvc_pt.infra.clip_encoder import (
    CLIP_MEAN,
    CLIP_STD,
    INPUT_SIZE,
    FrozenClipImageEncoder,
)
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r1_model import R1Config, R1PersonActionHead, apply_temperature
from online_lvc_pt.r2_interaction import (
    R2_INTERACTION_CLASSES,
    R2Config,
    R2ObjectInteractionHead,
    compute_person_object_context,
    pure_distance_interaction_rule,
)
from online_lvc_pt.r3_attributes import (
    R3_CARRY_ATTRS,
    R3CarryAttributeHead,
    R3CarryConfig,
    extract_upper_clothing_color_from_crop,
)
from online_lvc_pt.r4_state_model import (
    EventTableRow,
    R4Config,
    R4StateBoundaryModel,
    build_r4_step_features,
    decode_r4_online,
    emit_event_table_causal,
)


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _preprocess_crop_gpu(frame_1: torch.Tensor, box: tuple[int, int, int, int], mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = box
    crop = frame_1[:, :, y1:y2, x1:x2]
    if crop.device.type == "mps":
        crop = crop.cpu()
    h, w = crop.shape[-2:]
    scale = INPUT_SIZE / min(h, w)
    nh, nw = max(INPUT_SIZE, round(h * scale)), max(INPUT_SIZE, round(w * scale))
    resized = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - INPUT_SIZE) // 2, (nw - INPUT_SIZE) // 2
    return (resized[:, :, top : top + INPUT_SIZE, left : left + INPUT_SIZE].to(mean_t.device) - mean_t) / std_t


@dataclass
class _TrackHistory:
    track_id: int
    timestamps: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    clip_cls: list[np.ndarray] = field(default_factory=list)
    clothing_votes: Counter[str] = field(default_factory=Counter)
    zones: list[str] = field(default_factory=list)
    r1_probs: list[np.ndarray] = field(default_factory=list)
    r2_probs: list[np.ndarray] = field(default_factory=list)
    r3_probs: list[np.ndarray] = field(default_factory=list)
    det_valid: list[float] = field(default_factory=list)
    coco_rule_objs: list[str] = field(default_factory=list)


class LivePerPersonPipeline:
    """Strictly causal live surveillance pipeline: D-FINE-M -> Tracker -> CLIP crop -> R1/R2/R3/R4 -> C2."""

    def __init__(
        self,
        part_a_dir: Path = Path("output/pt_n1_part_a"),
        n2_dir: Path = Path("output/pt_n2"),
        n3_dir: Path = Path("output/pt_n3"),
        stage3_dir: Path = Path("output/pt_stage3"),
        device: str = "cuda",
        max_active_tracks: int = 8,
    ) -> None:
        self.device = device
        self.heads_device = "cpu" if device == "mps" else device
        self.max_active_tracks = max_active_tracks
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32

        # 1. Frozen infrastructure (strictly inside online_lvc_pt/infra/)
        self.detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=self.dtype)
        self.clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=self.dtype)
        self.mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        # 2. Load locked self-trained R1 (dual OOF blend)
        part_a_rep = json.loads((part_a_dir / "N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
        b_info = part_a_rep["variants"]["r1a_dual_oof_blend_det"]
        self.r1_w = float(b_info["blend_weight_oof"])
        self.r1_t_app = float(b_info["app_temp_oof"])
        self.r1_t_tr = float(b_info["traj_temp_oof"])
        self.r1_t_bl = float(b_info["temperature_oof"])
        self.r1_unknown_thresh = float(b_info["abstention_oof_selected"]["target_60"]["threshold"])
        self.r1_app_folds, self.action_names = self._load_ensemble(part_a_dir / "r1a_app_temporal_causal.pt", R1PersonActionHead, R1Config)
        self.r1_tr_folds, _ = self._load_ensemble(part_a_dir / "r1a_traj_only_ema.pt", R1PersonActionHead, R1Config)

        # 3. Load locked self-trained R2 & R3
        r2_raw = torch.load(n2_dir / "r2_late_gated_det.pt", map_location="cpu", weights_only=False)
        self.r2_temp = float(r2_raw.get("temperature_oof", 1.0))
        self.r2_unknown_thresh = float(r2_raw.get("abstention_target_75", {}).get("threshold", 0.55))
        self.r2_folds, _ = self._load_ensemble(n2_dir / "r2_late_gated_det.pt", R2ObjectInteractionHead, R2Config)

        r3_raw = torch.load(n2_dir / "r3_causal_temporal_det.pt", map_location="cpu", weights_only=False)
        self.r3_thresholds = [float(x) for x in r3_raw["thresholds_oof"]]
        self.r3_folds, _ = self._load_ensemble(n2_dir / "r3_causal_temporal_det.pt", R3CarryAttributeHead, R3CarryConfig)

        # 4. Load self-trained R4
        r4_raw = torch.load(n3_dir / "r4_causal_trained.pt", map_location="cpu", weights_only=False)
        self.r4_boundary_thresh = float(r4_raw["boundary_thresh_oof"])
        self.r4_min_dwell = int(r4_raw.get("min_dwell", 4))
        self.r4_cfg = R4Config(**r4_raw["config"])
        self.r4_models = []
        for f in r4_raw["folds"]:
            m = R4StateBoundaryModel(self.r4_cfg).to(self.heads_device).eval()
            m.load_state_dict({k: v.to(self.heads_device) for k, v in f["state_dict"].items()})
            self.r4_models.append(m)

        # 5. Load self-trained C2 verified captioner
        c2_raw = torch.load(stage3_dir / "c2_event_captioner.pt", map_location="cpu", weights_only=False)
        self.c2_tok = C2WordTokenizer(c2_raw["vocab"])
        self.c2_model = C2EvidenceCaptionDecoder(C2Config(**c2_raw["config"])).to(self.heads_device).eval()
        self.c2_model.load_state_dict({k: v.to(self.heads_device) for k, v in c2_raw["state_dict"].items()})

    def _load_ensemble(self, path: Path, model_cls: type[torch.nn.Module], cfg_cls: type[Any]) -> tuple[list[dict[str, Any]], list[str]]:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        cfg = cfg_cls(**raw["config"])
        folds = []
        for f in raw["folds"]:
            m = model_cls(cfg).to(self.heads_device).eval()
            m.load_state_dict({k: v.to(self.heads_device) for k, v in f["state_dict"].items()})
            folds.append({
                "model": m,
                "mean": torch.tensor(f["clip_mean"], device=self.heads_device, dtype=torch.float32),
                "std": torch.tensor(f["clip_std"], device=self.heads_device, dtype=torch.float32),
            })
        return folds, list(raw.get("classes", []))

    @torch.no_grad()
    def _infer_r1_r2_r3_batch(
        self, hists: list[_TrackHistory], img_w: int, img_h: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched strictly causal R1+R2+R3 for all `K` active tracks in one GPU pass (bit-identical to per-track).

        Because every head is strictly causal, reading `seq_logits[i, last_idx[i]]` on a zero-right-padded
        `[K, 8, ...]` batch is mathematically identical to unbatched inference on track `i`'s prefix `0..last_idx[i]`.
        """
        k = len(hists)
        c_np = np.zeros((k, 8, 1024), dtype=np.float32)
        t_np = np.zeros((k, 8, 8), dtype=np.float32)
        v_np = np.zeros((k, 8), dtype=np.float32)
        last_idx = np.zeros((k,), dtype=np.int64)
        for i, hist in enumerate(hists):
            win = min(8, len(hist.clip_cls))
            c_np[i, :win] = np.stack(hist.clip_cls[-win:], axis=0)
            t_np[i, :win] = trajectory_features(hist.boxes[-win:], img_w, img_h)
            v_np[i, :win] = 1.0
            last_idx[i] = win - 1

        c_seq = torch.from_numpy(c_np).to(self.heads_device)
        t_seq = torch.from_numpy(t_np).to(self.heads_device)
        v_seq = torch.from_numpy(v_np).to(self.heads_device)
        rows = torch.arange(k, device=self.heads_device)
        cols = torch.from_numpy(last_idx).to(self.heads_device)

        app_acc = torch.zeros((k, len(self.action_names)), device=self.heads_device)
        for f in self.r1_app_folds:
            lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"], None, valid_mask=v_seq)["logits"].float()
            app_acc += lg[rows, cols]
        app_l = (app_acc / len(self.r1_app_folds)).cpu().numpy()

        tr_acc = torch.zeros((k, len(self.action_names)), device=self.heads_device)
        for f in self.r1_tr_folds:
            lg = f["model"].forward_sequence(None, t_seq, valid_mask=v_seq)["logits"].float()
            tr_acc += lg[rows, cols]
        tr_l = (tr_acc / len(self.r1_tr_folds)).cpu().numpy()
        r1_p = apply_temperature((app_l / self.r1_t_app) + self.r1_w * (tr_l / self.r1_t_tr), self.r1_t_bl)

        r2_acc = torch.zeros((k, len(R2_INTERACTION_CLASSES)), device=self.heads_device)
        for f in self.r2_folds:
            lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"], t_seq, valid_mask=v_seq)["logits"].float()
            r2_acc += lg[rows, cols]
        r2_p = apply_temperature((r2_acc / len(self.r2_folds)).cpu().numpy(), self.r2_temp)

        r3_acc = torch.zeros((k, len(R3_CARRY_ATTRS)), device=self.heads_device)
        for f in self.r3_folds:
            lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"])["logits"].float()
            r3_acc += torch.sigmoid(lg[rows, cols])
        r3_p = (r3_acc / len(self.r3_folds)).cpu().numpy()
        return r1_p, r2_p, r3_p

    @torch.no_grad()
    def _finalize_track_rows(self, hist: _TrackHistory) -> list[EventTableRow]:
        """Run R4 over a track's causal tick sequence and emit evidence-backed Event Table rows."""
        if len(hist.timestamps) < 2:
            return []
        p1 = np.stack(hist.r1_probs, axis=0)
        p2 = np.stack(hist.r2_probs, axis=0)
        p3 = np.stack(hist.r3_probs, axis=0)
        vm = np.array(hist.det_valid, dtype=np.float32)
        obs = torch.from_numpy(build_r4_step_features(p1, p2, p3, vm)[None]).to(self.heads_device)
        st_p = np.mean([F.softmax(m(obs)["state_logits"][0], dim=-1).cpu().numpy() for m in self.r4_models], axis=0)
        bn_p = np.mean([torch.sigmoid(m(obs)["boundary_logits"][0]).cpu().numpy() for m in self.r4_models], axis=0)
        _, bnds = decode_r4_online(st_p, bn_p, boundary_thresh=self.r4_boundary_thresh, min_dwell=self.r4_min_dwell, segment_pool=True)
        clothing = hist.clothing_votes.most_common(1)[0][0] if hist.clothing_votes else "unknown"
        zone = Counter(hist.zones).most_common(1)[0][0] if hist.zones else "scene"
        return emit_event_table_causal(
            track_id=hist.track_id,
            timestamps_sec=hist.timestamps,
            r4_state_probs=st_p,
            r4_boundaries=bnds,
            r2_probs=p2,
            r3_probs=p3,
            action_names=self.action_names,
            object_names=list(R2_INTERACTION_CLASSES),
            carry_names=list(R3_CARRY_ATTRS),
            clothing=clothing,
            zone=zone,
            action_unknown_thresh=self.r1_unknown_thresh,
            object_unknown_thresh=self.r2_unknown_thresh,
            carry_thresholds=self.r3_thresholds,
        )

    @torch.no_grad()
    def process_video_stream(
        self,
        video_path: Path,
        max_seconds: float = 30.0,
        det_fps: float = 4.0,
        clip_hz: float = 1.0,
        summary_window_sec: float = 15.0,
    ) -> dict[str, Any]:
        """Stream a local video strictly causally and return Event Table, C2 captions, summaries & latency profile."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        step = max(1, round(src_fps / det_fps))
        clip_every_n = max(1, round(det_fps / clip_hz))

        tracker = CausalByteTracker()
        histories: dict[int, _TrackHistory] = {}
        timings: dict[str, list[float]] = {"det_ms": [], "tracker_ms": [], "clip_crop_ms": [], "r123_ms": [], "r4_ms": [], "c2_ms": []}
        crops_per_tick: list[int] = []
        coco_obj_counts: Counter[str] = Counter()

        frame_idx = 0
        det_tick = 0
        img_h = img_w = 0
        last_ts = 0.0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                ts = frame_idx / src_fps
                if ts > max_seconds:
                    break
                if frame_idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img_h, img_w = rgb.shape[:2]
                    last_ts = ts

                    _sync_cuda(self.device)
                    t0 = time.perf_counter()
                    det_out = self.detector.detect_persons_and_objects(rgb[None], person_threshold=0.25, object_threshold=0.30, batch_size=1)[0]
                    _sync_cuda(self.device)
                    timings["det_ms"].append((time.perf_counter() - t0) * 1000.0)
                    for ol in det_out["object_labels"]:
                        coco_obj_counts[ol] += 1

                    t1 = time.perf_counter()
                    active = tracker.update(det_out["person_boxes"], det_out["person_scores"], ts)
                    timings["tracker_ms"].append((time.perf_counter() - t1) * 1000.0)

                    # Run CLIP crop + R1/R2/R3 strictly at 1 Hz (or configured clip_hz) on top active tracks
                    if det_tick % clip_every_n == 0 and active:
                        # Prioritize largest/highest-confidence active tracks up to max_active_tracks
                        chosen = sorted(active, key=lambda r: -r["score"])[: self.max_active_tracks]
                        _sync_cuda(self.device)
                        tc0 = time.perf_counter()
                        frame_gpu = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                        pix_batch = []
                        for tr in chosen:
                            sq = square_padded_box(tr["box_xyxy"], img_w, img_h, pad_ratio=DEFAULT_PAD_RATIO)
                            pix_batch.append(_preprocess_crop_gpu(frame_gpu, sq, self.mean_t, self.std_t))
                        clip_out = self.clip_enc.encode(torch.cat(pix_batch, dim=0).to(dtype=self.dtype))
                        cls_np = clip_out["cls"].float().cpu().numpy()
                        _sync_cuda(self.device)
                        timings["clip_crop_ms"].append((time.perf_counter() - tc0) * 1000.0)
                        crops_per_tick.append(len(chosen))

                        _sync_cuda(self.device)
                        tr0 = time.perf_counter()
                        tick_hists: list[_TrackHistory] = []
                        for bi, tr in enumerate(chosen):
                            tid = tr["track_id"]
                            h = histories.setdefault(tid, _TrackHistory(track_id=tid))
                            h.timestamps.append(ts)
                            h.boxes.append([float(x) for x in tr["box_xyxy"]])
                            h.clip_cls.append(cls_np[bi])
                            h.det_valid.append(1.0)
                            h.zones.append(zone_from_box(tr["box_xyxy"], img_w, img_h))
                            # Privacy-safe torso clothing color from full-res crop
                            x1, y1, x2, y2 = [max(0, round(float(v))) for v in tr["box_xyxy"]]
                            col, _ = extract_upper_clothing_color_from_crop(rgb[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)])
                            if col != "unknown":
                                h.clothing_votes[col] += 1
                            ctx = compute_person_object_context(
                                tr["box_xyxy"], det_out["object_boxes"], det_out["object_scores"], det_out["object_groups"],
                            )
                            rule_obj, _ = pure_distance_interaction_rule(ctx)
                            h.coco_rule_objs.append(rule_obj)
                            tick_hists.append(h)

                        r1_b, r2_b, r3_b = self._infer_r1_r2_r3_batch(tick_hists, img_w, img_h)
                        for bi, h in enumerate(tick_hists):
                            h.r1_probs.append(r1_b[bi])
                            h.r2_probs.append(r2_b[bi])
                            h.r3_probs.append(r3_b[bi])
                        _sync_cuda(self.device)
                        timings["r123_ms"].append((time.perf_counter() - tr0) * 1000.0)
                    det_tick += 1
                frame_idx += 1
        finally:
            cap.release()

        # Run R4 + C2 verified captioning over all tracked anonymous people
        all_rows: list[EventTableRow] = []
        for tid in sorted(histories):
            _sync_cuda(self.device)
            t4 = time.perf_counter()
            rows_t = self._finalize_track_rows(histories[tid])
            _sync_cuda(self.device)
            if rows_t:
                timings["r4_ms"].append((time.perf_counter() - t4) * 1000.0)
                all_rows.extend(rows_t)

        captioned_rows: list[dict[str, Any]] = []
        unsup_total = priv_total = fallback_total = 0
        for r in all_rows:
            _sync_cuda(self.device)
            tc2 = time.perf_counter()
            cap_txt, aud = self.c2_model.generate_caption(r, self.c2_tok, verify=True)
            _sync_cuda(self.device)
            timings["c2_ms"].append((time.perf_counter() - tc2) * 1000.0)
            unsup_total += len(aud["unsupported_details"])
            priv_total += len(aud["privacy_violations"])
            fallback_total += int(aud.get("fallback_used", False))
            captioned_rows.append({"row": r.to_dict(), "caption": cap_txt, "faithful": aud["faithful"]})

        # Interval summaries every `summary_window_sec`
        def _c2_fn(row: EventTableRow) -> str:
            txt, _ = self.c2_model.generate_caption(row, self.c2_tok, verify=True)
            return txt

        summaries: list[dict[str, Any]] = []
        t_cur = 0.0
        end_lim = max(last_ts, summary_window_sec)
        while t_cur < end_lim - 0.1:
            summaries.append(summarize_interval_from_event_table(all_rows, t_cur, min(t_cur + summary_window_sec, end_lim), caption_fn=_c2_fn))
            t_cur += summary_window_sec

        def _stat(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"median_ms": 0.0, "p95_ms": 0.0, "n": 0}
            # Drop first warm-up sample if >= 3 samples
            v = vals[1:] if len(vals) >= 3 else vals
            return {"median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2), "n": len(vals)}

        lat = {k: _stat(v) for k, v in timings.items()}
        # Total real-time compute ms per 1.0 second of live video at det_fps=4 + clip_hz=1
        ms_per_video_sec = (
            det_fps * (lat["det_ms"]["median_ms"] + lat["tracker_ms"]["median_ms"])
            + clip_hz * (lat["clip_crop_ms"]["median_ms"] + lat["r123_ms"]["median_ms"])
            + lat["r4_ms"]["median_ms"]
            + lat["c2_ms"]["median_ms"]
        )
        return {
            "video": video_path.name,
            "resolution": [img_w, img_h],
            "duration_processed_sec": round(last_ts, 2),
            "det_fps": det_fps,
            "clip_hz": clip_hz,
            "n_tracks_total": len(histories),
            "n_event_rows": len(all_rows),
            "n_unclear_rows": sum(1 for r in all_rows if r.action == "unknown"),
            "mean_crops_per_sec": round(float(np.mean(crops_per_tick)), 2) if crops_per_tick else 0.0,
            "coco_objects_top5": coco_obj_counts.most_common(5),
            "faithfulness": {
                "unsupported_details_total": unsup_total,
                "privacy_violations_total": priv_total,
                "c2_fallback_count": fallback_total,
                "verified_faithful_pct": 100.0 if unsup_total == 0 and priv_total == 0 else 0.0,
            },
            "latency": {
                **lat,
                "compute_ms_per_1s_video": round(ms_per_video_sec, 1),
                "realtime_factor": round(ms_per_video_sec / 1000.0, 3),
                "realtime_ok": ms_per_video_sec < 1000.0,
            },
            "event_table": captioned_rows,
            "interval_summaries": summaries,
        }
