"""Stage 2 N2 — R2: Strictly causal person–object interaction head & geometric baseline.

One-way dependency: imports pure primitives from `online_lvc_v2.layers` and `online_lvc_pt.r1_model`.
No pretrained weights are loaded here (AGENTS.md §3b.1).

Canonical 6-class surveillance object-interaction taxonomy (plus `"unknown"` abstention, RULES §3):
  0: `none`             (talking to person, sitting down, standing up)
  1: `vehicle`          (entering/exiting/loading/unloading vehicle, opening/closing vehicle door/trunk)
  2: `facility_door`    (opening/closing facility door, entering/exiting scene through structure)
  3: `handheld_object`  (carrying heavy object, picking up / putting down / transferring object, reading doc, purchasing)
  4: `phone`            (talking on phone, texting on phone)
  5: `bicycle`          (riding bicycle)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.meva_crops import box_iou
from online_lvc_pt.r1_model import (
    TRAJ_FEAT_DIM,
    camera_invariant_trajectory,
    causal_ema_smooth_traj,
    causal_frame_diff,
)
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

R2_INTERACTION_CLASSES: tuple[str, ...] = (
    "none",
    "vehicle",
    "facility_door",
    "handheld_object",
    "phone",
    "bicycle",
)
R2_CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(R2_INTERACTION_CLASSES)}
R2_UNKNOWN = "unknown"

# Exact deterministic mapping from the 22 MEVA person-action labels to the 6 R2 interaction classes.
MEVA_TO_R2_INTERACTION: dict[str, str] = {
    "person_talks_to_person": "none",
    "person_sits_down": "none",
    "person_stands_up": "none",
    "person_enters_vehicle": "vehicle",
    "person_exits_vehicle": "vehicle",
    "person_opens_vehicle_door": "vehicle",
    "person_closes_vehicle_door": "vehicle",
    "person_loads_vehicle": "vehicle",
    "person_unloads_vehicle": "vehicle",
    "person_opens_trunk": "vehicle",
    "person_closes_trunk": "vehicle",
    "person_opens_facility_door": "facility_door",
    "person_closes_facility_door": "facility_door",
    "person_enters_scene_through_structure": "facility_door",
    "person_exits_scene_through_structure": "facility_door",
    "person_carries_heavy_object": "handheld_object",
    "person_picks_up_object": "handheld_object",
    "person_puts_down_object": "handheld_object",
    "person_transfers_object": "handheld_object",
    "person_reads_document": "handheld_object",
    "person_interacts_with_laptop": "handheld_object",
    "person_purchases": "handheld_object",
    "person_talks_on_phone": "phone",
    "person_texts_on_phone": "phone",
    "person_rides_bicycle": "bicycle",
}

R2_CLIP_PROMPTS: dict[str, str] = {
    "none": "A surveillance camera view of a person standing, sitting, or talking without handling an object",
    "vehicle": "A surveillance camera view of a person interacting with a car, truck, or vehicle door",
    "facility_door": "A surveillance camera view of a person opening, closing, or walking through a building door",
    "handheld_object": "A surveillance camera view of a person carrying, picking up, putting down, or holding a bag or object",
    "phone": "A surveillance camera view of a person holding, texting on, or talking on a cell phone",
    "bicycle": "A surveillance camera view of a person riding or pushing a bicycle",
}

# 4 COCO object groups directly detected by D-FINE-M for live geometric proximity features (4 groups x 4 feats = 16).
COCO_OBJ_GROUPS: tuple[str, ...] = ("vehicle", "handheld_object", "phone", "bicycle")
OBJ_CTX_DIM = len(COCO_OBJ_GROUPS) * 4  # [present_score, inv_dist, iou, upper_body_overlap] per group


def map_meva_label_to_r2(label: str) -> int:
    """Map a MEVA person action label to its integer R2 interaction class index."""
    if label not in MEVA_TO_R2_INTERACTION:
        raise KeyError(f"Unmapped MEVA label for R2 interaction: {label!r}")
    return R2_CLASS_TO_IDX[MEVA_TO_R2_INTERACTION[label]]


def compute_person_object_context(
    person_box: Sequence[float],
    object_boxes: np.ndarray,
    object_scores: np.ndarray,
    object_groups: Sequence[str],
) -> np.ndarray:
    """Strictly per-frame causal `[16]` proximity feature vector between one person box and COCO objects.

    For each of the 4 COCO object groups (`vehicle`, `handheld_object`, `phone`, `bicycle`), extracts:
      `[best_score, max_proximity, max_iou, max_upper_overlap]`
    where `proximity = exp(-center_dist / max(person_h, 1.0))` is scale-normalized and camera-invariant.
    """
    out = np.zeros((OBJ_CTX_DIM,), dtype=np.float32)
    px1, py1, px2, py2 = (float(person_box[0]), float(person_box[1]), float(person_box[2]), float(person_box[3]))
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    if pw <= 1.0 or ph <= 1.0 or len(object_boxes) == 0:
        return out
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    # Upper-body/hand region (top 65% of person box) where phone/carried objects typically overlap.
    upper_box = (px1, py1, px2, py1 + 0.65 * ph)

    grp_idx = {g: i for i, g in enumerate(COCO_OBJ_GROUPS)}
    for k in range(len(object_boxes)):
        g = object_groups[k]
        if g not in grp_idx:
            continue
        gi = grp_idx[g]
        ob = object_boxes[k]
        sc = float(object_scores[k])
        ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
        dist_norm = float(np.hypot(ocx - pcx, ocy - pcy) / max(ph, pw, 1.0))
        prox = float(np.exp(-dist_norm))
        iou = box_iou(person_box, ob)
        # Intersection over object area (IoA) with upper torso/hands so small objects (phone/cup) score 1.0 when held.
        ix1 = max(upper_box[0], float(ob[0]))
        iy1 = max(upper_box[1], float(ob[1]))
        ix2 = min(upper_box[2], float(ob[2]))
        iy2 = min(upper_box[3], float(ob[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        obj_area = max(1.0, (float(ob[2]) - float(ob[0])) * (float(ob[3]) - float(ob[1])))
        up_ioa = min(1.0, inter / obj_area)
        base = gi * 4
        if prox * sc > out[base + 1] * max(out[base], 1e-4):
            out[base] = sc
            out[base + 1] = prox
            out[base + 2] = iou
            out[base + 3] = up_ioa
    return out


def pure_distance_interaction_rule(obj_ctx: np.ndarray) -> tuple[str, float]:
    """Non-learned pure geometric/distance baseline on `[16]` COCO person-object context (DE_XUAT §1).

    Returns `(predicted_class_name, rule_confidence)`. Used as the required non-trained comparator.
    """
    best_cls, best_val = "none", 0.0
    thresholds = {"vehicle": 0.35, "handheld_object": 0.40, "phone": 0.45, "bicycle": 0.35}
    for gi, grp in enumerate(COCO_OBJ_GROUPS):
        sc, prox, iou, up_ioa = (float(obj_ctx[gi * 4 + j]) for j in range(4))
        score = sc * (0.45 * prox + 0.15 * iou + 0.40 * up_ioa)
        if score >= thresholds[grp] and score > best_val:
            best_cls, best_val = grp, score
    return best_cls, round(best_val, 4)


def spatial_trajectory_rule_predict(traj_seq: np.ndarray) -> np.ndarray:
    """Non-learned pure geometry/kinematics baseline `[N, T, 8] -> [N, 6]` probabilities on MEVA trajectories.

    Uses only shift-invariant border proximity, speed, and aspect-ratio change (zero learned weights):
      - Near image border (`min_border < 0.08`) or entering/exiting motion -> `facility_door`
      - Fast horizontal motion (`mean_speed > 0.045`) -> `bicycle` / `vehicle`
      - Vertical aspect contraction/expansion (`|d_aspect| > 0.12`) -> `none` (sit/stand)
      - Otherwise mild prior split between `handheld_object` and `none`.
    """
    n = len(traj_seq)
    probs = np.full((n, len(R2_INTERACTION_CLASSES)), 0.05, dtype=np.float32)
    for i in range(n):
        tr = traj_seq[i]
        valid = (tr[:, 2] > 1e-4) & (tr[:, 3] > 1e-4)
        if not bool(valid.any()):
            probs[i, R2_CLASS_TO_IDX["facility_door"]] = 0.50
            probs[i, R2_CLASS_TO_IDX["none"]] = 0.25
            continue
        cx, cy, w, h = tr[valid, 0], tr[valid, 1], tr[valid, 2], tr[valid, 3]
        dcx, dcy = tr[valid, 4], tr[valid, 5]
        border = np.minimum(np.minimum(cx, 1.0 - cx), np.minimum(cy, 1.0 - cy))
        min_b = float(border.min())
        speed = float(np.sqrt(dcx * dcx + dcy * dcy).mean())
        aspect = np.log(np.maximum(h, 1e-3) / np.maximum(w, 1e-3))
        asp_span = float(aspect.max() - aspect.min()) if len(aspect) > 1 else 0.0
        if min_b < 0.09:
            probs[i, R2_CLASS_TO_IDX["facility_door"]] = 0.65
        elif speed > 0.05:
            probs[i, R2_CLASS_TO_IDX["vehicle"]] = 0.55
            probs[i, R2_CLASS_TO_IDX["bicycle"]] = 0.20
        elif asp_span > 0.22:
            probs[i, R2_CLASS_TO_IDX["none"]] = 0.60
        else:
            probs[i, R2_CLASS_TO_IDX["handheld_object"]] = 0.45
            probs[i, R2_CLASS_TO_IDX["none"]] = 0.30
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


@dataclass(frozen=True)
class R2Config:
    num_classes: int = len(R2_INTERACTION_CLASSES)
    clip_dim: int = 1024
    traj_dim: int = TRAJ_FEAT_DIM
    obj_ctx_dim: int = 0  # set to OBJ_CTX_DIM (16) when live COCO object detections are fed
    d_model: int = 192
    traj_d_model: int = 96
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.3
    use_appearance: bool = True
    use_trajectory: bool = True
    use_temporal: bool = True
    use_clip_diff: bool = True
    use_valid_mask: bool = True
    ema_alpha: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class R2ObjectInteractionHead(nn.Module):
    """Strictly causal person–object interaction head (appearance + trajectory + optional COCO object context)."""

    def __init__(self, cfg: R2Config) -> None:
        super().__init__()
        if not cfg.use_appearance and not cfg.use_trajectory and cfg.obj_ctx_dim <= 0:
            raise ValueError("R2Config requires at least one enabled input stream")
        self.cfg = cfg
        d = cfg.d_model
        tr_in = cfg.traj_dim + (2 if cfg.use_valid_mask else 0)

        if cfg.use_appearance:
            in_app = cfg.clip_dim * (2 if (cfg.use_temporal and cfg.use_clip_diff) else 1)
            self.app_norm = nn.LayerNorm(in_app)
            self.app_proj = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(in_app, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
            if cfg.use_temporal:
                self.app_blocks = nn.ModuleList(
                    CausalEncoderBlock(dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                    for _ in range(cfg.num_layers)
                )
            else:
                self.app_static = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout))
            self.app_out_norm = RMSNorm(d)
            self.app_head = nn.Linear(d, cfg.num_classes)

        if cfg.use_trajectory:
            dt = cfg.traj_d_model
            self.traj_norm = nn.LayerNorm(tr_in)
            self.traj_proj = nn.Sequential(nn.Linear(tr_in, dt), nn.GELU(), nn.Dropout(cfg.dropout * 0.5))
            self.traj_blocks = nn.ModuleList(
                CausalEncoderBlock(dim=dt, num_heads=max(2, cfg.num_heads // 2), dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                for _ in range(cfg.num_layers)
            )
            self.traj_out_norm = RMSNorm(dt)
            self.traj_head = nn.Linear(dt, cfg.num_classes)

        if cfg.obj_ctx_dim > 0:
            dt = cfg.traj_d_model
            self.obj_norm = nn.LayerNorm(cfg.obj_ctx_dim)
            self.obj_proj = nn.Sequential(nn.Linear(cfg.obj_ctx_dim, dt), nn.GELU(), nn.Dropout(cfg.dropout * 0.5))
            self.obj_head = nn.Linear(dt, cfg.num_classes)

        if cfg.use_appearance and cfg.use_trajectory:
            dt = cfg.traj_d_model
            self.gate_mlp = nn.Sequential(
                nn.Linear(d + dt + 2, dt),
                nn.GELU(),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Linear(dt, cfg.num_classes),
            )
            nn.init.constant_(self.gate_mlp[-1].bias, -1.0)

    def forward_sequence(
        self,
        clip_seq: torch.Tensor | None = None,
        traj_seq: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        obj_ctx_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return strictly causal per-step `logits` `[B, T, C]`."""
        out: dict[str, torch.Tensor] = {}
        h_app: torch.Tensor | None = None
        logits_app: torch.Tensor | None = None
        if self.cfg.use_appearance:
            if clip_seq is None:
                raise ValueError("clip_seq required when use_appearance=True")
            app_in = torch.cat([clip_seq, causal_frame_diff(clip_seq)], dim=-1) if (self.cfg.use_temporal and self.cfg.use_clip_diff) else clip_seq
            h_app = self.app_proj(self.app_norm(app_in))
            if self.cfg.use_temporal:
                for blk in self.app_blocks:
                    h_app = blk(h_app, is_causal=True)
            else:
                t_len = h_app.shape[1]
                denom = torch.arange(1, t_len + 1, device=h_app.device, dtype=h_app.dtype).view(1, t_len, 1)
                h_app = self.app_static(torch.cumsum(h_app, dim=1) / denom)
            h_app = self.app_out_norm(h_app)
            logits_app = self.app_head(h_app)
            out["logits_app"] = logits_app
            out["hidden"] = h_app

        h_tr: torch.Tensor | None = None
        logits_tr: torch.Tensor | None = None
        rel_2ch: torch.Tensor | None = None
        if self.cfg.use_trajectory:
            if traj_seq is None:
                raise ValueError("traj_seq required when use_trajectory=True")
            sm = causal_ema_smooth_traj(traj_seq, valid_mask=valid_mask, alpha=self.cfg.ema_alpha)
            vm = ((sm[..., 2] > 1e-4) & (sm[..., 3] > 1e-4)).to(sm.dtype) if valid_mask is None else valid_mask.to(sm.dtype).clamp(0.0, 1.0)
            t_len = sm.shape[1]
            denom = torch.arange(1, t_len + 1, device=sm.device, dtype=sm.dtype).view(1, t_len)
            rel_2ch = torch.stack([vm, torch.cumsum(vm, dim=1) / denom], dim=-1)
            tr_inv = camera_invariant_trajectory(sm, valid_mask=vm if self.cfg.use_valid_mask else None)
            h_tr = self.traj_proj(self.traj_norm(tr_inv))
            for blk in self.traj_blocks:
                h_tr = blk(h_tr, is_causal=True)
            h_tr = self.traj_out_norm(h_tr)
            logits_tr = self.traj_head(h_tr)
            out["logits_tr"] = logits_tr

        if logits_app is not None and logits_tr is not None:
            assert h_app is not None and h_tr is not None and rel_2ch is not None
            gate = torch.sigmoid(self.gate_mlp(torch.cat([h_app.detach(), h_tr, rel_2ch], dim=-1))) * rel_2ch[..., 1:2]
            logits = logits_app + gate * logits_tr
            out["gate"] = gate
        elif logits_app is not None:
            logits = logits_app
        elif logits_tr is not None:
            logits = logits_tr
            out["hidden"] = h_tr
        else:
            logits = None

        if self.cfg.obj_ctx_dim > 0 and obj_ctx_seq is not None:
            h_obj = self.obj_proj(self.obj_norm(obj_ctx_seq))
            logits_obj = self.obj_head(h_obj)
            out["logits_obj"] = logits_obj
            logits = logits_obj if logits is None else (logits + logits_obj)

        assert logits is not None
        out["logits"] = logits
        return out

    def forward(
        self,
        clip_seq: torch.Tensor | None = None,
        traj_seq: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        obj_ctx_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        seq = self.forward_sequence(clip_seq, traj_seq, valid_mask=valid_mask, obj_ctx_seq=obj_ctx_seq)
        out: dict[str, torch.Tensor] = {"logits": seq["logits"][:, -1], "seq_logits": seq["logits"]}
        for k in ("logits_app", "logits_tr", "logits_obj", "gate", "hidden"):
            if k in seq:
                out[k] = seq[k][:, -1]
        return out
