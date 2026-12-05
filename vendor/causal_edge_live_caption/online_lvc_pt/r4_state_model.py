"""Stage 2 N3 — R4: Strictly causal temporal state, anti-flicker & event-boundary model + Event Table emitter.

One-way dependency: imports pure primitives from `online_lvc_v2.layers` (AGENTS.md §3b.6).
No pretrained weights are loaded here.

Strict causality (AGENTS.md §3b.3):
  - `build_r4_step_features` uses ONLY step `t` and step `t-1` (step change = 0 at `t=0`).
  - `R4StateBoundaryModel` uses `CausalEncoderBlock(..., is_causal=True)` so tick `t` has zero
    dependence on ticks `t+1..L-1`.
  - Non-learned baselines (`causal_median_filter`, `causal_ema_hysteresis`) are also strictly causal.
  - `emit_event_table_causal` emits structured `[start_sec, end_sec)` Event Table rows with `"unknown"`
    abstention (RULES §3) for Stage 3 C2 captioning.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

R1_NUM_CLASSES = 22
R2_NUM_CLASSES = 6
R3_NUM_ATTRS = 4
R4_OBS_DIM = R1_NUM_CLASSES + R2_NUM_CLASSES + R3_NUM_ATTRS + 4  # 36


def build_r4_step_features(
    r1_probs: np.ndarray,
    r2_probs: np.ndarray,
    r3_probs: np.ndarray,
    det_valid: np.ndarray,
) -> np.ndarray:
    """Build strictly causal `[L, 36]` per-tick observation tensor for R4 from R1/R2/R3 probabilities.

    Extra 4 causal diagnostic channels at tick `t`:
      - `r1_max_conf`: `max_c P_R1(c | <= t)`
      - `r1_norm_entropy`: normalized Shannon entropy of `P_R1` in `[0, 1]`
      - `r1_step_l1_change`: `0.5 * ||P_R1[t] - P_R1[t-1]||_1` (`0` at `t=0`)
      - `det_valid`: `1.0` if detector matched at tick `t`, else `0.0`
    """
    p1 = np.clip(r1_probs.astype(np.float32), 1e-6, 1.0)
    p1 = p1 / p1.sum(axis=-1, keepdims=True)
    p2 = np.clip(r2_probs.astype(np.float32), 1e-6, 1.0)
    p2 = p2 / p2.sum(axis=-1, keepdims=True)
    p3 = np.clip(r3_probs.astype(np.float32), 0.0, 1.0)

    max_conf = p1.max(axis=-1, keepdims=True)
    ent = -(p1 * np.log(p1)).sum(axis=-1, keepdims=True) / float(np.log(p1.shape[-1]))
    l1_diff = np.zeros_like(max_conf)
    if len(p1) > 1:
        l1_diff[1:] = 0.5 * np.abs(p1[1:] - p1[:-1]).sum(axis=-1, keepdims=True)
    val = det_valid.astype(np.float32).reshape(-1, 1)
    return np.concatenate([p1, p2, p3, max_conf, ent, l1_diff, val], axis=-1).astype(np.float32)


@dataclass(frozen=True)
class R4Config:
    obs_dim: int = R4_OBS_DIM
    num_actions: int = R1_NUM_CLASSES
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.25
    max_seq_len: int = 256

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class R4StateBoundaryModel(nn.Module):
    """Strictly causal temporal state refinement + event-boundary detector (with anti-flicker residual)."""

    def __init__(self, cfg: R4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.in_norm = nn.LayerNorm(cfg.obs_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(cfg.obs_dim, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.blocks = nn.ModuleList(
            CausalEncoderBlock(
                dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=cfg.max_seq_len,
            )
            for _ in range(cfg.num_layers)
        )
        self.out_norm = RMSNorm(d)
        # Residual action-state refiner anchored on calibrated log(P_R1) so R4 never loses R1 calibration.
        self.state_delta = nn.Linear(d, cfg.num_actions)
        nn.init.zeros_(self.state_delta.weight)
        nn.init.zeros_(self.state_delta.bias)
        self.state_res_scale = nn.Parameter(torch.tensor(0.5))

        # Strictly causal event-start boundary detector: uses hidden[t] + causal hidden diff (h[t] - h[t-1]).
        self.boundary_head = nn.Sequential(
            nn.Linear(d * 2 + 1, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
            nn.Linear(d // 2, 1),
        )

    def forward(self, obs_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward `[B, L, obs_dim]` -> strictly causal `state_logits` `[B, L, C]` & `boundary_logits` `[B, L]`."""
        h = self.in_proj(self.in_norm(obs_seq))
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        h = self.out_norm(h)

        # Residual over calibrated R1 log-probs (first `num_actions` channels of obs_seq).
        r1_logp = torch.log(obs_seq[..., : self.cfg.num_actions].clamp(min=1e-5))
        state_logits = r1_logp + self.state_res_scale * self.state_delta(h)

        h_diff = torch.zeros_like(h)
        if h.shape[1] > 1:
            h_diff[:, 1:] = h[:, 1:] - h[:, :-1]
        l1_change = obs_seq[..., self.cfg.num_actions + R2_NUM_CLASSES + R3_NUM_ATTRS + 2 : self.cfg.num_actions + R2_NUM_CLASSES + R3_NUM_ATTRS + 3]
        b_in = torch.cat([h, h_diff, l1_change], dim=-1)
        boundary_logits = self.boundary_head(b_in).squeeze(-1)
        return {"state_logits": state_logits, "boundary_logits": boundary_logits, "hidden": h}


# ── Strictly Causal Non-Learned Baselines (DE_XUAT_HUONG_A_PRETRAIN.md §1) ──


def causal_median_filter_decode(r1_probs: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Simple causal sliding-window mode/median baseline over `t-window+1..t` (no future lookahead)."""
    raw = r1_probs.argmax(axis=1)
    n = len(raw)
    smooth = np.empty(n, dtype=np.int64)
    bounds = np.zeros(n, dtype=bool)
    for t in range(n):
        lo = max(0, t - window + 1)
        counts = Counter(raw[lo : t + 1].tolist())
        # Tie-break deterministically in favor of the most recent label in window (causal).
        best_c = max(counts.keys(), key=lambda c: (counts[c], -list(reversed(raw[lo : t + 1].tolist())).index(c)))
        smooth[t] = int(best_c)
        if t > 0 and smooth[t] != smooth[t - 1]:
            bounds[t] = True
    return smooth, bounds


def causal_ema_hysteresis_decode(
    r1_probs: np.ndarray,
    alpha: float = 0.45,
    hysteresis: float = 0.12,
    min_dwell: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal EMA probability smoothing + hysteresis switch threshold + minimum dwell baseline."""
    n, n_cls = r1_probs.shape
    ema = np.zeros((n, n_cls), dtype=np.float32)
    pred = np.zeros(n, dtype=np.int64)
    bounds = np.zeros(n, dtype=bool)
    cur_c = int(r1_probs[0].argmax())
    dwell = 0
    for t in range(n):
        ema[t] = r1_probs[t] if t == 0 else (alpha * r1_probs[t] + (1.0 - alpha) * ema[t - 1])
        cand = int(ema[t].argmax())
        if t == 0:
            cur_c = cand
            dwell = 1
        elif cand != cur_c and dwell >= min_dwell and (ema[t, cand] - ema[t, cur_c] >= hysteresis):
            cur_c = cand
            bounds[t] = True
            dwell = 1
        else:
            dwell += 1
        pred[t] = cur_c
    return pred, bounds, ema


def decode_r4_online(
    state_probs: np.ndarray,
    boundary_probs: np.ndarray,
    boundary_thresh: float = 0.45,
    min_dwell: int = 4,
    segment_pool: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly online causal R4 decoder combining boundary detections with causal segment-reset pooling.

    When `segment_pool=True`, maintains a strictly causal running probability mean from the most recent
    detected boundary `seg_start <= t` up to `t` (resetting immediately on a detected boundary), which
    eliminates intra-event flicker without introducing boundary lag.
    """
    n = len(state_probs)
    pred = np.zeros(n, dtype=np.int64)
    bounds = np.zeros(n, dtype=bool)
    last_b = -min_dwell
    seg_start = 0
    acc = np.zeros_like(state_probs[0], dtype=np.float64)
    for t in range(n):
        if t > 0 and (t - last_b) >= min_dwell and float(boundary_probs[t]) >= boundary_thresh:
            bounds[t] = True
            last_b = t
            seg_start = t
            acc = state_probs[t].astype(np.float64)
        else:
            acc = state_probs[t].astype(np.float64) if t == 0 else (acc + state_probs[t].astype(np.float64))
        if segment_pool:
            pred[t] = int((acc / float(t - seg_start + 1)).argmax())
        else:
            pred[t] = int(state_probs[t].argmax())
    return pred, bounds


# ── Boundary F1 & Anti-Flicker Evaluation ──


def match_boundaries_1to1(true_idx: list[int], pred_idx: list[int], tol: int = 1) -> tuple[int, int, int]:
    """Strict 1-to-1 earliest-match boundary TP/FP/FN within `|p - t| <= tol`."""
    used = [False] * len(true_idx)
    tp = 0
    for p in sorted(pred_idx):
        best_j = -1
        best_d = tol + 1
        for j, t in enumerate(true_idx):
            if not used[j] and abs(p - t) <= tol and abs(p - t) < best_d:
                best_d = abs(p - t)
                best_j = j
        if best_j >= 0:
            used[best_j] = True
            tp += 1
    fp = len(pred_idx) - tp
    fn = len(true_idx) - tp
    return tp, fp, fn


def evaluate_timeline_predictions(
    timelines: list[dict[str, Any]],
    pred_labels_list: list[np.ndarray],
    pred_bounds_list: list[np.ndarray],
    n_classes: int = R1_NUM_CLASSES,
    pred_probs_list: list[np.ndarray] | None = None,
    unknown_thresh: float | None = None,
) -> dict[str, Any]:
    """Compute Boundary F1 (±1, ±2 ticks), step Top-1/Macro-F1, intra-event flicker, and segment ratio."""
    tp1 = fp1 = fn1 = 0
    tp2 = fp2 = fn2 = 0
    within_pairs = 0
    within_flips = 0
    n_true_segs = 0
    n_pred_segs = 0
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []

    for tl, p_lbl, p_bnd in zip(timelines, pred_labels_list, pred_bounds_list, strict=True):
        y = tl["y_step"]
        ev_id = tl["event_slot"]
        true_b = [int(t) for t in range(1, len(y)) if bool(tl["b_step"][t])]
        pred_b = [int(t) for t in range(1, len(y)) if bool(p_bnd[t])]

        a1, b1, c1 = match_boundaries_1to1(true_b, pred_b, tol=1)
        tp1 += a1
        fp1 += b1
        fn1 += c1
        a2, b2, c2 = match_boundaries_1to1(true_b, pred_b, tol=2)
        tp2 += a2
        fp2 += b2
        fn2 += c2

        for t in range(1, len(y)):
            if ev_id[t] == ev_id[t - 1]:
                within_pairs += 1
                if p_lbl[t] != p_lbl[t - 1]:
                    within_flips += 1

        n_true_segs += len(true_b) + 1
        n_pred_segs += len(pred_b) + 1
        all_y.append(y)
        all_p.append(p_lbl)

    if pred_probs_list is not None:
        for pr in pred_probs_list:
            all_conf.append(pr.max(axis=1))

    y_cat = np.concatenate(all_y)
    p_cat = np.concatenate(all_p)
    step_acc = float((y_cat == p_cat).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((y_cat == c) & (p_cat == c)).sum())
        fp = int(((y_cat != c) & (p_cat == c)).sum())
        fn = int(((y_cat == c) & (p_cat != c)).sum())
        if tp + fn > 0:
            f1s.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)

    def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    out: dict[str, Any] = {
        "boundary_tol1": _prf(tp1, fp1, fn1),
        "boundary_tol2": _prf(tp2, fp2, fn2),
        "step_top1_acc": round(step_acc, 4),
        "step_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "intra_event_flicker": round(within_flips / max(1, within_pairs), 4),
        "seg_count_ratio": round(n_pred_segs / max(1, n_true_segs), 3),
        "n_true_boundaries": tp1 + fn1,
        "n_pred_boundaries": tp1 + fp1,
    }
    if all_conf and unknown_thresh is not None:
        conf_cat = np.concatenate(all_conf)
        keep = conf_cat >= unknown_thresh
        out["unknown_abstention"] = {
            "threshold": unknown_thresh,
            "coverage": round(float(keep.mean()), 4),
            "unknown_rate": round(float(1.0 - keep.mean()), 4),
            "selective_step_acc": round(float((y_cat[keep] == p_cat[keep]).mean()), 4) if keep.any() else 0.0,
        }
    return out


# ── Online Evidence-Backed Event Table Emitter (Stage 3 C2 Interface) ──


@dataclass
class EventTableRow:
    track_id: int
    start_sec: float
    end_sec: float
    action: str
    action_conf: float
    object_interaction: str
    object_conf: float
    clothing: str
    carry_items: list[str]
    zone: str
    n_ticks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def emit_event_table_causal(
    track_id: int,
    timestamps_sec: list[float],
    r4_state_probs: np.ndarray,
    r4_boundaries: np.ndarray,
    r2_probs: np.ndarray,
    r3_probs: np.ndarray,
    action_names: list[str],
    object_names: list[str],
    carry_names: list[str],
    clothing: str = "unknown",
    zone: str = "scene",
    action_unknown_thresh: float = 0.46,
    object_unknown_thresh: float = 0.50,
    carry_thresholds: list[float] | None = None,
) -> list[EventTableRow]:
    """Segment a person's timeline into strictly `[start_sec, end_sec)` evidence-backed Event Table rows.

    Enforces RULES §3: emits `"unknown"` whenever action or object confidence falls below threshold.
    """
    n = len(timestamps_sec)
    if n == 0:
        return []
    seg_starts = [0] + [t for t in range(1, n) if bool(r4_boundaries[t])]
    seg_ends = seg_starts[1:] + [n]
    c_th = carry_thresholds or [0.5] * len(carry_names)
    rows: list[EventTableRow] = []
    for s, e in zip(seg_starts, seg_ends, strict=True):
        mean_act = r4_state_probs[s:e].mean(axis=0)
        act_i = int(mean_act.argmax())
        act_conf = float(mean_act[act_i])
        act_label = action_names[act_i] if act_conf >= action_unknown_thresh else "unknown"

        mean_obj = r2_probs[s:e].mean(axis=0)
        obj_i = int(mean_obj.argmax())
        obj_conf = float(mean_obj[obj_i])
        obj_label = object_names[obj_i] if obj_conf >= object_unknown_thresh else "unknown"

        mean_r3 = r3_probs[s:e].mean(axis=0)
        carry = [carry_names[k] for k in range(len(carry_names)) if float(mean_r3[k]) >= c_th[k]]

        dt = (timestamps_sec[e - 1] - timestamps_sec[e - 2]) if (e - s >= 2) else 1.0
        end_sec = timestamps_sec[e] if e < n else (timestamps_sec[e - 1] + max(0.5, dt))
        rows.append(EventTableRow(
            track_id=track_id,
            start_sec=round(float(timestamps_sec[s]), 2),
            end_sec=round(float(end_sec), 2),
            action=act_label,
            action_conf=round(act_conf, 4),
            object_interaction=obj_label,
            object_conf=round(obj_conf, 4),
            clothing=clothing,
            carry_items=carry,
            zone=zone,
            n_ticks=int(e - s),
        ))
    return rows
