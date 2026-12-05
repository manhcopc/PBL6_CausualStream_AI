"""Stage 2 N2 — R3: Strictly causal, privacy-preserving appearance & carry-item attribute heads.

Privacy contract (DE_XUAT_HUONG_A_PRETRAIN.md §0.2 & RULES §3):
  - Describes an anonymous person ONLY via clothing (color, garment type) and carried/held items.
  - NEVER infers gender, age, race/ethnicity, or face/identity.
  - Emits `"unknown"` whenever confidence falls below the calibrated threshold.
  - No pretrained weights are loaded in this module (AGENTS.md §3b.1).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.r1_model import causal_frame_diff
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

# Strict privacy allowlist & denylist verified by unit tests.
PRIVACY_BANNED_TERMS: tuple[str, ...] = (
    "man", "woman", "male", "female", "boy", "girl", "gentleman", "lady",
    "old", "young", "elderly", "teen", "child", "kid", "senior", "middle-aged",
    "asian", "black", "white", "hispanic", "latino", "caucasian", "african", "indian",
)

# Multi-label carry / held-item attributes with real MEVA ground truth (4 binary attributes).
R3_CARRY_ATTRS: tuple[str, ...] = (
    "carrying_or_holding_object",
    "holding_phone",
    "interacting_with_vehicle",
    "with_bicycle",
)

R3_CARRY_CLIP_PROMPTS: dict[str, tuple[str, str]] = {
    "carrying_or_holding_object": (
        "A surveillance crop of a person carrying a bag, backpack, box, or handheld object",
        "A surveillance crop of a person walking empty-handed without carrying any object",
    ),
    "holding_phone": (
        "A surveillance crop of a person holding, texting on, or talking on a cell phone",
        "A surveillance crop of a person not using or holding a phone",
    ),
    "interacting_with_vehicle": (
        "A surveillance crop of a person right next to a car or opening a vehicle door",
        "A surveillance crop of a person indoors or away from any vehicle",
    ),
    "with_bicycle": (
        "A surveillance crop of a person riding or pushing a bicycle",
        "A surveillance crop of a person walking on foot without a bicycle",
    ),
}

# Clothing-only palette & garment vocabulary (strictly non-demographic, for live track description).
CLOTHING_COLORS: tuple[str, ...] = ("dark", "light", "red", "blue", "green", "brown_tan")
CLOTHING_GARMENTS: tuple[str, ...] = ("jacket_or_coat", "shirt_or_top", "hoodie_or_sweater")


def meva_label_to_r3_carry_vector(label: str) -> np.ndarray:
    """Map a MEVA person action label to its 4-dim binary multi-label carry/item ground truth."""
    v = np.zeros((len(R3_CARRY_ATTRS),), dtype=np.float32)
    if label in (
        "person_carries_heavy_object",
        "person_picks_up_object",
        "person_puts_down_object",
        "person_transfers_object",
        "person_reads_document",
        "person_interacts_with_laptop",
        "person_purchases",
    ):
        v[0] = 1.0
    if label in ("person_talks_on_phone", "person_texts_on_phone"):
        v[1] = 1.0
    if label in (
        "person_enters_vehicle",
        "person_exits_vehicle",
        "person_opens_vehicle_door",
        "person_closes_vehicle_door",
        "person_loads_vehicle",
        "person_unloads_vehicle",
        "person_opens_trunk",
        "person_closes_trunk",
    ):
        v[2] = 1.0
    if label == "person_rides_bicycle":
        v[3] = 1.0
    return v


@dataclass(frozen=True)
class R3CarryConfig:
    num_attrs: int = len(R3_CARRY_ATTRS)
    clip_dim: int = 1024
    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.3
    use_temporal: bool = True
    use_clip_diff: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class R3CarryAttributeHead(nn.Module):
    """Strictly causal multi-label carry/held-item attribute head on frozen person-crop CLIP sequences."""

    def __init__(self, cfg: R3CarryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        in_dim = cfg.clip_dim * (2 if (cfg.use_temporal and cfg.use_clip_diff) else 1)
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(in_dim, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        if cfg.use_temporal:
            self.blocks = nn.ModuleList(
                CausalEncoderBlock(dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                for _ in range(cfg.num_layers)
            )
        else:
            self.static_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.out_norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.num_attrs)

    def forward_sequence(self, clip_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return strictly causal per-step binary logits `[B, T, num_attrs]`."""
        x = torch.cat([clip_seq, causal_frame_diff(clip_seq)], dim=-1) if (self.cfg.use_temporal and self.cfg.use_clip_diff) else clip_seq
        h = self.in_proj(self.in_norm(x))
        if self.cfg.use_temporal:
            for blk in self.blocks:
                h = blk(h, is_causal=True)
        else:
            t_len = h.shape[1]
            denom = torch.arange(1, t_len + 1, device=h.device, dtype=h.dtype).view(1, t_len, 1)
            h = self.static_mlp(torch.cumsum(h, dim=1) / denom)
        h = self.out_norm(h)
        return {"logits": self.head(h), "hidden": h}

    def forward(self, clip_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        seq = self.forward_sequence(clip_seq)
        return {"logits": seq["logits"][:, -1], "seq_logits": seq["logits"], "hidden": seq["hidden"][:, -1]}


def extract_upper_clothing_color_from_crop(crop_rgb_u8: np.ndarray, min_confidence: float = 0.45) -> tuple[str, float]:
    """Strictly clothing-only, causal per-crop torso color classifier from RGB pixels (zero demographics).

    Samples the central torso patch (`y in [22%, 52%]`, `x in [28%, 72%]`) to avoid background and head,
    classifies into `{dark, light, red, blue, green, brown_tan}`, or returns `("unknown", conf)` if ambiguous.
    """
    if crop_rgb_u8.ndim != 3 or crop_rgb_u8.shape[0] < 12 or crop_rgb_u8.shape[1] < 12:
        return "unknown", 0.0
    h, w, _ = crop_rgb_u8.shape
    patch = crop_rgb_u8[int(0.22 * h):max(int(0.52 * h), int(0.22 * h) + 1),
                        int(0.28 * w):max(int(0.72 * w), int(0.28 * w) + 1)]
    rgb = patch.reshape(-1, 3).astype(np.float32) / 255.0
    cmax = rgb.max(axis=1)
    cmin = rgb.min(axis=1)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-4, delta / np.maximum(cmax, 1e-4), 0.0)
    val = cmax

    # Compute hue in degrees [0, 360)
    hue = np.zeros_like(cmax)
    nz = delta > 1e-4
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    hue[rm] = (60.0 * ((g[rm] - b[rm]) / delta[rm])) % 360.0
    hue[gm] = 60.0 * ((b[gm] - r[gm]) / delta[gm] + 2.0)
    hue[bm] = 60.0 * ((r[bm] - g[bm]) / delta[bm] + 4.0)

    achrom = sat < 0.22
    votes = {
        "dark": float((achrom & (val < 0.42)).mean()),
        "light": float((achrom & (val >= 0.65)).mean()),
        "red": float(((~achrom) & ((hue < 20.0) | (hue >= 335.0)) & (val >= 0.20)).mean()),
        "brown_tan": float(((~achrom) & (hue >= 20.0) & (hue < 55.0) & (val >= 0.18)).mean()),
        "green": float(((~achrom) & (hue >= 75.0) & (hue < 165.0) & (val >= 0.18)).mean()),
        "blue": float(((~achrom) & (hue >= 180.0) & (hue < 265.0) & (val >= 0.18)).mean()),
    }
    best_color, best_frac = max(votes.items(), key=lambda kv: kv[1])
    if best_frac < min_confidence:
        return "unknown", round(best_frac, 4)
    return best_color, round(best_frac, 4)


def format_privacy_safe_clothing_phrase(color: str, carry_items: list[str] | None = None) -> str:
    """Format a strictly clothing+carry anonymous person description (zero gender/age/race)."""
    parts: list[str] = []
    if color in CLOTHING_COLORS:
        color_txt = "brown/tan" if color == "brown_tan" else color
        parts.append(f"in {color_txt} top")
    if carry_items:
        safe_items = [it for it in carry_items if it in ("carrying an object", "holding a phone", "with a bicycle")]
        if safe_items:
            parts.append(", ".join(safe_items))
    phrase = "person " + " ".join(parts) if parts else "person"
    low_words = set(phrase.lower().replace("/", " ").replace(",", " ").split())
    forbidden = low_words & set(PRIVACY_BANNED_TERMS)
    if forbidden:
        raise ValueError(f"Privacy violation in clothing phrase: {sorted(forbidden)}")
    return phrase


def average_precision_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact area under precision-recall curve (Average Precision) for binary ground truth."""
    y = (y_true > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores)
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1)
    return round(float((prec * y_ord).sum() / n_pos), 4)


def auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC for binary ground truth."""
    y = (y_true > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(ranks[y == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def best_f1_threshold_oof(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Select probability threshold maximizing binary F1 strictly on internal OOF."""
    y = (y_true > 0.5).astype(np.int64)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 41):
        pred = (scores >= t).astype(np.int64)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 3), round(best_f1, 4)


def f1_at_threshold(y_true: np.ndarray, scores: np.ndarray, thresh: float) -> float:
    y = (y_true > 0.5).astype(np.int64)
    pred = (scores >= thresh).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    denom = 2 * tp + fp + fn
    return round((2.0 * tp / denom) if denom > 0 else 0.0, 4)
