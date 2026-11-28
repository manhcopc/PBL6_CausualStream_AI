"""Renewed Online Live Video Captioning architecture grounded in arXiv:2406.14206v2."""

import math
from collections import Counter, defaultdict

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .config import LVCConfig


def sinusoidal_encoding(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute sinusoidal positional/temporal embeddings for positions of shape (*,)."""
    half = dim // 2
    freq = torch.exp(
        torch.arange(half, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half))
    )
    phase = positions.float().unsqueeze(-1) * freq
    emb = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def interval_iou(a: torch.Tensor, b: torch.Tensor, generalized: bool = False) -> torch.Tensor:
    """Compute 1D temporal IoU or GIoU between intervals a (..., 2) and b (..., 2) in float32."""
    a = a.float()
    b = b.float()
    left = torch.maximum(a[..., 0], b[..., 0])
    right = torch.minimum(a[..., 1], b[..., 1])
    inter = (right - left).clamp_min(0.0)
    len_a = (a[..., 1] - a[..., 0]).clamp_min(1e-6)
    len_b = (b[..., 1] - b[..., 0]).clamp_min(1e-6)
    union = (len_a + len_b - inter).clamp_min(1e-6)
    iou = inter / union
    if generalized:
        cover_left = torch.minimum(a[..., 0], b[..., 0])
        cover_right = torch.maximum(a[..., 1], b[..., 1])
        cover = (cover_right - cover_left).clamp_min(1e-6)
        iou = iou - (cover - union) / cover
    return iou


def interval_giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return interval_iou(a, b, generalized=True)


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal loss from Lin et al., computed in float32 for AMP stability."""
    logits = logits.float()
    targets = targets.float()
    probs = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - p_t).clamp_min(0.0) ** gamma) * ce
    return loss


def weighted_cluster(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    capacity: int,
    iterations: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable weighted token clustering (float32 distances for AMP safety)."""
    n_tok = tokens.shape[0]
    if n_tok <= capacity:
        return tokens, weights
    idx = torch.linspace(0, n_tok - 1, capacity, device=tokens.device).long()
    centers = tokens[idx]
    for _ in range(iterations):
        assign = torch.cdist(tokens.detach().float(), centers.detach().float()).argmin(dim=1)
        mass = weights.new_zeros(capacity).index_add(0, assign, weights)
        sums = tokens.new_zeros(capacity, tokens.shape[-1]).index_add(
            0, assign, tokens * weights.unsqueeze(-1).to(tokens.dtype)
        )
        occupied = mass > 0
        centers = torch.where(
            occupied.unsqueeze(-1),
            sums / mass.clamp_min(1e-6).unsqueeze(-1).to(tokens.dtype),
            centers,
        )
    return centers, mass.clamp_min(1e-6)


class CausalTSMConv2d(nn.Module):
    """Strictly causal Temporal Shift Module wrapping Conv2d (shifts past t-1 -> t only)."""

    def __init__(self, conv: nn.Conv2d, fold_div: int = 4):
        super().__init__()
        self.conv = conv
        self.fold_div = fold_div
        self.num_frames = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bt, c, h, w = x.shape
        t = self.num_frames
        if t > 1 and bt % t == 0 and c >= self.fold_div:
            b = bt // t
            fold = max(1, c // self.fold_div)
            xt = x.view(b, t, c, h, w)
            shifted_past = torch.zeros_like(xt[:, :, :fold])
            shifted_past[:, 1:] = xt[:, :-1, :fold]
            x = torch.cat([shifted_past, xt[:, :, fold:]], dim=2).reshape(bt, c, h, w)
        return self.conv(x)


def inject_causal_tsm(backbone: nn.Module, fold_div: int = 4) -> nn.Module:
    """Wrap conv1 inside each ResNet BasicBlock with CausalTSMConv2d (0 extra params, 0 BN)."""
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(backbone, layer_name, None)
        if stage is None:
            continue
        for block in stage:
            if hasattr(block, "conv1") and isinstance(block.conv1, nn.Conv2d):
                block.conv1 = CausalTSMConv2d(block.conv1, fold_div=fold_div)
    return backbone


def set_tsm_num_frames(backbone: nn.Module, num_frames: int) -> None:
    for mod in backbone.modules():
        if isinstance(mod, CausalTSMConv2d):
            mod.num_frames = num_frames


def compute_causal_motion_roi(
    frames: torch.Tensor, map_size: int = 14, grid_size: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly-causal Motion-ROI sampling grids (B*T, G, G, 2) and energy (B, T, G*G, 1).

    For each frame t >= 1, motion energy depends ONLY on |frames[:, t] - frames[:, t-1]|
    (never future frames), focusing a zoomed grid on moving actors in wide CCTV scenes.
    """
    b, t, _, _, _ = frames.shape
    device = frames.device
    raw_diff = torch.zeros(
        (b, t, frames.shape[3], frames.shape[4]), device=device, dtype=torch.float32
    )
    if t > 1:
        raw_diff[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=2)

    mot_map = F.adaptive_avg_pool2d(raw_diff.reshape(b * t, 1, raw_diff.shape[2], raw_diff.shape[3]), (map_size, map_size))
    mot_cell = F.adaptive_avg_pool2d(mot_map, (grid_size, grid_size)).view(b, t, grid_size * grid_size, 1)

    mot_flat = mot_map.view(b, t, map_size * map_size)
    max_e = mot_flat.amax(dim=-1)  # (B, T)
    mean_e = mot_flat.mean(dim=-1)
    # Soft motion activity gate: 0 on static/t=0 frames -> keep full view; -> 1 on moving regions
    conf = torch.sigmoid(18.0 * (max_e - mean_e - 0.025))
    conf[:, 0] = 0.0

    probs = torch.softmax(10.0 * (mot_flat - mean_e.unsqueeze(-1)), dim=-1)
    coords = torch.linspace(-1.0, 1.0, map_size, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx_f = gx.reshape(1, 1, -1)
    gy_f = gy.reshape(1, 1, -1)

    cx = (probs * gx_f).sum(dim=-1) * conf
    cy = (probs * gy_f).sum(dim=-1) * conf
    std_x = ((probs * (gx_f - cx.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
    std_y = ((probs * (gy_f - cy.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
    half_x = (1.65 * std_x).clamp(0.45, 0.92) * conf + (1.0 - conf) * 1.0
    half_y = (1.65 * std_y).clamp(0.45, 0.92) * conf + (1.0 - conf) * 1.0

    # Clamp centers so zoomed box stays inside [-1, 1]
    cx = torch.minimum(torch.maximum(cx, -1.0 + half_x), 1.0 - half_x)
    cy = torch.minimum(torch.maximum(cy, -1.0 + half_y), 1.0 - half_y)

    lin = torch.linspace(-1.0, 1.0, grid_size, device=device, dtype=torch.float32)
    rx = cx.view(b * t, 1, 1) + half_x.view(b * t, 1, 1) * lin.view(1, 1, grid_size)
    ry = cy.view(b * t, 1, 1) + half_y.view(b * t, 1, 1) * lin.view(1, grid_size, 1)
    grid_x = rx.expand(b * t, grid_size, grid_size)
    grid_y = ry.expand(b * t, grid_size, grid_size)
    sampling_grid = torch.stack([grid_x, grid_y], dim=-1)  # (B*T, G, G, 2)
    return sampling_grid, mot_cell


class FrameDiffStem(nn.Module):
    """Causal temporal frame-difference motion branch producing GxG spatial tokens."""

    def __init__(self, dim: int, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size
        self.net = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, 128),
            nn.GELU(),
            nn.Conv2d(128, dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 3, H, W) in [-1, 1]
        b, t, c, h, w = frames.shape
        diff = torch.zeros_like(frames)
        if t > 1:
            diff[:, 1:] = frames[:, 1:] - frames[:, :-1]
        motion_in = torch.cat([diff, diff.abs()], dim=2).reshape(b * t, 2 * c, h, w)
        feat = self.net(motion_in)
        pooled = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        return pooled.flatten(2).transpose(1, 2).reshape(b, t, self.grid_size * self.grid_size, -1)


class MotionVisualEncoder(nn.Module):
    """4x4 Causal TSM + Dual RGB/Motion-ROI Zoom + Causal FrameDiff encoder."""

    def __init__(self, dim: int, backbone_mode: str = "scratch", grid_size: int = 4):
        super().__init__()
        if backbone_mode != "scratch":
            raise ValueError(f"Unsupported backbone_mode: {backbone_mode}")
        self.backbone_mode = backbone_mode
        self.grid_size = grid_size
        n_tokens = grid_size * grid_size
        if backbone_mode == "scratch":
            self.rgb_backbone = resnet18(
                weights=None, norm_layer=lambda ch: nn.GroupNorm(32, ch)
            )
            inject_causal_tsm(self.rgb_backbone, fold_div=4)
        else:
            raise ValueError("Pretrained backbones are disabled in Zero-Pretrain handoff package.")
        self.rgb_backbone.fc = nn.Identity()

        self.register_buffer(
            "im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

        self.rgb_proj = nn.Conv2d(512, dim, kernel_size=1)
        self.roi_proj = nn.Conv2d(256, dim, kernel_size=1)
        self.motion_stem = FrameDiffStem(dim, grid_size=grid_size)
        self.fusion_gate = nn.Linear(dim * 3, dim)
        self.fusion_res = nn.Linear(dim * 3, dim)
        self.fusion_norm = nn.LayerNorm(dim)
        self.roi_attn = nn.Linear(dim, 1)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, n_tokens, dim) * 0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone_mode == "pretrained":
            # Freeze BatchNorm2d running stats to prevent cross-frame/batch leakage.
            for mod in self.rgb_backbone.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self

    def _forward_rgb_maps(
        self, x: torch.Tensor, num_frames: int, roi_grid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backbone_mode == "pretrained":
            x01 = (x + 1.0) * 0.5
            x = (x01 - self.im_mean.to(x.dtype)) / self.im_std.to(x.dtype)
        set_tsm_num_frames(self.rgb_backbone, num_frames)
        m = self.rgb_backbone
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        x = m.layer2(x)
        feat_l3 = m.layer3(x)  # (B*T, 256, 14, 14)
        feat_l4 = m.layer4(feat_l3)  # (B*T, 512, 7, 7)

        rgb_global = F.adaptive_avg_pool2d(self.rgb_proj(feat_l4), (self.grid_size, self.grid_size))
        roi_feat = F.grid_sample(
            feat_l3.float(),
            roi_grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).to(feat_l3.dtype)
        roi_proj = self.roi_proj(roi_feat)
        return rgb_global, roi_proj

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        n_tok = self.grid_size * self.grid_size
        roi_grid, mot_cell = compute_causal_motion_roi(
            frames, map_size=14, grid_size=self.grid_size
        )
        rgb_map, roi_map = self._forward_rgb_maps(
            frames.reshape(b * t, c, h, w), num_frames=t, roi_grid=roi_grid
        )
        rgb_tokens = rgb_map.flatten(2).transpose(1, 2).reshape(b, t, n_tok, -1)
        roi_tokens = roi_map.flatten(2).transpose(1, 2).reshape(b, t, n_tok, -1)
        motion_tokens = self.motion_stem(frames)

        cat = torch.cat([rgb_tokens, roi_tokens, motion_tokens], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(cat))
        fused = gate * (0.65 * rgb_tokens + 0.35 * roi_tokens) + (1.0 - gate) * motion_tokens + self.fusion_res(cat)
        fused = self.fusion_norm(fused + self.spatial_pos)

        # Causal Motion-ROI saliency pooling over the 4x4 grid
        roi_logits = self.roi_attn(fused) + 1.5 * mot_cell.to(fused.dtype)
        roi_w = torch.softmax(roi_logits, dim=2)
        return {
            "spatial_tokens": fused,
            "frame_features": (fused * roi_w).sum(dim=2),
            "rgb_pooled": (rgb_tokens * roi_w).sum(dim=2),
            "motion_pooled": (motion_tokens * roi_w).sum(dim=2),
        }


class MultiScaleTemporalPyramid(nn.Module):
    """Causal strided Conv1d pyramid generating L temporal scales (Section 3.2 of paper)."""

    def __init__(self, dim: int, levels: int = 3):
        super().__init__()
        self.levels = levels
        self.input_norm = nn.LayerNorm(dim)
        self.convs = nn.ModuleList(
            nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=0, bias=False)
            for _ in range(levels - 1)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(levels - 1))
        self.scale_embed = nn.Parameter(torch.randn(levels, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, T, D)
        b, t, d = x.shape
        pos = torch.linspace(0.0, 1.0, t, device=x.device)
        cur = self.input_norm(x) + sinusoidal_encoding(pos, d).unsqueeze(0).to(x.dtype)
        levels = [cur + self.scale_embed[0].view(1, 1, d)]
        for lvl, (conv, norm) in enumerate(zip(self.convs, self.norms), start=1):
            l_in = cur.shape[1]
            target_len = max(1, (l_in + 1) // 2)
            needed = 2 * (target_len - 1) + 3
            left_pad = max(0, needed - l_in)
            padded = F.pad(cur.transpose(1, 2), (left_pad, 0))
            out = F.gelu(norm(conv(padded).transpose(1, 2)))
            p_l = torch.linspace(0.0, 1.0, out.shape[1], device=x.device)
            cur = out + sinusoidal_encoding(p_l, d).unsqueeze(0).to(x.dtype)
            levels.append(cur + self.scale_embed[lvl].view(1, 1, d))
        return levels


class OnlineTokenMemory(nn.Module):
    """Batched weighted token clustering compressing spatial-temporal + sliding memory."""

    def __init__(self, capacity: int = 32, iterations: int = 2):
        super().__init__()
        self.capacity = capacity
        self.iterations = iterations

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, s, d = spatial_tokens.shape
        flat = spatial_tokens.reshape(b, t * s, d)
        weights = torch.ones((b, t * s), device=flat.device, dtype=torch.float32)
        if prev_memory is not None and prev_weights is not None:
            flat = torch.cat([prev_memory.to(flat.dtype), flat], dim=1)
            weights = torch.cat([prev_weights.float(), weights], dim=1)

        n_tok = flat.shape[1]
        if n_tok <= self.capacity:
            return flat, weights

        idx = torch.linspace(0, n_tok - 1, self.capacity, device=flat.device).long()
        centers = flat[:, idx, :]
        flat_det = flat.detach().float()
        w_exp = weights.unsqueeze(-1).to(flat.dtype)
        weighted_flat = flat * w_exp
        for _ in range(self.iterations):
            assign = torch.cdist(flat_det, centers.detach().float()).argmin(dim=-1)  # (B, N)
            mass = flat.new_zeros((b, self.capacity), dtype=torch.float32)
            mass.scatter_add_(1, assign, weights)
            sums = flat.new_zeros((b, self.capacity, d))
            sums.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, d), weighted_flat)
            occupied = (mass > 0).unsqueeze(-1)
            centers = torch.where(
                occupied,
                sums / mass.clamp_min(1e-6).unsqueeze(-1).to(flat.dtype),
                centers,
            )
        return centers, mass.clamp_min(1e-6)


class MSDeformAttn1D(nn.Module):
    """Multi-scale 1D deformable attention matching Eq. in Section 3.2 of arXiv:2406.14206v2."""

    def __init__(self, dim: int, heads: int, levels: int, points: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.levels = levels
        self.points = points
        size = heads * levels * points
        self.offsets = nn.Linear(dim, size)
        self.weights = nn.Linear(dim, size)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        nn.init.zeros_(self.offsets.weight)
        nn.init.uniform_(self.offsets.bias, -2.0, 2.0)

    def forward(
        self,
        query: torch.Tensor,
        levels: list[torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        b, q, d = query.shape
        h, lvl_n, p = self.heads, self.levels, self.points
        offsets = self.offsets(query).view(b, q, h, lvl_n, p)
        attn = self.weights(query).view(b, q, h, lvl_n * p).softmax(dim=-1).view(b, q, h, lvl_n, p)
        result = query.new_zeros(b, q, h, d // h)
        for level_idx, values in enumerate(levels):
            length = values.shape[1]
            v = self.value(values).view(b, length, h, d // h).permute(0, 2, 3, 1)
            v = v.reshape(b * h, d // h, 1, length)
            locs = reference[:, :, None, None] + offsets[:, :, :, level_idx] / max(1, length)
            locs = locs.clamp(0.0, 1.0).permute(0, 2, 1, 3).reshape(b * h, q, p)
            grid = torch.stack((locs * 2.0 - 1.0, torch.zeros_like(locs)), dim=-1)
            sampled = F.grid_sample(
                v.float(), grid.float(), align_corners=False, padding_mode="border"
            ).to(query.dtype)
            sampled = sampled.view(b, h, d // h, q, p).permute(0, 3, 1, 4, 2)
            result = result + (sampled * attn[:, :, :, level_idx, :, None]).sum(dim=-2)
        return self.output(result.flatten(-2))


class DeformableTransformerLayer(nn.Module):
    """Encoder or Decoder layer using MSDeformAttn1D."""

    def __init__(self, cfg: LVCConfig, decoder: bool = False):
        super().__init__()
        self.self_attn = (
            nn.MultiheadAttention(cfg.dim, cfg.heads, dropout=cfg.dropout, batch_first=True)
            if decoder
            else None
        )
        self.deform_attn = MSDeformAttn1D(cfg.dim, cfg.heads, cfg.levels, cfg.points)
        self.norm0 = nn.LayerNorm(cfg.dim) if decoder else None
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        levels: list[torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if self.self_attn is not None:
            attn_out, _ = self.self_attn(query, query, query, need_weights=False)
            query = self.norm0(query + self.dropout(attn_out))
        query = self.norm1(query + self.dropout(self.deform_attn(query, levels, reference)))
        return self.norm2(query + self.ffn(query))


def consolidate_queries(
    predictions: list[dict],
    predicted_count: int,
    fg_threshold: float = 0.45,
    iou_threshold: float = 0.3,
) -> list[dict]:
    """Temporal filtering & caption consolidation (Fig. 3, Section 3.2 of arXiv:2406.14206v2).

    Groups temporally overlapping query predictions (tIoU >= iou_threshold) and selects
    the caption c* with maximum voting frequency f(c), breaking ties by max confidence w(c).
    Returns [] (SILENCE) when predicted_count == 0 or no query passes fg_threshold.
    """
    if predicted_count <= 0:
        return []
    candidates = [
        p for p in predictions
        if p.get("fg_prob", 0.0) >= fg_threshold and p.get("caption", "").strip()
    ]
    if not candidates:
        return []

    candidates = sorted(candidates, key=lambda p: -p["confidence"])
    used = [False] * len(candidates)
    consolidated = []
    for i, seed in enumerate(candidates):
        if used[i]:
            continue
        group = [seed]
        used[i] = True
        seed_box = torch.tensor([[seed["start"], seed["end"]]], dtype=torch.float32)
        for j in range(i + 1, len(candidates)):
            if used[j]:
                continue
            cand_box = torch.tensor([[candidates[j]["start"], candidates[j]["end"]]], dtype=torch.float32)
            if float(interval_iou(seed_box, cand_box)) >= iou_threshold:
                group.append(candidates[j])
                used[j] = True

        freq: Counter[str] = Counter()
        max_score: defaultdict[str, float] = defaultdict(float)
        best_item_for_cap: dict[str, dict] = {}
        for item in group:
            cap = item["caption"].strip()
            freq[cap] += 1
            if item["confidence"] >= max_score[cap]:
                max_score[cap] = float(item["confidence"])
                best_item_for_cap[cap] = item
        best_cap = max(freq.keys(), key=lambda c: (freq[c], max_score[c]))
        chosen = best_item_for_cap[best_cap]
        consolidated.append(
            {
                "start": float(chosen["start"]),
                "end": float(chosen["end"]),
                "caption": best_cap,
                "confidence": float(max_score[best_cap]),
                "vote_count": int(freq[best_cap]),
                "group_size": len(group),
            }
        )
    consolidated.sort(key=lambda item: (-item["vote_count"], -item["confidence"]))
    return consolidated[: max(1, predicted_count)]


class OnlineLVCModel(nn.Module):
    """Online Live Video Captioning model combining:
    - GroupNorm ResNet-18 + causal FrameDiff motion encoder
    - Multi-scale causal Conv1d temporal pyramid (L=3)
    - Online Token Clustering Memory
    - Multi-Scale Deformable Transformer Encoder-Decoder (N=10 queries)
    - Parallel Localization, Event Counter (Emit/Silence Gate), and Cross-Attentive Caption Decoder
    """

    def __init__(self, vocab_size: int, cfg: LVCConfig, backbone_mode: str = "scratch"):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.backbone_mode = backbone_mode
        self._initialization = (
            "random" if backbone_mode == "scratch" else "pretrained_rgb_backbone"
        )

        self.encoder = MotionVisualEncoder(cfg.dim, backbone_mode=backbone_mode)
        self.pyramid = MultiScaleTemporalPyramid(cfg.dim, levels=cfg.levels)
        self.token_memory = OnlineTokenMemory(
            capacity=cfg.memory_tokens, iterations=cfg.cluster_iterations
        )

        self.enc_layers = nn.ModuleList(
            DeformableTransformerLayer(cfg, decoder=False) for _ in range(cfg.enc_layers)
        )
        self.dec_layers = nn.ModuleList(
            DeformableTransformerLayer(cfg, decoder=True) for _ in range(cfg.dec_layers)
        )

        self.event_queries = nn.Parameter(torch.randn(cfg.num_queries, cfg.dim) * 0.02)
        self.init_ref = nn.Linear(cfg.dim, 1)
        self.ref_deltas = nn.ModuleList(nn.Linear(cfg.dim, 1) for _ in range(cfg.dec_layers))

        # Head 1: Localization (center_offset, raw_width) + Foreground classification
        self.loc_head = nn.Sequential(
            nn.Linear(cfg.dim, cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.dim, 2),
        )
        self.fg_head = nn.Linear(cfg.dim, 1)

        # Head 2: Event Counter / Emit-Silence Gate (0 = SILENCE, 1..N = active event count)
        self.counter_head = nn.Sequential(
            nn.Linear(cfg.dim * 2, cfg.dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim, cfg.num_queries + 1),
        )

        # Head 3: Cross-Attentive Caption Decoder over OnlineTokenMemory
        self.mem_cross_attn = nn.MultiheadAttention(
            cfg.dim, cfg.heads, dropout=cfg.dropout, batch_first=True
        )
        self.mem_norm = nn.LayerNorm(cfg.dim)
        self.word_embed = nn.Embedding(vocab_size, cfg.dim, padding_idx=0)
        self.cap_dropout = nn.Dropout(cfg.dropout)
        self.init_h = nn.Linear(cfg.dim, cfg.dim)
        self.init_c = nn.Linear(cfg.dim, cfg.dim)
        self.caption_lstm = nn.LSTM(cfg.dim * 2, cfg.dim, batch_first=True)
        self.caption_out = nn.Linear(cfg.dim, vocab_size)

    def encode_stream(
        self,
        frames: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        vis = self.encoder(frames)
        levels = self.pyramid(vis["frame_features"])
        mem_tokens, mem_weights = self.token_memory(
            vis["spatial_tokens"], prev_memory=prev_memory, prev_weights=prev_weights
        )
        b = frames.shape[0]
        for layer in self.enc_layers:
            updated = []
            for values in levels:
                length = values.shape[1]
                ref = ((torch.arange(length, device=values.device).float() + 0.5) / length)
                ref = ref.unsqueeze(0).expand(b, -1)
                updated.append(layer(values, levels, ref))
            levels = updated

        query = (
            self.event_queries.unsqueeze(0).expand(b, -1, -1)
            + 0.25 * vis["frame_features"].mean(dim=1, keepdim=True)
        )
        ref_pts = self.init_ref(query).sigmoid().squeeze(-1)
        for layer, delta_head in zip(self.dec_layers, self.ref_deltas):
            query = layer(query, levels, ref_pts)
            ref_pts = (inverse_sigmoid(ref_pts) + delta_head(query).squeeze(-1)).sigmoid()

        loc_out = self.loc_head(query)
        centers = (inverse_sigmoid(ref_pts) + loc_out[..., 0]).sigmoid()
        widths = loc_out[..., 1].sigmoid().clamp_min(1e-3)
        spans = torch.stack(
            [(centers - 0.5 * widths).clamp(0.0, 1.0), (centers + 0.5 * widths).clamp(0.0, 1.0)],
            dim=-1,
        )
        spans = spans.sort(dim=-1).values
        fg_logits = self.fg_head(query).squeeze(-1)

        count_in = torch.cat(
            [vis["frame_features"].mean(dim=1), vis["motion_pooled"].mean(dim=1)], dim=-1
        )
        count_logits = self.counter_head(count_in)

        t_len = vis["frame_features"].shape[1]
        t_grid = torch.linspace(0.0, 1.0, t_len, device=frames.device).view(1, 1, t_len)
        dist_out = F.relu(spans[..., 0:1] - t_grid) + F.relu(t_grid - spans[..., 1:2])
        span_w = torch.softmax(-6.0 * dist_out, dim=-1)
        temporal_seq = vis["frame_features"] + 0.5 * levels[0]
        span_feat = torch.einsum("bqt,btd->bqd", span_w, temporal_seq)
        attn_mem, _ = self.mem_cross_attn(
            span_feat + query, mem_tokens, mem_tokens, need_weights=False
        )
        cap_context = self.mem_norm(span_feat + self.cap_dropout(attn_mem) + 0.2 * query)

        return {
            "queries": query,
            "cap_context": cap_context,
            "spans": spans,
            "fg_logits": fg_logits,
            "count_logits": count_logits,
            "mem_tokens": mem_tokens,
            "mem_weights": mem_weights,
        }

    def caption_logits(self, cap_context: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute vocabulary logits for cap_context (M, D) and token_ids (M, L)."""
        emb = self.cap_dropout(self.word_embed(token_ids))
        ctx_exp = cap_context.unsqueeze(1).expand(-1, token_ids.shape[1], -1)
        h0 = torch.tanh(self.init_h(cap_context)).unsqueeze(0).contiguous()
        c0 = torch.tanh(self.init_c(cap_context)).unsqueeze(0).contiguous()
        hidden, _ = self.caption_lstm(torch.cat([emb, ctx_exp], dim=-1), (h0, c0))
        bos_mask = token_ids.eq(1).unsqueeze(-1).to(hidden.dtype)
        fused = hidden + bos_mask * ctx_exp
        return self.caption_out(self.cap_dropout(fused))

    def match_single(
        self,
        spans: torch.Tensor,
        fg_logits: torch.Tensor,
        cap_context: torch.Tensor,
        gt_spans: torch.Tensor,
        gt_tokens: list[torch.Tensor],
    ) -> tuple[list[int], list[int]]:
        del cap_context, gt_tokens
        if len(gt_spans) == 0:
            return [], []
        with torch.no_grad():
            cost_l1 = torch.cdist(spans.float(), gt_spans.float(), p=1)
            cost_giou = 1.0 - interval_giou(spans.unsqueeze(1), gt_spans.unsqueeze(0))
            fg_p = fg_logits.float().sigmoid()
            cost_cls = (
                -self.cfg.focal_alpha * ((1.0 - fg_p) ** self.cfg.focal_gamma) * torch.log(fg_p.clamp_min(1e-6))
                + (1.0 - self.cfg.focal_alpha) * (fg_p ** self.cfg.focal_gamma) * torch.log((1.0 - fg_p).clamp_min(1e-6))
            ).unsqueeze(1)
            total_cost = (
                self.cfg.lambda_l1 * cost_l1
                + self.cfg.lambda_giou * cost_giou
                + self.cfg.lambda_cls * cost_cls
            )
            pi, ti = linear_sum_assignment(total_cost.cpu().numpy())
        return pi.tolist(), ti.tolist()

    def compute_loss(
        self,
        frames: torch.Tensor,
        targets: list[list[dict]],
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.encode_stream(frames)
        b = frames.shape[0]
        device = frames.device

        fg_targets = torch.zeros_like(out["fg_logits"])
        count_targets = torch.tensor([len(ev) for ev in targets], device=device, dtype=torch.long)

        active_indices = [i for i, ev in enumerate(targets) if len(ev) > 0]
        all_single = all(len(targets[i]) == 1 for i in active_indices)
        tok_lengths = {targets[i][0]["tokens"].shape[0] for i in active_indices} if all_single else set()

        if all_single and len(tok_lengths) <= 1:
            b_act = len(active_indices)
            if b_act > 0:
                active_t = torch.tensor(active_indices, device=device, dtype=torch.long)
                spans_act = out["spans"][active_t]
                fg_act = out["fg_logits"][active_t]
                ctx_act = out["cap_context"][active_t]

                gt_spans = frames.new_tensor(
                    [[float(targets[i][0]["start"]), float(targets[i][0]["end"])] for i in active_indices],
                    dtype=torch.float32,
                )
                gt_tok = torch.stack([targets[i][0]["tokens"] for i in active_indices], dim=0).to(device)

                with torch.no_grad():
                    cost_l1 = (spans_act.float() - gt_spans.unsqueeze(1)).abs().sum(dim=-1)
                    cost_giou = 1.0 - interval_giou(spans_act, gt_spans.unsqueeze(1))
                    fg_p = fg_act.float().sigmoid()
                    cost_cls = (
                        -self.cfg.focal_alpha
                        * ((1.0 - fg_p) ** self.cfg.focal_gamma)
                        * torch.log(fg_p.clamp_min(1e-6))
                        + (1.0 - self.cfg.focal_alpha)
                        * (fg_p ** self.cfg.focal_gamma)
                        * torch.log((1.0 - fg_p).clamp_min(1e-6))
                    )
                    total_cost = (
                        self.cfg.lambda_l1 * cost_l1
                        + self.cfg.lambda_giou * cost_giou
                        + self.cfg.lambda_cls * cost_cls
                    )
                    best_q = total_cost.argmin(dim=1)

                row_idx = torch.arange(b_act, device=device)
                fg_targets[active_t, best_q] = 1.0
                matched_spans = spans_act[row_idx, best_q]
                loss_l1 = F.l1_loss(matched_spans.float(), gt_spans)
                loss_giou = (1.0 - interval_giou(matched_spans, gt_spans)).mean()

                matched_ctx = ctx_act[row_idx, best_q]
                cap_logits = self.caption_logits(matched_ctx, gt_tok[:, :-1])
                tgt_cap = gt_tok[:, 1:]
                ce_tok = F.cross_entropy(
                    cap_logits.transpose(1, 2).float(),
                    tgt_cap,
                    ignore_index=0,
                    reduction="none",
                    label_smoothing=label_smoothing,
                )
                non_pad = tgt_cap.ne(0)
                loss_cap = (ce_tok.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()
                preds = cap_logits.argmax(dim=-1)
                correct_cap_tokens = int((preds.eq(tgt_cap) & non_pad).sum())
                total_cap_tokens = int(non_pad.sum())
            else:
                loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
                loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
                loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
                correct_cap_tokens = 0
                total_cap_tokens = 0
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            active_samples = 0
            total_cap_tokens = 0
            correct_cap_tokens = 0

            for i in range(b):
                events = targets[i]
                if not events:
                    continue
                active_samples += 1
                gt_spans = frames.new_tensor(
                    [[float(e["start"]), float(e["end"])] for e in events], dtype=torch.float32
                )
                gt_tokens = [e["tokens"].to(device) for e in events]
                pi, ti = self.match_single(
                    out["spans"][i],
                    out["fg_logits"][i],
                    out["cap_context"][i],
                    gt_spans,
                    gt_tokens,
                )
                for q_idx, t_idx in zip(pi, ti):
                    fg_targets[i, q_idx] = 1.0
                    loss_l1 = loss_l1 + F.l1_loss(out["spans"][i, q_idx].float(), gt_spans[t_idx])
                    loss_giou = loss_giou + (
                        1.0 - interval_giou(out["spans"][i, q_idx], gt_spans[t_idx])
                    )
                    ids = gt_tokens[t_idx]
                    logits = self.caption_logits(
                        out["cap_context"][i, q_idx : q_idx + 1], ids[:-1].unsqueeze(0)
                    )[0].float()
                    ce_sum = F.cross_entropy(
                        logits,
                        ids[1:],
                        ignore_index=0,
                        reduction="sum",
                        label_smoothing=label_smoothing,
                    )
                    non_pad = ids[1:].ne(0)
                    n_tok = int(non_pad.sum())
                    loss_cap = loss_cap + ce_sum / max(1, n_tok)
                    preds = logits.argmax(dim=-1)
                    correct_cap_tokens += int((preds.eq(ids[1:]) & non_pad).sum())
                    total_cap_tokens += n_tok

            denom = max(1, active_samples)
            loss_l1 = loss_l1 / denom
            loss_giou = loss_giou / denom
            loss_cap = loss_cap / denom
        focal_all = sigmoid_focal_loss(
            out["fg_logits"], fg_targets, alpha=self.cfg.focal_alpha, gamma=self.cfg.focal_gamma
        )
        pos_mask = fg_targets > 0.5
        neg_mask = ~pos_mask
        pos_loss = focal_all[pos_mask].mean() if bool(pos_mask.any()) else focal_all.new_tensor(0.0)
        neg_loss = focal_all[neg_mask].mean() if bool(neg_mask.any()) else focal_all.new_tensor(0.0)
        loss_cls = 0.5 * (pos_loss + neg_loss)
        count_w = frames.new_ones(self.cfg.num_queries + 1, dtype=torch.float32)
        count_w[0] = 1.25
        loss_count = F.cross_entropy(out["count_logits"].float(), count_targets, weight=count_w)

        total = (
            self.cfg.lambda_l1 * loss_l1
            + self.cfg.lambda_giou * loss_giou
            + self.cfg.lambda_cls * loss_cls
            + self.cfg.lambda_count * loss_count
            + self.cfg.lambda_cap * loss_cap
        )
        metrics = {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "cls_loss": float(loss_cls.detach()),
            "giou_loss": float(loss_giou.detach()),
            "count_loss": float(loss_count.detach()),
            "token_acc": correct_cap_tokens / max(1, total_cap_tokens),
        }
        return total, metrics

    @torch.no_grad()
    def greedy_decode_queries(
        self,
        cap_context: torch.Tensor,
        vocab,
        max_words: int | None = None,
    ) -> tuple[list[str], list[float]]:
        """Free greedy generation over the entire vocabulary for (N, D) query contexts."""
        max_len = max_words or self.cfg.max_words
        n_q = cap_context.shape[0]
        device = cap_context.device
        token = torch.ones((n_q, 1), dtype=torch.long, device=device)  # BOS = 1
        hidden = (
            torch.tanh(self.init_h(cap_context)).unsqueeze(0).contiguous(),
            torch.tanh(self.init_c(cap_context)).unsqueeze(0).contiguous(),
        )
        finished = torch.zeros(n_q, dtype=torch.bool, device=device)
        seq_tokens = [[] for _ in range(n_q)]
        nll_sums = torch.zeros(n_q, dtype=torch.float32, device=device)
        nll_counts = torch.zeros(n_q, dtype=torch.float32, device=device)

        for step_idx in range(max_len):
            emb = self.word_embed(token)
            lstm_in = torch.cat([emb, cap_context.unsqueeze(1)], dim=-1)
            out_h, hidden = self.caption_lstm(lstm_in, hidden)
            fused = out_h[:, 0] + (cap_context if step_idx == 0 else 0.0)
            logits = self.caption_out(fused).float()
            logits[:, :2] = -torch.inf  # Never generate PAD (0) or BOS (1)
            if step_idx == 0:
                logits[:, 2] = -torch.inf  # Step 0 must emit an action/word token before EOS
            log_probs = F.log_softmax(logits, dim=-1)
            next_tok = logits.argmax(dim=-1)
            tok_lp = log_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1)

            active = ~finished
            nll_sums = nll_sums - tok_lp * active.float()
            nll_counts = nll_counts + active.float()
            for idx in range(n_q):
                if active[idx]:
                    t_id = int(next_tok[idx])
                    if t_id == 2:
                        finished[idx] = True
                    else:
                        seq_tokens[idx].append(t_id)
            if bool(finished.all()):
                break
            token = next_tok.unsqueeze(1)

        captions = [vocab.decode(toks) for toks in seq_tokens]
        cap_confs = torch.exp(-(nll_sums / nll_counts.clamp_min(1.0))).cpu().tolist()
        return captions, cap_confs

    @torch.no_grad()
    def predict_segments(
        self,
        frames: torch.Tensor,
        vocab,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict:
        """Predict consolidated online events (or SILENCE) for a batch of video segments."""
        self.eval()
        out = self.encode_stream(frames, prev_memory=prev_memory, prev_weights=prev_weights)
        b = frames.shape[0]
        fg_probs = out["fg_logits"].sigmoid().cpu().tolist()
        spans_all = out["spans"].cpu().tolist()
        count_probs = out["count_logits"].softmax(dim=-1).cpu().tolist()
        pred_counts = out["count_logits"].argmax(dim=-1).cpu().tolist()

        batch_results = []
        for i in range(b):
            captions, cap_confs = self.greedy_decode_queries(out["cap_context"][i], vocab)
            raw_queries = []
            for q_idx in range(self.cfg.num_queries):
                fg_p = float(fg_probs[i][q_idx])
                c_conf = float(cap_confs[q_idx])
                raw_queries.append(
                    {
                        "query_idx": q_idx,
                        "start": float(spans_all[i][q_idx][0]),
                        "end": float(spans_all[i][q_idx][1]),
                        "fg_prob": fg_p,
                        "caption_conf": c_conf,
                        "confidence": fg_p * c_conf,
                        "caption": captions[q_idx],
                    }
                )
            pred_count = int(pred_counts[i])
            consolidated = consolidate_queries(
                raw_queries,
                predicted_count=pred_count,
                fg_threshold=self.cfg.foreground_threshold,
                iou_threshold=self.cfg.consolidation_iou,
            )
            if consolidated:
                top_caption = consolidated[0]["caption"]
                top_conf = consolidated[0]["confidence"]
            else:
                top_caption = "silence"
                top_conf = float(count_probs[i][0])
            batch_results.append(
                {
                    "predicted_count": pred_count,
                    "silence_prob": float(count_probs[i][0]),
                    "consolidated": consolidated,
                    "top_caption": top_caption,
                    "top_confidence": top_conf,
                    "raw_queries": raw_queries,
                }
            )
        return {
            "results": batch_results,
            "mem_tokens": out["mem_tokens"],
            "mem_weights": out["mem_weights"],
            "fg_logits": out["fg_logits"],
            "cap_context": out["cap_context"],
        }


def build_online_lvc(
    vocab_size: int,
    cfg: LVCConfig,
    backbone_mode: str = "scratch",
    seed: int = 17,
) -> OnlineLVCModel:
    """Build OnlineLVCModel with deterministic initialization for scratch or pretrained-backbone."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = OnlineLVCModel(vocab_size=vocab_size, cfg=cfg, backbone_mode=backbone_mode)
    model.requires_grad_(True)
    return model


def extract_motion_roi_clip(
    frames: torch.Tensor,
    noise_thresh: float = 0.06,
    min_half: float = 0.44,
    max_half: float = 0.80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segment-causal Motion-ROI zoom crop for wide-angle CCTV surveillance clips.

    Uses only inter-frame differences within the current buffered segment `[0..T-1]`
    (zero future segment lookahead), ignores black letterbox bars (`mean <= -0.92`),
    and returns:
      - `roi_frames`: (B, T, C, H, W) bilinearly zoomed onto the active motion region
      - `motion_stats`: (B, 3) normalized `[max_e, peak_gap, zoom_conf]`
      - `roi_boxes`: (B, 4) normalized `[x0, y0, x1, y1]` in `[0, 1]` for live HUD display
    """
    b, t, c, h, w = frames.shape
    device = frames.device
    if t > 1:
        diff = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=(1, 2)).unsqueeze(1)
    else:
        diff = torch.zeros((b, 1, h, w), device=device, dtype=torch.float32)

    non_black = (frames.float().mean(dim=(1, 2)) > -0.92).unsqueeze(1).float()
    diff = diff * non_black

    m14 = F.adaptive_avg_pool2d(diff, (14, 14)).view(b, 196)
    max_e = m14.amax(dim=-1)
    med_e = m14.median(dim=-1).values
    peak_gap = (max_e - med_e).clamp_min(0.0)
    zoom_conf = torch.sigmoid(18.0 * (peak_gap - noise_thresh))

    probs = torch.softmax(16.0 * (m14 - med_e.unsqueeze(-1)), dim=-1)
    coords = torch.linspace(-1.0, 1.0, 14, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx_f, gy_f = gx.reshape(1, -1), gy.reshape(1, -1)

    cx = (probs * gx_f).sum(dim=-1) * zoom_conf
    cy = (probs * gy_f).sum(dim=-1) * zoom_conf
    std_x = ((probs * (gx_f - cx.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
    std_y = ((probs * (gy_f - cy.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
    half = torch.maximum(1.9 * std_x, 1.9 * std_y).clamp(min_half, max_half) * zoom_conf + (
        1.0 - zoom_conf
    ) * 1.0

    cx = torch.minimum(torch.maximum(cx, -1.0 + half), 1.0 - half)
    cy = torch.minimum(torch.maximum(cy, -1.0 + half), 1.0 - half)

    lin_h = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    lin_w = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
    rx = cx.view(b, 1, 1) + half.view(b, 1, 1) * lin_w.view(1, 1, w)
    ry = cy.view(b, 1, 1) + half.view(b, 1, 1) * lin_h.view(1, h, 1)
    grid = torch.stack([rx.expand(b, h, w), ry.expand(b, h, w)], dim=-1)
    grid_bt = grid.unsqueeze(1).expand(b, t, h, w, 2).reshape(b * t, h, w, 2)
    warped = F.grid_sample(
        frames.reshape(b * t, c, h, w).float(),
        grid_bt,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).to(frames.dtype).view(b, t, c, h, w)

    x0 = ((cx - half) * 0.5 + 0.5).clamp(0.0, 1.0)
    y0 = ((cy - half) * 0.5 + 0.5).clamp(0.0, 1.0)
    x1 = ((cx + half) * 0.5 + 0.5).clamp(0.0, 1.0)
    y1 = ((cy + half) * 0.5 + 0.5).clamp(0.0, 1.0)
    roi_boxes = torch.stack([x0, y0, x1, y1], dim=-1)
    motion_stats = torch.stack(
        [max_e.clamp(0.0, 2.0), peak_gap.clamp(0.0, 2.0), zoom_conf], dim=-1
    ).to(frames.dtype)
    return warped, motion_stats, roi_boxes
