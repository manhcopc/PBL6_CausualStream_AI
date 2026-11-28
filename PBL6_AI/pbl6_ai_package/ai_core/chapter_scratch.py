"""Run 020 — Hierarchical OnlineLVC-Chapter-Scratch (100% From-Scratch / Zero-Pretrain).

Implements the complete 4-module Zero-Pretrain Online Live Video Captioning & Dynamic Chaptering
architecture grounded in arXiv:2406.14206v2:
  - Module 1: Zero-Pretrain Causal EMA Multi-Region Blob + Hungarian Tracker (`pbl6_ai_package` / `tracker`).
  - Module 2 (`ScratchMotionMultiROIEncoder`):
      GroupNorm ResNet-18 (`weights=None`, random init) + `CausalTSMConv2d` (past-only shift)
      + `FrameDiffStem` (signed+abs causal motion) + Segment-Causal 2D-NMS Multi-Peak Top-2 ROI
      + Dense 14x14 Motion-Weighted Spatial Attention + 2-Layer Strictly Causal Temporal Transformer
      + `OnlineTokenMemory` (differentiable weighted token clustering across streaming segments)
      + Visual Content-Word BoW Auxiliary Head (dense visual gradients from train captions only).
  - Module 3 (`CausalStreamBoundaryModule` / `LearnedEventBoundaryHead`):
      Strictly causal 2-Layer Stream Transformer over rolling segment embeddings & inter-segment
      deltas `(h_s - h_{s-1}, |h_s - h_{s-1}|, 1 - cos(h_s, h_{s-1}), motion_stats)` predicting
      calibrated causal probabilities `(p_active, p_start, p_end, p_shift)` trained on real
      multi-event timestamps `[start_sec, end_sec]`.
  - Module 4 (`HierarchicalChapterDecoder` + Visual-Text InfoNCE):
      3-Layer Causal Cross-Attention Transformer Decoder with Weight-Tied Embeddings (`lm_head.weight
      = word_embed.weight`) supporting maximal open-vocabulary (~10k-16k+ train-only words),
      dual granularity (`mode=0` micro-segment caption, `mode=1` multi-segment chapter title from
      accumulated `OnlineTokenMemory`), and symmetric clip-level & chapter-level InfoNCE alignment.

ZERO pretrained weights: no ImageNet, no Kinetics, no CLIP, no GPT-2, no COCO detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .config import LVCConfig
from .models import (
    CausalTSMConv2d,
    FrameDiffStem,
    inject_causal_tsm,
    interval_giou,
    set_tsm_num_frames,
    sigmoid_focal_loss,
    sinusoidal_encoding,
    weighted_cluster,
)

CHAPTER_SCRATCH_MODEL_NAMES = ("online_lvc_chapter_scratch",)


def _has_repeated_ngram(tokens: list[int], n: int = 3) -> bool:
    if len(tokens) < n:
        return False
    tail = tuple(tokens[-n:])
    for i in range(len(tokens) - n):
        if tuple(tokens[i : i + n]) == tail:
            return True
    return False


def extract_multipeak_motion_roi_scratch(
    frames: torch.Tensor,
    max_peaks: int = 2,
    noise_thresh: float = 0.052,
    min_half: float = 0.34,
    max_half: float = 0.68,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segment-causal 2D-NMS Multi-Peak Motion-ROI extractor (0 learned weights).

    Solves the single-ROI center-of-mass failure mode on multi-person CCTV scenes by locating up to
    `max_peaks` spatially separated foreground motion peaks on a 14x14 grid via 2D suppression and
    cropping the 2 highest-motion keyframes per peak (`4` crops total when `max_peaks == 2`).
    """
    b, t, c, h, w = frames.shape
    device = frames.device
    grid_n = 14

    per_frame_diff = torch.zeros((b, t, h, w), device=device, dtype=torch.float32)
    if t > 1:
        per_frame_diff[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=2)

    non_black = (frames.float().mean(dim=(1, 2)) > -0.92).float()
    per_frame_diff = per_frame_diff * non_black.unsqueeze(1)

    causal_m14 = F.adaptive_avg_pool2d(
        per_frame_diff.reshape(b * t, 1, h, w), (grid_n, grid_n)
    ).view(b, t, grid_n * grid_n, 1)

    if t >= 3:
        frame_energy = per_frame_diff.mean(dim=(2, 3))
        frame_energy[:, 0] = -1.0
        top2_idx = frame_energy.topk(2, dim=1).indices.sort(dim=1).values
    elif t == 2:
        top2_idx = torch.tensor([[0, 1]], device=device).expand(b, 2)
    else:
        top2_idx = torch.zeros((b, 2), dtype=torch.long, device=device)

    gather_idx = top2_idx.view(b, 2, 1, 1, 1).expand(b, 2, c, h, w)
    keyframes = torch.gather(frames, dim=1, index=gather_idx)

    seg_m14 = causal_m14[:, 1:].mean(dim=1).squeeze(-1) if t > 1 else causal_m14[:, 0].squeeze(-1)
    seg_m14_2d = seg_m14.view(b, grid_n, grid_n)
    max_e = seg_m14.amax(dim=-1)
    med_e = seg_m14.median(dim=-1).values

    coords = torch.linspace(-1.0, 1.0, grid_n, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx_flat = gx.reshape(1, -1)
    gy_flat = gy.reshape(1, -1)

    remaining = seg_m14_2d.clone()
    boxes_list: list[torch.Tensor] = []
    crops_list: list[torch.Tensor] = []
    confs_list: list[torch.Tensor] = []
    peak1_gap = torch.zeros((b,), device=device, dtype=torch.float32)

    lin_h = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    lin_w = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)

    prev_cx = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_cy = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_half = torch.full((b,), 0.55, device=device, dtype=torch.float32)

    for p_idx in range(max_peaks):
        rem_flat = remaining.view(b, -1)
        p_max, p_argmax = rem_flat.max(dim=-1)
        p_gap = (p_max - med_e).clamp_min(0.0)
        if p_idx == 0:
            peak1_gap = p_gap
        z_conf = torch.sigmoid(18.0 * (p_gap - noise_thresh))
        confs_list.append(z_conf)

        py_cell = (p_argmax // grid_n).float()
        px_cell = (p_argmax % grid_n).float()
        px_norm = -1.0 + 2.0 * px_cell / float(grid_n - 1)
        py_norm = -1.0 + 2.0 * py_cell / float(grid_n - 1)

        dist2 = (gx_flat - px_norm.unsqueeze(-1)) ** 2 + (gy_flat - py_norm.unsqueeze(-1)) ** 2
        local_win = torch.exp(-dist2 / (2.0 * 0.42 * 0.42))
        local_scores = (rem_flat - med_e.unsqueeze(-1)).clamp_min(0.0) * local_win
        local_probs = torch.softmax(18.0 * local_scores, dim=-1)

        cx_loc = (local_probs * gx_flat).sum(dim=-1)
        cy_loc = (local_probs * gy_flat).sum(dim=-1)
        sx = ((local_probs * (gx_flat - cx_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        sy = ((local_probs * (gy_flat - cy_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        half_loc = torch.maximum(2.1 * sx, 2.1 * sy).clamp(min_half, max_half)

        if p_idx == 0:
            cx = cx_loc * z_conf
            cy = cy_loc * z_conf
            half = half_loc * z_conf + (1.0 - z_conf) * 1.0
            prev_cx, prev_cy, prev_half = cx, cy, half
        else:
            tight_half = (prev_half * 0.72).clamp(0.28, 0.56)
            use_p2 = (z_conf > 0.35).float()
            cx = use_p2 * cx_loc + (1.0 - use_p2) * prev_cx
            cy = use_p2 * cy_loc + (1.0 - use_p2) * prev_cy
            half = use_p2 * half_loc + (1.0 - use_p2) * tight_half

        cx = torch.minimum(torch.maximum(cx, -1.0 + half), 1.0 - half)
        cy = torch.minimum(torch.maximum(cy, -1.0 + half), 1.0 - half)

        rx = cx.view(b, 1, 1) + half.view(b, 1, 1) * lin_w.view(1, 1, w)
        ry = cy.view(b, 1, 1) + half.view(b, 1, 1) * lin_h.view(1, h, 1)
        grid = torch.stack([rx.expand(b, h, w), ry.expand(b, h, w)], dim=-1)
        grid_b2 = grid.unsqueeze(1).expand(b, 2, h, w, 2).reshape(b * 2, h, w, 2)
        warped = (
            F.grid_sample(
                keyframes.reshape(b * 2, c, h, w).float(),
                grid_b2,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            .to(frames.dtype)
            .view(b, 2, c, h, w)
        )
        crops_list.append(warped)

        x0 = ((cx - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y0 = ((cy - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        x1 = ((cx + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y1 = ((cy + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        boxes_list.append(torch.stack([x0, y0, x1, y1], dim=-1))

        cell_y = torch.arange(grid_n, device=device, dtype=torch.float32).view(1, grid_n, 1)
        cell_x = torch.arange(grid_n, device=device, dtype=torch.float32).view(1, 1, grid_n)
        d2_cell = (cell_y - py_cell.view(b, 1, 1)) ** 2 + (cell_x - px_cell.view(b, 1, 1)) ** 2
        remaining = remaining.masked_fill(d2_cell <= (3.2 * 3.2), 0.0)

    roi_crops = torch.cat(crops_list, dim=1)
    roi_boxes = torch.stack(boxes_list, dim=1)
    z1 = confs_list[0]
    z2 = confs_list[1] if len(confs_list) > 1 else torch.zeros_like(z1)
    motion_stats = torch.stack(
        [max_e.clamp(0.0, 2.0), peak1_gap.clamp(0.0, 2.0), z1, z2], dim=-1
    ).to(frames.dtype)
    return roi_crops, motion_stats, roi_boxes, causal_m14


def compute_symmetric_infonce(
    vis_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Visual-Text Contrastive Loss (InfoNCE) computed in float32 for AMP stability."""
    if vis_emb.shape[0] < 2:
        return vis_emb.new_tensor(0.0, dtype=torch.float32)
    v = F.normalize(vis_emb.float(), dim=-1)
    t = F.normalize(txt_emb.float(), dim=-1)
    scale = logit_scale.float().exp().clamp(1.0, 30.0)
    logits = scale * (v @ t.t())
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


class ScratchMotionMultiROIEncoder(nn.Module):
    """Module 2: 100% From-Scratch Causal Visual-Motion-ROI Encoder + OnlineTokenMemory."""

    def __init__(
        self,
        dim: int = 384,
        dropout: float = 0.2,
        memory_capacity: int = 16,
        bow_size: int = 512,
    ):
        super().__init__()
        self.dim = dim
        self.memory_capacity = memory_capacity
        self.bow_size = bow_size

        # 100% Random-Init GroupNorm ResNet-18 + Strictly Causal TSM (past t-1 -> t only)
        self.backbone = resnet18(weights=None, norm_layer=lambda ch: nn.GroupNorm(32, ch))
        inject_causal_tsm(self.backbone, fold_div=4)
        self.backbone.fc = nn.Identity()

        # Projections for global layer4 (512), dense layer3 14x14 patches (256), and zoomed ROI crops (512)
        self.global_proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim))
        self.patch_proj = nn.Sequential(nn.Conv2d(256, dim, kernel_size=1, bias=False), nn.GroupNorm(16, dim), nn.GELU())
        self.patch_attn = nn.Linear(dim, 1)
        self.roi_proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim))
        self.roi_type_emb = nn.Parameter(torch.randn(1, 4, dim) * 0.02)

        # Strictly causal signed+abs frame-difference CNN branch
        self.motion_stem = FrameDiffStem(dim, grid_size=4)
        self.seq_fuse = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        # 2-Layer Strictly Causal Temporal Transformer over frames t=0..T-1
        nhead = max(4, dim // 64)
        temp_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.causal_temporal = nn.TransformerEncoder(temp_layer, num_layers=2, enable_nested_tensor=False)
        self.temp_norm = nn.LayerNorm(dim)

        # Cross-segment OnlineTokenMemory fusion
        self.mem_attn = nn.MultiheadAttention(dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.mem_norm = nn.LayerNorm(dim)

        # Segment summary, Silence Gate, Span head, Contrastive head, and Visual Content-Word BoW head
        self.seg_summary_proj = nn.Sequential(nn.Linear(dim * 3 + 4, dim), nn.GELU(), nn.LayerNorm(dim))
        self.counter_head = nn.Sequential(
            nn.Linear(dim * 4 + 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 2),
        )
        self.span_head = nn.Linear(dim, 2)
        self.vis_contrast_proj = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.bow_head = nn.Linear(dim, bow_size) if bow_size > 0 else None

    def _run_backbone(self, x: torch.Tensor, num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
        set_tsm_num_frames(self.backbone, num_frames)
        m = self.backbone
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        h = m.layer1(h)
        h = m.layer2(h)
        feat_l3 = m.layer3(h)  # (N, 256, 14, 14)
        feat_l4 = m.layer4(feat_l3)  # (N, 512, 7, 7)
        pooled_l4 = feat_l4.mean(dim=(2, 3))  # (N, 512)
        return pooled_l4, feat_l3

    def encode_strictly_causal_frames(
        self,
        frames: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal frame-by-frame global + motion-weighted 14x14 + TSM + Temporal Transformer.

        Guaranteed mathematical causality: modifying frames[:, k:] for any k leaves outputs[:, :k]
        bit-for-bit identical (up to floating-point tolerance).
        """
        b, t, c, h, w = frames.shape
        device = frames.device

        per_frame_diff = torch.zeros((b, t, h, w), device=device, dtype=torch.float32)
        if t > 1:
            per_frame_diff[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=2)
        non_black = (frames.float().mean(dim=2) > -0.92).float()
        per_frame_diff = per_frame_diff * non_black

        pooled_g, feat_l3 = self._run_backbone(frames.reshape(b * t, c, h, w), num_frames=t)
        cls_proj = self.global_proj(pooled_g).view(b, t, self.dim)

        # Dense 14x14 spatial patch tokens weighted strictly causally by frame-t motion
        p_map = self.patch_proj(feat_l3)  # (B*T, D, 14, 14)
        gh, gw = p_map.shape[2], p_map.shape[3]
        p_tokens = p_map.flatten(2).transpose(1, 2).view(b, t, gh * gw, self.dim)
        m_patch = F.adaptive_avg_pool2d(per_frame_diff.reshape(b * t, 1, h, w), (gh, gw)).view(b, t, gh * gw, 1)
        p_scores = self.patch_attn(p_tokens) + 2.0 * m_patch.to(p_tokens.dtype)
        p_w = torch.softmax(p_scores, dim=2)
        active_patch_seq = (p_tokens * p_w).sum(dim=2)  # (B, T, D)

        mot_seq = self.motion_stem(frames).mean(dim=2)  # (B, T, D) strictly causal

        fused = self.seq_fuse(torch.cat([cls_proj, active_patch_seq, mot_seq], dim=-1))
        pos = sinusoidal_encoding(torch.arange(t, device=device), self.dim).to(fused.dtype)
        fused = fused + pos.unsqueeze(0)

        causal_mask = torch.triu(
            torch.full((t, t), float("-inf"), device=device, dtype=fused.dtype), diagonal=1
        )
        temp_seq = self.temp_norm(fused + self.causal_temporal(fused, mask=causal_mask))

        if prev_memory is not None and prev_memory.shape[1] > 0:
            mem_out, _ = self.mem_attn(temp_seq, prev_memory.to(temp_seq.dtype), prev_memory.to(temp_seq.dtype))
            temp_seq = self.mem_norm(temp_seq + 0.35 * mem_out)

        mem_tok_list, mem_w_list = [], []
        cur_w = torch.ones((t,), device=device, dtype=torch.float32)
        for bi in range(b):
            if prev_memory is not None and prev_weights is not None:
                all_t = torch.cat([prev_memory[bi].to(temp_seq.dtype), temp_seq[bi]], dim=0)
                all_w = torch.cat([prev_weights[bi].float() * 0.85, cur_w], dim=0)
            else:
                all_t = temp_seq[bi]
                all_w = cur_w
            ct, cw = weighted_cluster(all_t, all_w, capacity=self.memory_capacity)
            mem_tok_list.append(ct)
            mem_w_list.append(cw)
        new_mem = torch.stack(mem_tok_list, dim=0)
        new_mem_w = torch.stack(mem_w_list, dim=0)

        return {
            "temp_seq": temp_seq,
            "active_patch_seq": active_patch_seq,
            "mot_seq": mot_seq,
            "mem_tokens": new_mem,
            "mem_weights": new_mem_w,
        }

    def forward(
        self,
        frames: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
        fast_roi: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode one 8-frame causal segment (B, T, 3, H, W) into rich segment + memory tokens."""
        b, t, c, h, w = frames.shape
        base = self.encode_strictly_causal_frames(frames, prev_memory=prev_memory, prev_weights=prev_weights)
        temp_seq = base["temp_seq"]
        active_patch_seq = base["active_patch_seq"]
        mot_seq = base["mot_seq"]

        roi_crops, motion_stats, roi_boxes, _causal_m14 = extract_multipeak_motion_roi_scratch(frames, max_peaks=2)
        n_roi = roi_crops.shape[1]  # 4 (2 peaks x 2 keyframes)

        if fast_roi:
            # Fast mode for long multi-segment timeline streams (encodes 2 peak keyframes instead of 4)
            crops_2 = torch.stack([roi_crops[:, 0], roi_crops[:, 2]], dim=1)  # (B, 2, C, H, W)
            pooled_r2, _ = self._run_backbone(crops_2.reshape(b * 2, c, h, w), num_frames=1)
            pooled_r = pooled_r2.view(b, 2, 512).repeat_interleave(2, dim=1)
        else:
            # Independent ROI crop encoding (num_frames=1 so TSM does NOT mix Peak 1 & Peak 2!)
            pooled_r, _ = self._run_backbone(roi_crops.reshape(b * n_roi, c, h, w), num_frames=1)
            pooled_r = pooled_r.view(b, n_roi, 512)

        roi_tokens = self.roi_proj(pooled_r) + self.roi_type_emb[:, :n_roi, :].to(temp_seq.dtype)
        rich_tokens = torch.cat([temp_seq, active_patch_seq, roi_tokens], dim=1)  # (B, 20, D)

        avg = rich_tokens.mean(dim=1)
        roi1_mean = roi_tokens[:, :2, :].mean(dim=1)
        roi2_mean = roi_tokens[:, 2:4, :].mean(dim=1)
        mot_mean = mot_seq.mean(dim=1)
        temp_mean = temp_seq.mean(dim=1)

        seg_embed = self.seg_summary_proj(
            torch.cat([temp_mean, 0.5 * (roi1_mean + roi2_mean), mot_mean, motion_stats.to(avg.dtype)], dim=-1)
        )
        count_in = torch.cat(
            [temp_mean, roi1_mean, roi2_mean, mot_mean, motion_stats.to(avg.dtype)],
            dim=-1,
        )
        count_logits = self.counter_head(count_in)
        spans = self.span_head(seg_embed).sigmoid().sort(dim=-1).values
        vis_contrast = self.vis_contrast_proj(seg_embed)
        bow_logits = self.bow_head(seg_embed) if self.bow_head is not None else None

        return {
            "seq": temp_seq,
            "rich_tokens": rich_tokens,
            "avg": avg,
            "seg_embed": seg_embed,
            "vis_contrast": vis_contrast,
            "count_logits": count_logits,
            "spans": spans,
            "bow_logits": bow_logits,
            "roi_boxes": roi_boxes[:, 0, :],
            "roi_boxes_all": roi_boxes,
            "motion_stats": motion_stats,
            "mem_tokens": base["mem_tokens"],
            "mem_weights": base["mem_weights"],
        }


class CausalStreamBoundaryModule(nn.Module):
    """Module 3: Strictly Causal Multi-Segment Stream Transformer & Learned Event Boundary Head.

    Given causal segment embeddings `(B, S, D)` and motion stats `(B, S, 4)`:
      1. Computes strictly causal change features `(h_s - h_{s-1}, |h_s - h_{s-1}|, 1 - cos(h_s, h_{s-1}))`.
      2. Runs a 2-Layer Strictly Causal Stream Transformer (upper-triangular mask).
      3. Predicts 4 causal boundary/activity logits per segment `s`:
           - `active_logit`: active foreground event vs silence
           - `start_logit`: new event started (`scene_popup` trigger)
           - `end_logit`: current event ended (`chapter_summary` trigger)
           - `shift_logit`: sharp transition between consecutive events
    """

    def __init__(self, dim: int = 384, dropout: float = 0.2, max_stream_len: int = 32):
        super().__init__()
        self.dim = dim
        self.max_stream_len = max_stream_len
        nhead = max(4, dim // 64)

        self.change_fuse = nn.Sequential(
            nn.Linear(dim * 3 + 5, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.causal_stream = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.stream_norm = nn.LayerNorm(dim)

        # Learned Event Boundary Head: outputs [active, start, end, shift]
        self.boundary_head = nn.Sequential(
            nn.Linear(dim * 2 + 5, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 4),
        )
        self.chapter_contrast_proj = nn.Linear(dim, dim)

    def forward(
        self,
        seg_embeds: torch.Tensor,
        motion_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal stream forward over `(B, S, D)` and `(B, S, 4)`."""
        b, s, d = seg_embeds.shape
        device = seg_embeds.device

        # Strictly causal inter-segment change features (s=0 compares to itself -> zero delta)
        prev = torch.cat([seg_embeds[:, :1, :], seg_embeds[:, :-1, :]], dim=1)
        delta = seg_embeds - prev
        abs_delta = delta.abs()
        cos_sim = F.cosine_similarity(seg_embeds.float(), prev.float(), dim=-1).unsqueeze(-1).to(seg_embeds.dtype)
        cos_dist = (1.0 - cos_sim).clamp(0.0, 2.0)
        if s > 0:
            cos_dist = cos_dist.clone()
            cos_dist[:, 0, :] = 0.0

        change_in = torch.cat([seg_embeds, delta, abs_delta, cos_dist, motion_stats.to(seg_embeds.dtype)], dim=-1)
        fused = self.change_fuse(change_in)
        pos = sinusoidal_encoding(torch.arange(s, device=device), d).to(fused.dtype)
        fused = fused + pos.unsqueeze(0)

        causal_mask = torch.triu(
            torch.full((s, s), float("-inf"), device=device, dtype=fused.dtype), diagonal=1
        )
        ctx = self.stream_norm(fused + self.causal_stream(fused, mask=causal_mask))

        head_in = torch.cat([ctx, delta, cos_dist, motion_stats.to(ctx.dtype)], dim=-1)
        logits = self.boundary_head(head_in)  # (B, S, 4) -> [active, start, end, shift]
        return {
            "stream_ctx": ctx,
            "boundary_logits": logits,
            "active_logit": logits[..., 0],
            "start_logit": logits[..., 1],
            "end_logit": logits[..., 2],
            "shift_logit": logits[..., 3],
            "cos_dist": cos_dist.squeeze(-1),
        }


class HierarchicalChapterDecoder(nn.Module):
    """Module 4: 3-Layer Causal Cross-Attention Transformer Decoder with Weight-Tied Maximal Vocab.

    Supports BOTH:
      - `mode_id = 0`: micro-segment captioning over 20 rich visual+ROI tokens
      - `mode_id = 1`: chapter-level title/summary generation over accumulated `OnlineTokenMemory`
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 384,
        num_layers: int = 3,
        dropout: float = 0.2,
        max_words: int = 32,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_words = max_words

        self.word_embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        nn.init.normal_(self.word_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.word_embed.weight[0].zero_()
        self.mode_embed = nn.Embedding(2, dim)  # 0=segment, 1=chapter
        nn.init.normal_(self.mode_embed.weight, mean=0.0, std=0.02)
        self.embed_drop = nn.Dropout(dropout)
        self.mem_norm = nn.LayerNorm(dim)

        nhead = max(4, dim // 64)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=True)
        # Weight Tying dramatically improves tail-word generalization on 10k-16k+ vocabularies!
        self.lm_head.weight = self.word_embed.weight

        # Text encoder projection for symmetric Visual-Text InfoNCE Contrastive Alignment
        self.txt_contrast_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def encode_text_contrast(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute content-masked pooled text embedding for InfoNCE alignment."""
        content_mask = (token_ids > 2).float()
        emb = self.word_embed(token_ids)
        pooled = (emb * content_mask.unsqueeze(-1).to(emb.dtype)).sum(dim=1) / content_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0).to(emb.dtype)
        return self.txt_contrast_proj(pooled)

    def forward_logits(
        self,
        memory: torch.Tensor,
        input_ids: torch.Tensor,
        mode_id: int = 0,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Parallel teacher-forced Transformer decoding returning `(B, L, V)` logits."""
        b, seq_len = input_ids.shape
        device = input_ids.device

        mem = self.mem_norm(memory)
        mode_vec = self.mode_embed.weight[mode_id].view(1, 1, self.dim).to(mem.dtype)
        mem = mem + mode_vec

        pos = sinusoidal_encoding(torch.arange(seq_len, device=device), self.dim).to(mem.dtype)
        tgt = self.embed_drop(self.word_embed(input_ids) * math.sqrt(self.dim) + pos.unsqueeze(0))

        tgt_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1
        )
        tgt_pad_mask = input_ids.eq(0)

        h = self.decoder(
            tgt=tgt,
            memory=mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.lm_head(self.out_norm(h))

    @torch.no_grad()
    def generate(
        self,
        memory: torch.Tensor,
        vocab,
        mode_id: int = 0,
        beam_size: int = 1,
        max_words: int | None = None,
        min_words: int = 3,
        length_penalty: float = 0.72,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> list[str]:
        """Autoregressive greedy (`beam_size=1`) or beam search decoding with 3-gram blocking."""
        self.eval()
        max_len = int(max_words or self.max_words)
        b = memory.shape[0]
        device = memory.device

        if beam_size <= 1:
            seq = torch.ones((b, 1), dtype=torch.long, device=device)  # <bos>=1
            finished = torch.zeros((b,), dtype=torch.bool, device=device)
            generated: list[list[int]] = [[] for _ in range(b)]

            for step in range(max_len):
                logits = self.forward_logits(
                    memory, seq, mode_id=mode_id, memory_key_padding_mask=memory_key_padding_mask
                )[:, -1, :].float()
                logits[:, 0] = -1e9  # <pad>
                logits[:, 1] = -1e9  # <bos>
                logits[:, 3] = -1e9  # suppress <unk>
                if step < min_words:
                    logits[:, 2] = -1e9  # avoid premature <eos>

                next_ids = []
                for bi in range(b):
                    if finished[bi]:
                        next_ids.append(2)
                        continue
                    row_lg = logits[bi]
                    if generated[bi]:
                        row_lg[generated[bi][-1]] -= 2.5  # soft immediate-repeat penalty
                    top_cands = row_lg.topk(min(8, self.vocab_size)).indices.tolist()
                    chosen = top_cands[0]
                    for cid in top_cands:
                        if cid == 2 or not _has_repeated_ngram(generated[bi] + [cid], n=3):
                            chosen = cid
                            break
                    if chosen == 2:
                        finished[bi] = True
                    else:
                        generated[bi].append(chosen)
                    next_ids.append(chosen)

                seq = torch.cat([seq, torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)], dim=1)
                if bool(finished.all()):
                    break
            return [vocab.decode(ids) for ids in generated]

        # Batched per-item beam search for high-quality chapter titles & evaluation
        outputs: list[str] = []
        for bi in range(b):
            mem_i = memory[bi : bi + 1]
            pm_i = memory_key_padding_mask[bi : bi + 1] if memory_key_padding_mask is not None else None
            beams: list[tuple[float, list[int], bool]] = [(0.0, [1], False)]
            for step in range(max_len):
                active_beams = [bm for bm in beams if not bm[2]]
                if not active_beams:
                    break
                done_beams = [bm for bm in beams if bm[2]]
                inp = torch.tensor([bm[1] for bm in active_beams], dtype=torch.long, device=device)
                mem_rep = mem_i.expand(len(active_beams), -1, -1)
                pm_rep = pm_i.expand(len(active_beams), -1) if pm_i is not None else None
                logits = self.forward_logits(mem_rep, inp, mode_id=mode_id, memory_key_padding_mask=pm_rep)[
                    :, -1, :
                ].float()
                logits[:, 0] = -1e9
                logits[:, 1] = -1e9
                logits[:, 3] = -1e9
                if step < min_words:
                    logits[:, 2] = -1e9
                logp = F.log_softmax(logits, dim=-1)

                cands: list[tuple[float, list[int], bool]] = list(done_beams)
                k_top = min(beam_size + 4, self.vocab_size)
                for row_i, (sc, toks, _) in enumerate(active_beams):
                    topv, topi = logp[row_i].topk(k_top)
                    added = 0
                    for v, idx in zip(topv.tolist(), topi.tolist()):
                        if idx == 2:
                            cands.append((sc + v, toks, True))
                            added += 1
                        else:
                            if len(toks) >= 2 and idx == toks[-1]:
                                continue
                            if _has_repeated_ngram(toks[1:] + [idx], n=3):
                                continue
                            cands.append((sc + v, toks + [idx], False))
                            added += 1
                        if added >= beam_size:
                            break
                cands.sort(key=lambda item: item[0] / ((max(1, len(item[1]) - 1)) ** length_penalty), reverse=True)
                beams = cands[:beam_size]
            best_toks = beams[0][1][1:]
            outputs.append(vocab.decode(best_toks))
        return outputs


@dataclass
class OnlineChapterStreamState:
    """Stateful causal streaming buffer carried across live video frames/segments."""

    mem_tokens: torch.Tensor | None = None
    mem_weights: torch.Tensor | None = None
    seg_embeds: list[torch.Tensor] = field(default_factory=list)
    motion_stats: list[torch.Tensor] = field(default_factory=list)
    chapter_rich_tokens: list[torch.Tensor] = field(default_factory=list)
    chapter_seg_embeds: list[torch.Tensor] = field(default_factory=list)
    max_history: int = 16

    def reset_chapter_memory(self) -> None:
        self.chapter_rich_tokens.clear()
        self.chapter_seg_embeds.clear()


class OnlineLVCChapterScratch(nn.Module):
    """Run 020: Complete 100% From-Scratch Hierarchical OnlineLVC-Chapter-Scratch (Modules 2-4)."""

    def __init__(
        self,
        vocab_size: int,
        cfg: LVCConfig,
        max_words: int = 32,
        bow_size: int = 512,
        dec_layers: int = 3,
    ):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_words = max_words
        self.bow_size = bow_size
        self.arch_name = "online_lvc_chapter_scratch"
        self._initialization = "random_100pct_zero_pretrain"
        self.zero_pretrain = True

        d = cfg.dim
        self.encoder = ScratchMotionMultiROIEncoder(
            dim=d,
            dropout=cfg.dropout,
            memory_capacity=16,
            bow_size=bow_size,
        )
        self.stream_boundary = CausalStreamBoundaryModule(dim=d, dropout=cfg.dropout, max_stream_len=32)
        self.decoder = HierarchicalChapterDecoder(
            vocab_size=vocab_size,
            dim=d,
            num_layers=dec_layers,
            dropout=cfg.dropout,
            max_words=max_words,
        )
        # Chapter memory pooling projector (merges segment-level stream context + OnlineTokenMemory)
        self.chapter_pool_attn = nn.Linear(d, 1)

    def _pool_chapter_memory(
        self,
        seg_mem_list: list[torch.Tensor],
        stream_ctx_slice: torch.Tensor | None = None,
        capacity: int = 16,
    ) -> torch.Tensor:
        """Cluster arbitrary-length chapter segment tokens `(N_segs, M, D)` into fixed `(capacity, D)`."""
        cat_toks = torch.cat(seg_mem_list, dim=0)  # (N_total, D)
        if stream_ctx_slice is not None and stream_ctx_slice.shape[0] > 0:
            cat_toks = torch.cat([cat_toks, stream_ctx_slice.to(cat_toks.dtype)], dim=0)
        weights = torch.ones((cat_toks.shape[0],), device=cat_toks.device, dtype=torch.float32)
        pooled, _ = weighted_cluster(cat_toks, weights, capacity=capacity, iterations=2)
        if pooled.shape[0] < capacity:
            pad = pooled.new_zeros((capacity - pooled.shape[0], pooled.shape[-1]))
            pooled = torch.cat([pooled, pad], dim=0)
        return pooled

    def compute_clip_loss(
        self,
        frames: torch.Tensor,
        token_ids: torch.Tensor,
        active_mask: torch.Tensor,
        gt_spans: torch.Tensor,
        bow_targets: torch.Tensor | None = None,
        label_smoothing: float = 0.08,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Segment-level multi-task training loss: Caption CE + Silence Gate + InfoNCE + Span + BoW."""
        enc = self.encoder(frames)
        count_targets = active_mask.long()
        count_w = frames.new_tensor([1.28, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            vis_mem = enc["rich_tokens"][act_idx]
            toks = token_ids[act_idx]
            spans_act = enc["spans"][act_idx]
            spans_gt = gt_spans[act_idx]

            loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
            loss_giou = (1.0 - interval_giou(spans_act, spans_gt)).mean()

            # Symmetric Visual-Text InfoNCE Contrastive Alignment
            txt_emb = self.decoder.encode_text_contrast(toks)
            loss_infonce = compute_symmetric_infonce(
                enc["vis_contrast"][act_idx], txt_emb, self.encoder.logit_scale
            )

            # Auxiliary Visual Content-Word BoW Loss (dense visual gradients directly into ResNet-18!)
            if bow_targets is not None and enc["bow_logits"] is not None:
                bt = bow_targets[act_idx].float()
                pos_w = bt.new_full((bt.shape[-1],), 6.0)
                loss_bow = F.binary_cross_entropy_with_logits(
                    enc["bow_logits"][act_idx].float(), bt, pos_weight=pos_w
                )
            else:
                loss_bow = frames.new_tensor(0.0, dtype=torch.float32)

            # Parallel teacher-forced 3-Layer Causal Transformer Decoder Loss (mode_id=0)
            cap_lg = self.decoder.forward_logits(vis_mem, toks[:, :-1], mode_id=0).float()
            tgt = toks[:, 1:]
            ce = F.cross_entropy(
                cap_lg.transpose(1, 2),
                tgt,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt.ne(0)
            loss_cap = (ce.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()
            preds = cap_lg.argmax(dim=-1)
            tok_acc = float((preds.eq(tgt) & non_pad).sum()) / max(1, int(non_pad.sum()))
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            loss_infonce = frames.new_tensor(0.0, dtype=torch.float32)
            loss_bow = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = (
            1.60 * loss_cap
            + 1.05 * loss_count
            + 0.35 * loss_infonce
            + 0.65 * loss_bow
            + 0.30 * loss_l1
            + 0.30 * loss_giou
        )
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "count_loss": float(loss_count.detach()),
            "infonce_loss": float(loss_infonce.detach()),
            "bow_loss": float(loss_bow.detach()),
            "token_acc": float(tok_acc),
        }

    def compute_stream_chapter_loss(
        self,
        stream_frames: torch.Tensor,
        boundary_targets: torch.Tensor,
        chapter_spans: list[list[tuple[int, int, torch.Tensor]]],
        label_smoothing: float = 0.08,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-Event Stream Loss: Module 3 Learned Boundary Head + Module 4 Chapter Decoder + InfoNCE.

        Args:
            stream_frames: `(B, S, T, 3, H, W)` consecutive causal segments of multi-event videos.
            boundary_targets: `(B, S, 4)` soft targets `[is_active, is_start, is_end, is_shift]`.
            chapter_spans: per batch item, list of `(seg_start, seg_end_incl, token_ids_1d)` for
                each real annotated chapter/event inside the stream.
        """
        b, s, t, c, h, w = stream_frames.shape
        flat_frames = stream_frames.reshape(b * s, t, c, h, w)

        # Encode all S segments cleanly (fast_roi=True halves ROI overhead for multi-segment streams)
        enc = self.encoder(flat_frames, fast_roi=True)
        seg_embeds = enc["seg_embed"].view(b, s, self.cfg.dim)
        motion_stats = enc["motion_stats"].view(b, s, 4)
        mem_tokens = enc["mem_tokens"].view(b, s, -1, self.cfg.dim)  # (B, S, M, D)

        # Module 3: Strictly Causal Stream Boundary Head
        bnd_out = self.stream_boundary(seg_embeds, motion_stats)
        b_logits = bnd_out["boundary_logits"].float()  # (B, S, 4)
        b_tgts = boundary_targets.float()

        # Balanced BCE for active vs silence + Focal Loss for sparse start/end/shift boundaries!
        loss_act = F.binary_cross_entropy_with_logits(b_logits[..., 0], b_tgts[..., 0])
        loss_start = sigmoid_focal_loss(b_logits[..., 1], b_tgts[..., 1], alpha=0.72, gamma=2.0).mean()
        loss_end = sigmoid_focal_loss(b_logits[..., 2], b_tgts[..., 2], alpha=0.72, gamma=2.0).mean()
        loss_shift = sigmoid_focal_loss(b_logits[..., 3], b_tgts[..., 3], alpha=0.72, gamma=2.0).mean()
        loss_boundary = 0.85 * loss_act + 1.40 * (loss_start + loss_end + loss_shift)

        # Contrastive inter-segment coherence: penalize high similarity across shift boundaries,
        # encourage smooth similarity inside the same event!
        if s > 1:
            cos_d = bnd_out["cos_dist"][:, 1:].float()  # in [0, 2]
            is_shift_gt = (b_tgts[:, 1:, 3] > 0.5).float()
            same_loss = (1.0 - is_shift_gt) * cos_d
            diff_loss = is_shift_gt * (0.45 - cos_d).clamp_min(0.0)
            loss_coherence = (same_loss + 2.0 * diff_loss).mean()
        else:
            loss_coherence = stream_frames.new_tensor(0.0, dtype=torch.float32)

        # Module 4: Chapter-Level Memory Pooling + Chapter Title Decoder + Chapter InfoNCE
        chap_mems: list[torch.Tensor] = []
        chap_vis_vecs: list[torch.Tensor] = []
        chap_toks: list[torch.Tensor] = []
        stream_ctx = bnd_out["stream_ctx"]  # (B, S, D)

        for bi in range(b):
            for seg_s, seg_e, tok_1d in chapter_spans[bi]:
                seg_s = max(0, min(s - 1, int(seg_s)))
                seg_e = max(seg_s, min(s - 1, int(seg_e)))
                # Pool OnlineTokenMemory tokens across all segments belonging to this chapter
                slice_mems = [mem_tokens[bi, si] for si in range(seg_s, seg_e + 1)]
                ctx_slice = stream_ctx[bi, seg_s : seg_e + 1]
                pooled_mem = self._pool_chapter_memory(slice_mems, ctx_slice, capacity=16)
                chap_mems.append(pooled_mem)
                w_a = torch.softmax(self.chapter_pool_attn(pooled_mem).squeeze(-1), dim=0)
                chap_vis_vecs.append(self.stream_boundary.chapter_contrast_proj((pooled_mem * w_a.unsqueeze(-1)).sum(dim=0)))
                chap_toks.append(tok_1d)

        if chap_mems:
            cmem_t = torch.stack(chap_mems, dim=0)  # (C, 16, D)
            cvis_t = torch.stack(chap_vis_vecs, dim=0)  # (C, D)
            ctok_t = torch.stack(chap_toks, dim=0).to(stream_frames.device)  # (C, L)

            chap_lg = self.decoder.forward_logits(cmem_t, ctok_t[:, :-1], mode_id=1).float()
            tgt = ctok_t[:, 1:]
            ce = F.cross_entropy(
                chap_lg.transpose(1, 2),
                tgt,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt.ne(0)
            loss_chap_cap = (ce.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()

            ctxt_emb = self.decoder.encode_text_contrast(ctok_t)
            loss_chap_nce = compute_symmetric_infonce(cvis_t, ctxt_emb, self.encoder.logit_scale)
            chap_tok_acc = float((chap_lg.argmax(dim=-1).eq(tgt) & non_pad).sum()) / max(1, int(non_pad.sum()))
        else:
            loss_chap_cap = stream_frames.new_tensor(0.0, dtype=torch.float32)
            loss_chap_nce = stream_frames.new_tensor(0.0, dtype=torch.float32)
            chap_tok_acc = 0.0

        total = 1.80 * loss_boundary + 0.35 * loss_coherence + 1.35 * loss_chap_cap + 0.30 * loss_chap_nce
        return total, {
            "stream_total_loss": float(total.detach()),
            "boundary_loss": float(loss_boundary.detach()),
            "coherence_loss": float(loss_coherence.detach()),
            "chap_cap_loss": float(loss_chap_cap.detach()),
            "chap_nce_loss": float(loss_chap_nce.detach()),
            "chap_tok_acc": float(chap_tok_acc),
        }

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        vocab,
        beam_size: int = 1,
        max_words: int | None = None,
        act_threshold: float = 0.45,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Single-segment causal inference (100% API-compatible with Run 018/019 evaluators)."""
        self.eval()
        enc = self.encoder(frames, prev_memory=prev_memory, prev_weights=prev_weights)
        self._last_memory = (enc["mem_tokens"], enc["mem_weights"])
        b = frames.shape[0]

        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"].cpu().tolist()
        roi_boxes = enc["roi_boxes"].cpu().tolist()
        roi_boxes_all = enc["roi_boxes_all"].cpu().tolist()
        stats_all = enc["motion_stats"].float().cpu().tolist()

        # Decode only active items for maximum streaming speed
        active_indices = [i for i in range(b) if float(count_probs[i][1]) >= act_threshold]
        decoded_map: dict[int, str] = {}
        if active_indices:
            act_mem = enc["rich_tokens"][active_indices]
            caps = self.decoder.generate(act_mem, vocab, mode_id=0, beam_size=beam_size, max_words=max_words)
            for idx, cap in zip(active_indices, caps):
                decoded_map[idx] = cap

        results: list[dict[str, Any]] = []
        for i in range(b):
            sil_p = float(count_probs[i][0])
            act_p = float(count_probs[i][1])
            cap = decoded_map.get(i, "")
            is_sil = (act_p < act_threshold) or (not cap.strip())
            results.append(
                {
                    "is_silence": is_sil,
                    "caption": "silence" if is_sil else cap,
                    "active_prob": act_p,
                    "silence_prob": sil_p,
                    "span": [round(float(spans_all[i][0]), 3), round(float(spans_all[i][1]), 3)],
                    "roi_box": [round(float(v), 4) for v in roi_boxes[i]],
                    "roi_boxes_all": [[round(float(v), 4) for v in bx] for bx in roi_boxes_all[i]],
                    "motion_stats": [round(float(v), 4) for v in stats_all[i]],
                }
            )
        return results

    @torch.no_grad()
    def step_causal_stream(
        self,
        frames_8f: torch.Tensor,
        state: OnlineChapterStreamState,
        vocab,
        beam_size: int = 1,
        act_threshold: float = 0.45,
        max_words: int = 24,
        *,
        record_chapter: bool = True,
    ) -> dict[str, Any]:
        """Execute ONE strictly causal live-stream step (`frames_8f`: `(1, 8, 3, 224, 224)`).

        Returns micro-caption, Silence Gate, AND Module 3 Learned Boundary probabilities
        (`start_prob`, `end_prob`, `shift_prob`, `boundary_prob`) for `OnlineEventChapterizer`.
        """
        self.eval()
        enc = self.encoder(frames_8f, prev_memory=state.mem_tokens, prev_weights=state.mem_weights)
        state.mem_tokens = enc["mem_tokens"].detach()
        state.mem_weights = enc["mem_weights"].detach()

        seg_e = enc["seg_embed"][0].detach()
        m_stat = enc["motion_stats"][0].detach()
        state.seg_embeds.append(seg_e)
        state.motion_stats.append(m_stat)
        if len(state.seg_embeds) > state.max_history:
            state.seg_embeds.pop(0)
            state.motion_stats.pop(0)

        seg_seq = torch.stack(state.seg_embeds, dim=0).unsqueeze(0)  # (1, S, D)
        stat_seq = torch.stack(state.motion_stats, dim=0).unsqueeze(0)  # (1, S, 4)
        bnd = self.stream_boundary(seg_seq, stat_seq)
        last_logits = bnd["boundary_logits"][0, -1].float()
        probs = torch.sigmoid(last_logits).cpu().tolist()
        b_active_p, start_p, end_p, shift_p = [float(x) for x in probs]

        clip_probs = enc["count_logits"][0].float().softmax(dim=-1).cpu().tolist()
        clip_act_p = float(clip_probs[1])
        act_p = 0.65 * clip_act_p + 0.35 * b_active_p
        sil_p = 1.0 - act_p
        boundary_p = max(end_p, shift_p)

        if act_p < act_threshold:
            is_sil = True
            caption = "silence"
        else:
            caption = self.decoder.generate(
                enc["rich_tokens"], vocab, mode_id=0, beam_size=beam_size, max_words=max_words
            )[0]
            is_sil = not caption.strip()
            if is_sil:
                caption = "silence"

        if record_chapter:
            self.record_chapter_step(frames_8f, state)

        span = enc["spans"][0].cpu().tolist()
        return {
            "is_silence": is_sil,
            "caption": caption,
            "active_prob": round(act_p, 4),
            "silence_prob": round(sil_p, 4),
            "start_prob": round(start_p, 4),
            "end_prob": round(end_p, 4),
            "shift_prob": round(shift_p, 4),
            "boundary_prob": round(boundary_p, 4),
            "span": [round(float(span[0]), 3), round(float(span[1]), 3)],
            "roi_box": [round(float(v), 4) for v in enc["roi_boxes"][0].cpu().tolist()],
            "roi_boxes_all": [[round(float(v), 4) for v in bx] for bx in enc["roi_boxes_all"][0].cpu().tolist()],
            "motion_stats": [round(float(v), 4) for v in m_stat.float().cpu().tolist()],
        }

    @torch.no_grad()
    def record_chapter_step(self, frames: torch.Tensor, state: OnlineChapterStreamState) -> None:
        """Encode one chapter segment independently of the running stream memory."""
        enc = self.encoder(frames, fast_roi=True)
        state.chapter_rich_tokens.append(enc["mem_tokens"][0].detach())
        state.chapter_seg_embeds.append(enc["seg_embed"][0].detach())

    @torch.no_grad()
    def decode_chapter_from_state(
        self,
        state: OnlineChapterStreamState,
        vocab,
        beam_size: int = 3,
        max_words: int = 28,
    ) -> str:
        """Module 4: Decode a concise chapter summary sentence from accumulated `OnlineTokenMemory`."""
        self.eval()
        if not state.chapter_rich_tokens:
            return ""
        ctx_t = torch.stack(state.chapter_seg_embeds, dim=0) if state.chapter_seg_embeds else None
        pooled = self._pool_chapter_memory(state.chapter_rich_tokens, ctx_t, capacity=16).unsqueeze(0)
        return self.decoder.generate(pooled, vocab, mode_id=1, beam_size=beam_size, max_words=max_words)[0]

    @torch.no_grad()
    def predict_stream_chapters(
        self,
        stream_frames: torch.Tensor,
        segment_times: list[tuple[float, float]],
        vocab,
        boundary_thresh: float = 0.42,
        active_thresh: float = 0.42,
        beam_size: int = 1,
    ) -> dict[str, Any]:
        """Strictly causal multi-segment inference returning predicted boundaries + decoded chapters."""
        self.eval()
        s = stream_frames.shape[0]
        device = stream_frames.device
        enc = self.encoder(stream_frames, fast_roi=True)  # (S, ...)
        seg_embeds = enc["seg_embed"].unsqueeze(0)  # (1, S, D)
        motion_stats = enc["motion_stats"].unsqueeze(0)  # (1, S, 4)
        mem_tokens = enc["mem_tokens"]  # (S, M, D)
        clip_act_probs = enc["count_logits"].float().softmax(dim=-1)[:, 1].cpu().tolist()

        bnd = self.stream_boundary(seg_embeds, motion_stats)
        b_probs = torch.sigmoid(bnd["boundary_logits"][0].float()).cpu().tolist()  # (S, 4)
        stream_ctx = bnd["stream_ctx"][0]  # (S, D)

        pred_boundaries: list[float] = []
        pred_chapters: list[dict[str, Any]] = []
        step_outputs: list[dict[str, Any]] = []

        open_start_idx: int | None = None
        for si in range(s):
            ba_p, st_p, en_p, sh_p = [float(x) for x in b_probs[si]]
            act_p = 0.50 * float(clip_act_probs[si]) + 0.50 * ba_p
            is_act = act_p >= active_thresh
            t0, t1 = float(segment_times[si][0]), float(segment_times[si][1])
            bnd_score = max(en_p, sh_p)

            step_outputs.append(
                {
                    "seg_idx": si,
                    "start_sec": t0,
                    "end_sec": t1,
                    "active_prob": act_p,
                    "start_prob": st_p,
                    "end_prob": en_p,
                    "shift_prob": sh_p,
                    "boundary_prob": bnd_score,
                }
            )

            if open_start_idx is None:
                if is_act or st_p >= boundary_thresh:
                    open_start_idx = si
                    if si > 0:
                        pred_boundaries.append(t0)
            else:
                dur_segs = si - open_start_idx
                # Close current chapter if model predicts shift/end boundary or silence drop
                should_close = False
                reopen_here = False
                if sh_p >= boundary_thresh and dur_segs >= 1:
                    should_close = True
                    reopen_here = is_act
                elif en_p >= boundary_thresh and dur_segs >= 1:
                    should_close = True
                    reopen_here = False
                elif not is_act and dur_segs >= 1:
                    should_close = True
                    reopen_here = False

                if should_close:
                    ch_end_idx = si if (en_p >= boundary_thresh and not reopen_here) else (si - 1)
                    ch_end_idx = max(open_start_idx, ch_end_idx)
                    ch_t0 = float(segment_times[open_start_idx][0])
                    ch_t1 = float(segment_times[ch_end_idx][1])
                    pred_boundaries.append(ch_t1)

                    slice_mems = [mem_tokens[k] for k in range(open_start_idx, ch_end_idx + 1)]
                    pooled = self._pool_chapter_memory(
                        slice_mems, stream_ctx[open_start_idx : ch_end_idx + 1], capacity=16
                    ).unsqueeze(0)
                    cap = self.decoder.generate(pooled, vocab, mode_id=1, beam_size=beam_size, max_words=28)[0]
                    pred_chapters.append(
                        {
                            "start": ch_t0,
                            "end": ch_t1,
                            "seg_start": open_start_idx,
                            "seg_end": ch_end_idx,
                            "caption": cap,
                        }
                    )
                    open_start_idx = si if reopen_here else None

        if open_start_idx is not None:
            ch_t0 = float(segment_times[open_start_idx][0])
            ch_t1 = float(segment_times[s - 1][1])
            slice_mems = [mem_tokens[k] for k in range(open_start_idx, s)]
            pooled = self._pool_chapter_memory(slice_mems, stream_ctx[open_start_idx:s], capacity=16).unsqueeze(0)
            cap = self.decoder.generate(pooled, vocab, mode_id=1, beam_size=beam_size, max_words=28)[0]
            pred_chapters.append(
                {
                    "start": ch_t0,
                    "end": ch_t1,
                    "seg_start": open_start_idx,
                    "seg_end": s - 1,
                    "caption": cap,
                }
            )

        # Deduplicate boundaries closer than 1.5s
        dedup_b: list[float] = []
        for b_t in sorted(pred_boundaries):
            if not dedup_b or (b_t - dedup_b[-1]) >= 1.5:
                dedup_b.append(round(b_t, 2))

        return {
            "boundaries": dedup_b,
            "chapters": pred_chapters,
            "steps": step_outputs,
        }


def build_chapter_scratch_model(
    vocab_size: int,
    cfg: LVCConfig | None = None,
    max_words: int = 32,
    bow_size: int = 512,
    dec_layers: int = 3,
    seed: int = 17,
) -> OnlineLVCChapterScratch:
    """Instantiate a 100% From-Scratch random-init `OnlineLVCChapterScratch` model."""
    torch.manual_seed(seed)
    c = (cfg or LVCConfig(dim=384, dropout=0.20, seed=seed)).validate()
    return OnlineLVCChapterScratch(
        vocab_size=vocab_size,
        cfg=c,
        max_words=max_words,
        bow_size=bow_size,
        dec_layers=dec_layers,
    )
