"""PBL6 From-Scratch Model Zoo & Temporally-Consistent Video Data Augmentation.

Provides three 100% from-scratch video captioning architectures for comparative evaluation:
1. `s2vt_scratch`: GroupNorm ResNet-18 + Causal Temporal Conv + 2-Layer S2VT LSTM + Silence Gate
2. `temporal_attn_scratch`: GroupNorm ResNet-18 + FrameDiff + Bahdanau Temporal Attention LSTM + Silence Gate
3. `online_lvc_scratch`: Full Renewed Online LVC (Motion-RGB + Multi-Scale Pyramid + OnlineTokenMemory
   + Deformable Transformer + 3 Parallel Heads + Caption Consolidation, arXiv:2406.14206v2)
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .config import LVCConfig
from .models import (
    FrameDiffStem,
    OnlineLVCModel,
    build_online_lvc,
    compute_causal_motion_roi,
    inject_causal_tsm,
    interval_giou,
    set_tsm_num_frames,
    sigmoid_focal_loss,
)

PBL6_MODEL_NAMES = ("s2vt_scratch", "temporal_attn_scratch", "online_lvc_scratch")


class VideoAugmentor(nn.Module):
    """Temporally-consistent GPU video augmentation for (B, T, 3, H, W) tensors in [-1, 1].

    Applies identical spatial crop, horizontal flip, color jitter, optional distant-CCTV scale
    simulation, and cutout across all T frames of each clip so inter-frame motion differences
    (Delta I_t = I_t - I_{t-1}) remain physically valid.
    """

    def __init__(self, mode: str = "strong", image_size: int = 224, cctv_sim: bool = False):
        super().__init__()
        if mode not in ("none", "light", "strong"):
            raise ValueError(f"Unsupported augmentation mode: {mode}")
        self.mode = mode
        self.image_size = image_size
        self.cctv_sim = cctv_sim

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if self.mode == "none" or not self.training:
            return frames

        b, t, c, h, w = frames.shape
        device = frames.device
        out = frames.clone()

        flip_prob = 0.5
        min_scale = 0.86 if self.mode == "light" else 0.78
        jitter_strength = 0.10 if self.mode == "light" else 0.18
        cutout_prob = 0.15 if self.mode == "light" else 0.30

        # 1. Temporally-consistent Random Horizontal Flip
        flip_mask = torch.rand((b, 1, 1, 1, 1), device=device) < flip_prob
        out = torch.where(flip_mask, out.flip(dims=[-1]), out)

        # 2. Batched temporally-consistent Random Resized Crop via single grid_sample kernel
        do_crop = torch.rand((b,), device=device) < 0.85
        scale = torch.where(
            do_crop,
            torch.empty((b,), device=device, dtype=torch.float32).uniform_(min_scale, 1.0),
            torch.ones((b,), device=device, dtype=torch.float32),
        )
        max_shift = (1.0 - scale).clamp_min(0.0)
        shift_x = (torch.rand((b,), device=device, dtype=torch.float32) * 2.0 - 1.0) * max_shift
        shift_y = (torch.rand((b,), device=device, dtype=torch.float32) * 2.0 - 1.0) * max_shift
        lin = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        lin_w = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        gx = shift_x.view(b, 1, 1) + scale.view(b, 1, 1) * lin_w.view(1, 1, w)
        gy = shift_y.view(b, 1, 1) + scale.view(b, 1, 1) * lin.view(1, h, 1)
        grid = torch.stack([gx.expand(b, h, w), gy.expand(b, h, w)], dim=-1)
        grid_bt = grid.unsqueeze(1).expand(b, t, h, w, 2).reshape(b * t, h, w, 2)
        out = F.grid_sample(
            out.reshape(b * t, c, h, w).float(),
            grid_bt,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).to(frames.dtype).reshape(b, t, c, h, w)

        # 3. Temporally-consistent Brightness & Contrast Jitter in [-1, 1]
        bright = torch.empty((b, 1, 1, 1, 1), device=device, dtype=out.dtype).uniform_(
            -jitter_strength, jitter_strength
        )
        contrast = torch.empty((b, 1, 1, 1, 1), device=device, dtype=out.dtype).uniform_(
            1.0 - jitter_strength, 1.0 + jitter_strength
        )
        channel_scale = torch.empty((b, 1, c, 1, 1), device=device, dtype=out.dtype).uniform_(
            1.0 - 0.5 * jitter_strength, 1.0 + 0.5 * jitter_strength
        )
        out = ((out * contrast + bright) * channel_scale).clamp(-1.0, 1.0)

        # 4. Optional distant-CCTV zoom-out + low-res surveillance blur simulation
        if self.cctv_sim and self.mode == "strong":
            for i in range(b):
                if float(torch.rand(())) < 0.25:
                    s_frac = float(torch.empty(()).uniform_(0.56, 0.80))
                    nh = max(64, int(round(h * s_frac)))
                    nw = max(64, int(round(w * s_frac)))
                    small = F.interpolate(
                        out[i].float(), size=(nh, nw), mode="bilinear", align_corners=False
                    )
                    # Mild surveillance downscale-upscale compression blur
                    if float(torch.rand(())) < 0.65:
                        small = F.interpolate(
                            F.interpolate(small, size=(max(32, nh // 2), max(32, nw // 2)), mode="bilinear", align_corners=False),
                            size=(nh, nw),
                            mode="bilinear",
                            align_corners=False,
                        )
                    bg_val = float(torch.empty(()).uniform_(-0.95, -0.35))
                    canvas = torch.full_like(out[i], bg_val)
                    top = int(torch.randint(0, max(1, h - nh + 1), ()))
                    left = int(torch.randint(0, max(1, w - nw + 1), ()))
                    canvas[:, :, top : top + nh, left : left + nw] = small.to(out.dtype)
                    out[i] = canvas

        # 5. Temporally-consistent Spatial Cutout / Random Erasing
        for i in range(b):
            if float(torch.rand(())) < cutout_prob:
                eh = int(torch.randint(16, 40, ()))
                ew = int(torch.randint(16, 40, ()))
                et = int(torch.randint(0, max(1, h - eh + 1), ()))
                el = int(torch.randint(0, max(1, w - ew + 1), ()))
                out[i, :, :, et : et + eh, el : el + ew] = 0.0

        return out


class ScratchVisualBackbone(nn.Module):
    """100% From-Scratch GroupNorm ResNet-18 + optional Causal TSM, 4x4 Motion-ROI Zoom, & FrameDiff."""

    def __init__(
        self,
        dim: int = 256,
        use_motion_stem: bool = False,
        use_tsm: bool = False,
        use_motion_roi: bool = False,
        grid_size: int = 4,
    ):
        super().__init__()
        self.backbone = resnet18(weights=None, norm_layer=lambda ch: nn.GroupNorm(32, ch))
        if use_tsm:
            inject_causal_tsm(self.backbone, fold_div=4)
        self.backbone.fc = nn.Identity()
        self.grid_size = grid_size
        self.use_tsm = use_tsm
        self.use_motion_roi = use_motion_roi and use_motion_stem
        self.use_motion_stem = use_motion_stem

        self.rgb_proj = nn.Linear(512, dim) if not self.use_motion_roi else None
        self.rgb_conv_proj = nn.Conv2d(512, dim, kernel_size=1) if self.use_motion_roi else None
        self.roi_proj = nn.Conv2d(256, dim, kernel_size=1) if self.use_motion_roi else None
        self.motion_stem = (
            FrameDiffStem(dim, grid_size=grid_size) if use_motion_stem else None
        )
        self.roi_gate = nn.Linear(dim * 3, dim) if self.use_motion_roi else None
        self.roi_attn = nn.Linear(dim, 1) if self.use_motion_roi else None
        self.norm = nn.LayerNorm(dim)

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        x_bt = frames.reshape(b * t, c, h, w)
        if self.use_tsm:
            set_tsm_num_frames(self.backbone, t)

        if self.use_motion_roi and self.motion_stem is not None:
            m = self.backbone
            x = m.maxpool(m.relu(m.bn1(m.conv1(x_bt))))
            x = m.layer1(x)
            x = m.layer2(x)
            feat_l3 = m.layer3(x)
            feat_l4 = m.layer4(feat_l3)

            n_tok = self.grid_size * self.grid_size
            roi_grid, mot_cell = compute_causal_motion_roi(
                frames, map_size=14, grid_size=self.grid_size
            )
            rgb_4x4 = F.adaptive_avg_pool2d(
                self.rgb_conv_proj(feat_l4), (self.grid_size, self.grid_size)
            )
            roi_4x4 = self.roi_proj(
                F.grid_sample(
                    feat_l3.float(),
                    roi_grid.float(),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                ).to(feat_l3.dtype)
            )
            rgb_tokens = rgb_4x4.flatten(2).transpose(1, 2).reshape(b, t, n_tok, -1)
            roi_tokens = roi_4x4.flatten(2).transpose(1, 2).reshape(b, t, n_tok, -1)
            mot_tokens = self.motion_stem(frames)

            fused_in = torch.cat([rgb_tokens, roi_tokens, mot_tokens], dim=-1)
            seq_tok = self.norm(
                0.5 * rgb_tokens + 0.3 * roi_tokens + 0.2 * mot_tokens + self.roi_gate(fused_in)
            )
            roi_w = torch.softmax(
                self.roi_attn(seq_tok) + 1.5 * mot_cell.to(seq_tok.dtype), dim=2
            )
            seq = (seq_tok * roi_w).sum(dim=2)
            return {
                "seq_features": seq,
                "rgb_features": (rgb_tokens * roi_w).sum(dim=2),
                "motion_pooled": (mot_tokens * roi_w).sum(dim=2),
            }

        rgb_feat = self.backbone(x_bt).reshape(b, t, 512)
        rgb_proj = self.rgb_proj(rgb_feat)
        if self.motion_stem is not None:
            mot_tokens = self.motion_stem(frames)
            mot_pooled = mot_tokens.mean(dim=2)
            seq = self.norm(rgb_proj + mot_pooled)
        else:
            diff_mag = torch.zeros_like(rgb_proj)
            if t > 1:
                raw_diff = (frames[:, 1:] - frames[:, :-1]).abs().mean(dim=(2, 3, 4), keepdim=False)
                diff_mag[:, 1:] = raw_diff.unsqueeze(-1)
            mot_pooled = diff_mag
            seq = self.norm(rgb_proj)
        return {
            "seq_features": seq,
            "rgb_features": rgb_proj,
            "motion_pooled": mot_pooled,
        }


class S2VTScratchModel(nn.Module):
    """Model 1 (Baseline): 100% From-Scratch S2VT (CNN + Causal Conv + 2-Layer LSTM + Silence Gate)."""

    def __init__(self, vocab_size: int, cfg: LVCConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.arch_name = "s2vt_scratch"
        self._initialization = "random"

        d = cfg.dim
        self.encoder = ScratchVisualBackbone(dim=d, use_motion_stem=False)
        self.causal_conv = nn.Conv1d(d, d, kernel_size=3, padding=0, groups=8)
        self.causal_norm = nn.LayerNorm(d)

        self.visual_lstm = nn.LSTMCell(d, d)
        self.language_lstm = nn.LSTMCell(d * 2, d)
        self.word_embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.dropout = nn.Dropout(cfg.dropout)
        self.caption_out = nn.Linear(d, vocab_size)

        # Event / Silence Gate + Coarse Span Regressor for unified streaming evaluation
        self.counter_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 2),  # 0 = SILENCE, 1 = ACTIVE EVENT
        )
        self.span_head = nn.Linear(d, 2)

    def _encode_sequence(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        vis = self.encoder(frames)
        x = vis["seq_features"]
        # Strictly causal 1D convolution (left pad = 2)
        conv_out = F.gelu(self.causal_conv(F.pad(x.transpose(1, 2), (2, 0)))).transpose(1, 2)
        seq = self.causal_norm(x + conv_out)

        b, t, d = seq.shape
        zero = seq.new_zeros((b, d))
        state1 = (zero, zero.clone())
        state2 = (zero.clone(), zero.clone())
        null_word = seq.new_zeros((b, d))

        for step_t in range(t):
            frame_feat = self.dropout(seq[:, step_t])
            state1 = self.visual_lstm(frame_feat, state1)
            state2 = self.language_lstm(torch.cat([state1[0], null_word], dim=-1), state2)

        pooled = seq.mean(dim=1)
        ctx = state2[0] + pooled
        count_logits = self.counter_head(torch.cat([ctx, seq.max(dim=1).values], dim=-1))
        spans = self.span_head(ctx).sigmoid().sort(dim=-1).values
        return {
            "state1": state1,
            "state2": state2,
            "cap_context": ctx.unsqueeze(1),  # (B, 1, D)
            "count_logits": count_logits,
            "spans": spans.unsqueeze(1),  # (B, 1, 2)
            "fg_logits": (count_logits[:, 1:2] - count_logits[:, 0:1]),  # (B, 1)
        }

    def caption_logits(self, cap_context: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute token logits for cap_context (M, D) and token_ids (M, L)."""
        m, seq_len = token_ids.shape
        d = cap_context.shape[-1]
        zero = cap_context.new_zeros((m, d))
        state1 = (cap_context, zero.clone())
        state2 = (cap_context, zero.clone())
        null_vis = cap_context.new_zeros((m, d))
        logits = []
        for t_idx in range(seq_len):
            tok = token_ids[:, t_idx]
            word = self.dropout(self.word_embed(tok))
            state1 = self.visual_lstm(null_vis, state1)
            state2 = self.language_lstm(torch.cat([state1[0], word], dim=-1), state2)
            step_h = state2[0] + (cap_context if t_idx == 0 else 0.0)
            logits.append(self.caption_out(self.dropout(step_h)))
        return torch.stack(logits, dim=1)

    def compute_loss(
        self,
        frames: torch.Tensor,
        targets: list[list[dict]],
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        enc = self._encode_sequence(frames)
        device = frames.device
        active_indices = [i for i, ev in enumerate(targets) if len(ev) > 0]
        count_targets = torch.tensor(
            [1 if len(ev) > 0 else 0 for ev in targets], device=device, dtype=torch.long
        )
        count_w = frames.new_tensor([1.25, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        if active_indices:
            act_t = torch.tensor(active_indices, device=device, dtype=torch.long)
            ctx_act = enc["cap_context"][act_t, 0]
            spans_act = enc["spans"][act_t, 0]
            gt_spans = frames.new_tensor(
                [[float(targets[i][0]["start"]), float(targets[i][0]["end"])] for i in active_indices],
                dtype=torch.float32,
            )
            gt_tok = torch.stack([targets[i][0]["tokens"] for i in active_indices], dim=0).to(device)
            loss_l1 = F.l1_loss(spans_act.float(), gt_spans)
            loss_giou = (1.0 - interval_giou(spans_act, gt_spans)).mean()

            cap_lg = self.caption_logits(ctx_act, gt_tok[:, :-1]).float()
            tgt_cap = gt_tok[:, 1:]
            ce_tok = F.cross_entropy(
                cap_lg.transpose(1, 2),
                tgt_cap,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt_cap.ne(0)
            loss_cap = (ce_tok.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()
            preds = cap_lg.argmax(dim=-1)
            correct_tok = int((preds.eq(tgt_cap) & non_pad).sum())
            total_tok = int(non_pad.sum())
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            correct_tok = 0
            total_tok = 0

        total = (
            self.cfg.lambda_cap * loss_cap
            + self.cfg.lambda_count * loss_count
            + 0.5 * loss_l1
            + 0.5 * loss_giou
        )
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "cls_loss": float(loss_count.detach()),
            "giou_loss": float(loss_giou.detach()),
            "count_loss": float(loss_count.detach()),
            "token_acc": correct_tok / max(1, total_tok),
        }

    @torch.no_grad()
    def predict_segments(
        self,
        frames: torch.Tensor,
        vocab,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict:
        del prev_memory, prev_weights
        self.eval()
        enc = self._encode_sequence(frames)
        b = frames.shape[0]
        ctx = enc["cap_context"][:, 0]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        pred_counts = enc["count_logits"].argmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"][:, 0].cpu().tolist()

        # Free greedy decode over full vocabulary
        d = ctx.shape[-1]
        zero = ctx.new_zeros((b, d))
        state1 = (ctx, zero.clone())
        state2 = (ctx, zero.clone())
        null_vis = ctx.new_zeros((b, d))
        token = torch.ones((b,), dtype=torch.long, device=frames.device)
        finished = torch.zeros((b,), dtype=torch.bool, device=frames.device)
        seq_tokens = [[] for _ in range(b)]
        nll_sums = torch.zeros((b,), dtype=torch.float32, device=frames.device)
        nll_counts = torch.zeros((b,), dtype=torch.float32, device=frames.device)

        for step_idx in range(self.cfg.max_words):
            word = self.word_embed(token)
            state1 = self.visual_lstm(null_vis, state1)
            state2 = self.language_lstm(torch.cat([state1[0], word], dim=-1), state2)
            step_h = state2[0] + (ctx if step_idx == 0 else 0.0)
            logits = self.caption_out(step_h).float()
            logits[:, :2] = -torch.inf
            if step_idx == 0:
                logits[:, 2] = -torch.inf
            log_probs = F.log_softmax(logits, dim=-1)
            next_tok = logits.argmax(dim=-1)
            tok_lp = log_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1)
            active = ~finished
            nll_sums = nll_sums - tok_lp * active.float()
            nll_counts = nll_counts + active.float()
            for i in range(b):
                if active[i]:
                    tid = int(next_tok[i])
                    if tid == 2:
                        finished[i] = True
                    else:
                        seq_tokens[i].append(tid)
            if bool(finished.all()):
                break
            token = next_tok

        captions = [vocab.decode(toks) for toks in seq_tokens]
        cap_confs = torch.exp(-(nll_sums / nll_counts.clamp_min(1.0))).cpu().tolist()

        results = []
        for i in range(b):
            sil_p = float(count_probs[i][0])
            act_p = float(count_probs[i][1])
            p_cnt = int(pred_counts[i])
            conf = act_p * float(cap_confs[i])
            if p_cnt > 0 and act_p >= 0.42 and captions[i].strip():
                cons = [
                    {
                        "start": float(spans_all[i][0]),
                        "end": float(spans_all[i][1]),
                        "caption": captions[i],
                        "confidence": conf,
                        "vote_count": 1,
                        "group_size": 1,
                    }
                ]
                top_cap = captions[i]
                top_conf = conf
            else:
                cons = []
                top_cap = "silence"
                top_conf = sil_p
            results.append(
                {
                    "predicted_count": p_cnt,
                    "silence_prob": sil_p,
                    "consolidated": cons,
                    "top_caption": top_cap,
                    "top_confidence": top_conf,
                    "raw_queries": cons,
                }
            )
        return {
            "results": results,
            "mem_tokens": None,
            "mem_weights": None,
            "fg_logits": enc["fg_logits"],
            "cap_context": enc["cap_context"],
        }


class TemporalAttentionScratchModel(nn.Module):
    """Model 2 (Intermediate): 100% From-Scratch Motion-RGB + Bahdanau Temporal Attention LSTM."""

    def __init__(self, vocab_size: int, cfg: LVCConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.arch_name = "temporal_attn_scratch"
        self._initialization = "random"

        d = cfg.dim
        self.encoder = ScratchVisualBackbone(
            dim=d, use_motion_stem=True, use_tsm=True, use_motion_roi=True, grid_size=4
        )
        self.temporal_gru = nn.GRU(d, d, batch_first=True)
        self.seq_norm = nn.LayerNorm(d)

        # Additive Bahdanau Temporal Attention over T frames
        self.attn_key = nn.Linear(d, d)
        self.attn_query = nn.Linear(d, d, bias=False)
        self.attn_energy = nn.Linear(d, 1, bias=False)

        self.init_h = nn.Linear(d, d)
        self.init_c = nn.Linear(d, d)
        self.word_embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.dropout = nn.Dropout(cfg.dropout)
        self.language_lstm = nn.LSTMCell(d * 2, d)
        self.fusion = nn.Linear(d * 3, d)
        self.caption_out = nn.Linear(d, vocab_size)

        self.counter_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 2),
        )
        self.span_head = nn.Linear(d, 2)

    def _encode_sequence(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        vis = self.encoder(frames)
        gru_out, _ = self.temporal_gru(vis["seq_features"])
        seq = self.seq_norm(vis["seq_features"] + gru_out)
        avg = seq.mean(dim=1)
        mot_avg = vis["motion_pooled"].mean(dim=1)
        count_logits = self.counter_head(torch.cat([avg, mot_avg], dim=-1))
        spans = self.span_head(avg).sigmoid().sort(dim=-1).values
        return {
            "seq": seq,
            "avg": avg,
            "cap_context": avg.unsqueeze(1),
            "count_logits": count_logits,
            "spans": spans.unsqueeze(1),
            "fg_logits": (count_logits[:, 1:2] - count_logits[:, 0:1]),
        }

    def _step_decode(
        self,
        token: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        seq_features: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        scores = self.attn_energy(
            torch.tanh(self.attn_key(seq_features) + self.attn_query(state[0]).unsqueeze(1))
        ).squeeze(-1)
        attn_weights = scores.softmax(dim=-1).unsqueeze(-1)
        context = (seq_features * attn_weights).sum(dim=1)
        word = self.dropout(self.word_embed(token))
        state = self.language_lstm(torch.cat([word, context], dim=-1), state)
        fused = torch.tanh(self.fusion(torch.cat([state[0], context, word], dim=-1))) + context
        return self.caption_out(self.dropout(fused)), state

    def caption_logits(self, cap_context: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute token logits from (M, D) context or (M, T, D) sequence."""
        seq = cap_context.unsqueeze(1) if cap_context.dim() == 2 else cap_context
        avg = seq.mean(dim=1)
        state = (torch.tanh(self.init_h(avg)), torch.tanh(self.init_c(avg)))
        logits = []
        for t_idx in range(token_ids.shape[1]):
            step_lg, state = self._step_decode(token_ids[:, t_idx], state, seq)
            logits.append(step_lg)
        return torch.stack(logits, dim=1)

    def compute_loss(
        self,
        frames: torch.Tensor,
        targets: list[list[dict]],
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        enc = self._encode_sequence(frames)
        device = frames.device
        active_indices = [i for i, ev in enumerate(targets) if len(ev) > 0]
        count_targets = torch.tensor(
            [1 if len(ev) > 0 else 0 for ev in targets], device=device, dtype=torch.long
        )
        count_w = frames.new_tensor([1.25, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        if active_indices:
            act_t = torch.tensor(active_indices, device=device, dtype=torch.long)
            seq_act = enc["seq"][act_t]
            spans_act = enc["spans"][act_t, 0]
            gt_spans = frames.new_tensor(
                [[float(targets[i][0]["start"]), float(targets[i][0]["end"])] for i in active_indices],
                dtype=torch.float32,
            )
            gt_tok = torch.stack([targets[i][0]["tokens"] for i in active_indices], dim=0).to(device)
            loss_l1 = F.l1_loss(spans_act.float(), gt_spans)
            loss_giou = (1.0 - interval_giou(spans_act, gt_spans)).mean()

            cap_lg = self.caption_logits(seq_act, gt_tok[:, :-1]).float()
            tgt_cap = gt_tok[:, 1:]
            ce_tok = F.cross_entropy(
                cap_lg.transpose(1, 2),
                tgt_cap,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt_cap.ne(0)
            loss_cap = (ce_tok.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()
            preds = cap_lg.argmax(dim=-1)
            correct_tok = int((preds.eq(tgt_cap) & non_pad).sum())
            total_tok = int(non_pad.sum())
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            correct_tok = 0
            total_tok = 0

        total = (
            self.cfg.lambda_cap * loss_cap
            + self.cfg.lambda_count * loss_count
            + 0.5 * loss_l1
            + 0.5 * loss_giou
        )
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "cls_loss": float(loss_count.detach()),
            "giou_loss": float(loss_giou.detach()),
            "count_loss": float(loss_count.detach()),
            "token_acc": correct_tok / max(1, total_tok),
        }

    @torch.no_grad()
    def predict_segments(
        self,
        frames: torch.Tensor,
        vocab,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict:
        del prev_memory, prev_weights
        self.eval()
        enc = self._encode_sequence(frames)
        b = frames.shape[0]
        seq = enc["seq"]
        avg = enc["avg"]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        pred_counts = enc["count_logits"].argmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"][:, 0].cpu().tolist()

        state = (torch.tanh(self.init_h(avg)), torch.tanh(self.init_c(avg)))
        token = torch.ones((b,), dtype=torch.long, device=frames.device)
        finished = torch.zeros((b,), dtype=torch.bool, device=frames.device)
        seq_tokens = [[] for _ in range(b)]
        nll_sums = torch.zeros((b,), dtype=torch.float32, device=frames.device)
        nll_counts = torch.zeros((b,), dtype=torch.float32, device=frames.device)

        for step_idx in range(self.cfg.max_words):
            logits, state = self._step_decode(token, state, seq)
            logits = logits.float()
            logits[:, :2] = -torch.inf
            if step_idx == 0:
                logits[:, 2] = -torch.inf
            log_probs = F.log_softmax(logits, dim=-1)
            next_tok = logits.argmax(dim=-1)
            tok_lp = log_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1)
            active = ~finished
            nll_sums = nll_sums - tok_lp * active.float()
            nll_counts = nll_counts + active.float()
            for i in range(b):
                if active[i]:
                    tid = int(next_tok[i])
                    if tid == 2:
                        finished[i] = True
                    else:
                        seq_tokens[i].append(tid)
            if bool(finished.all()):
                break
            token = next_tok

        captions = [vocab.decode(toks) for toks in seq_tokens]
        cap_confs = torch.exp(-(nll_sums / nll_counts.clamp_min(1.0))).cpu().tolist()

        results = []
        for i in range(b):
            sil_p = float(count_probs[i][0])
            act_p = float(count_probs[i][1])
            p_cnt = int(pred_counts[i])
            conf = act_p * float(cap_confs[i])
            if p_cnt > 0 and act_p >= 0.42 and captions[i].strip():
                cons = [
                    {
                        "start": float(spans_all[i][0]),
                        "end": float(spans_all[i][1]),
                        "caption": captions[i],
                        "confidence": conf,
                        "vote_count": 1,
                        "group_size": 1,
                    }
                ]
                top_cap = captions[i]
                top_conf = conf
            else:
                cons = []
                top_cap = "silence"
                top_conf = sil_p
            results.append(
                {
                    "predicted_count": p_cnt,
                    "silence_prob": sil_p,
                    "consolidated": cons,
                    "top_caption": top_cap,
                    "top_confidence": top_conf,
                    "raw_queries": cons,
                }
            )
        return {
            "results": results,
            "mem_tokens": None,
            "mem_weights": None,
            "fg_logits": enc["fg_logits"],
            "cap_context": enc["cap_context"],
        }


def build_pbl6_scratch_model(
    arch_name: str,
    vocab_size: int,
    cfg: LVCConfig,
    seed: int = 17,
) -> nn.Module:
    """Deterministic factory for the 3 PBL6 100% From-Scratch models."""
    if arch_name not in PBL6_MODEL_NAMES:
        raise ValueError(f"Unknown PBL6 scratch model {arch_name}; expected one of {PBL6_MODEL_NAMES}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arch_name == "s2vt_scratch":
            model = S2VTScratchModel(vocab_size=vocab_size, cfg=cfg)
        elif arch_name == "temporal_attn_scratch":
            model = TemporalAttentionScratchModel(vocab_size=vocab_size, cfg=cfg)
        else:
            model = build_online_lvc(
                vocab_size=vocab_size, cfg=cfg, backbone_mode="scratch", seed=seed
            )
            model.arch_name = "online_lvc_scratch"
    model.requires_grad_(True)
    assert getattr(model, "_initialization", None) == "random"
    return model
