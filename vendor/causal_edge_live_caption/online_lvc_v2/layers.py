"""100% Pure-PyTorch Neural Primitives for OnlineLVC-V2-PureScratch.

Strict AST whitelist: ONLY Python stdlib + `torch` / `torch.nn` / `torch.nn.functional`.
ZERO `torchvision.models`, ZERO `nn.Transformer*`, ZERO `nn.MultiheadAttention`, ZERO `scipy`.
Every temporal operation enforces strict mathematical causality (past-only left padding,
per-frame normalization, causal attention masks).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _GradientReversalFn(torch.autograd.Function):
    """Pure-PyTorch Gradient Reversal Layer (Ganin & Lempitsky) for camera-background invariance."""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)  # type: ignore[attr-defined]
        return x.view_as(x)

    @staticmethod
    def backward(ctx: object, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -float(ctx.lambd) * grad_output, None  # type: ignore[attr-defined]


def grad_reverse(x: torch.Tensor, lambd: float = 0.4) -> torch.Tensor:
    """Identity in forward pass; multiplies gradient by `-lambd` in backward pass."""
    return _GradientReversalFn.apply(x, float(lambd))  # type: ignore[return-value]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (pure primitives)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), self.weight.to(dtype=x.dtype), self.eps)


class RotaryEmbedding(nn.Module):
    """1D Rotary Position Embedding (RoPE) cached up to `max_seq_len`."""

    def __init__(self, head_dim: int, max_seq_len: int = 256, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (L, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (L, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        if need > self.cos_cached.shape[0]:
            self._build_cache(max(need, self.cos_cached.shape[0] * 2))
        return self.cos_cached[offset:need], self.sin_cached[offset:need]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to `q, k` of shape `(B, H, L, Dh)` with `cos, sin` of shape `(L, Dh)`."""
    cos_b = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    sin_b = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward block: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        if hidden_dim is None:
            raw = round((8.0 / 3.0) * dim)
            hidden_dim = ((raw + 63) // 64) * 64
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class PureMultiHeadAttention(nn.Module):
    """Self-coded Multi-Head Attention backed directly by `F.scaled_dot_product_attention`.

    Supports Self-Attention, Cross-Attention, RoPE, causal masking, key padding masks,
    and optional autoregressive KV-cache.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        dropout: float = 0.1,
        use_rope: bool = False,
        max_seq_len: int = 256,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = float(dropout)
        self.use_rope = bool(use_rope)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len) if use_rope else None

    def precompute_kv(self, kv_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project static cross-attention `(K, V)` once before autoregressive token loop."""
        b, lk, _ = kv_in.shape
        k = self.k_proj(kv_in).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        is_causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        return_kv: bool = False,
        lookahead_steps: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        is_self = (kv_in is None) and (cross_kv is None)
        b, lq, _ = q_in.shape

        q = self.q_proj(q_in).view(b, lq, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, Lq, Dh)
        if cross_kv is not None:
            k, v = cross_kv
        else:
            src = q_in if kv_in is None else kv_in
            lk = src.shape[1]
            k = self.k_proj(src).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(src).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None and is_self:
            cos, sin = self.rope.get_cos_sin(lq, offset=pos_offset)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None and is_self:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        new_cache = (k, v)
        total_k = k.shape[2]

        la = max(0, int(lookahead_steps))
        attn_mask: torch.Tensor | None = None
        use_native_causal = bool(
            is_causal and la == 0 and key_padding_mask is None and kv_cache is None and lq == total_k
        )
        if not use_native_causal:
            if is_causal and lq > 1:
                # Strict causal mask (la == 0) or tau-lookahead band mask (la > 0)
                q_pos = torch.arange(pos_offset, pos_offset + lq, device=q.device).unsqueeze(1)
                k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
                causal_disallow = k_pos > (q_pos + la)  # (Lq, Lk)
                attn_mask = torch.zeros((1, 1, lq, total_k), device=q.device, dtype=q.dtype)
                attn_mask = attn_mask.masked_fill(causal_disallow.unsqueeze(0).unsqueeze(0), float("-inf"))
            if key_padding_mask is not None:
                # key_padding_mask: (B, Lk) True where padded/ignored
                kpm = key_padding_mask.view(b, 1, 1, total_k)
                if attn_mask is None:
                    attn_mask = torch.zeros((b, 1, lq, total_k), device=q.device, dtype=q.dtype)
                else:
                    attn_mask = attn_mask.expand(b, 1, lq, total_k).clone()
                attn_mask = attn_mask.masked_fill(kpm, float("-inf"))

        dp = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=use_native_causal
        )
        out = out.transpose(1, 2).contiguous().view(b, lq, self.dim)
        out = self.o_proj(out)
        if return_kv:
            return out, new_cache
        return out


class CausalEncoderBlock(nn.Module):
    """Pre-RMSNorm Causal Self-Attention + SwiGLU block (0 nn.Transformer)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        dropout: float = 0.1,
        use_rope: bool = True,
        max_seq_len: int = 256,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = PureMultiHeadAttention(
            dim=dim, num_heads=num_heads, dropout=dropout, use_rope=use_rope, max_seq_len=max_seq_len
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim=dim, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        key_padding_mask: torch.Tensor | None = None,
        lookahead_steps: int = 0,
    ) -> torch.Tensor:
        h = self.attn(
            self.norm1(x),
            is_causal=is_causal,
            key_padding_mask=key_padding_mask,
            lookahead_steps=lookahead_steps,
        )
        x = x + self.drop1(h)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class CrossAttnDecoderBlock(nn.Module):
    """Pre-RMSNorm Causal Self-Attn + Cross-Attn + SwiGLU decoder layer."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        dropout: float = 0.1,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.self_attn = PureMultiHeadAttention(
            dim=dim, num_heads=num_heads, dropout=dropout, use_rope=True, max_seq_len=max_seq_len
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = RMSNorm(dim)
        self.cross_attn = PureMultiHeadAttention(
            dim=dim, num_heads=num_heads, dropout=dropout, use_rope=False
        )
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = RMSNorm(dim)
        self.ffn = SwiGLU(dim=dim, dropout=dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        sa_out = self.self_attn(
            self.norm1(x),
            is_causal=True,
            kv_cache=kv_cache,
            pos_offset=pos_offset,
            return_kv=return_kv,
        )
        if return_kv:
            h1, new_cache = sa_out
        else:
            h1 = sa_out
            new_cache = None
        x = x + self.drop1(h1)

        h2 = self.cross_attn(
            self.norm2(x),
            kv_in=memory,
            cross_kv=cross_kv,
            is_causal=False,
            key_padding_mask=memory_key_padding_mask,
        )
        x = x + self.drop2(h2)
        x = x + self.drop3(self.ffn(self.norm3(x)))
        if return_kv:
            assert new_cache is not None
            return x, new_cache
        return x


class PerFrameGroupNorm(nn.Module):
    """Strictly causal GroupNorm applied independently per frame `(B*T, C, H, W)`.

    Prevents temporal leakage across `T` that standard 5D `nn.GroupNorm` would introduce.
    """

    def __init__(self, num_channels: int, max_groups: int = 8):
        super().__init__()
        g = min(max_groups, num_channels)
        while g > 1 and (num_channels % g) != 0:
            g -= 1
        self.gn = nn.GroupNorm(g, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        b, c, t, h, w = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        y = self.gn(y)
        return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class CausalConv2Plus1D(nn.Module):
    """Factorized Spatial (1x3x3) + Strictly Causal Temporal (k_t x 1 x 1) convolution.

    Left-only temporal padding `pad_t = k_t - 1` guarantees step `t` only depends on `[t-k_t+1 .. t]`.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k_t: int = 3,
        stride_s: int = 1,
    ):
        super().__init__()
        self.k_t = int(k_t)
        self.spatial = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=(1, 3, 3),
            stride=(1, stride_s, stride_s),
            padding=(0, 1, 1),
            bias=False,
        )
        self.norm_s = PerFrameGroupNorm(out_ch)
        self.temporal = nn.Conv3d(
            out_ch,
            out_ch,
            kernel_size=(self.k_t, 1, 1),
            stride=(1, 1, 1),
            padding=(0, 0, 0),
            bias=False,
        )
        self.norm_t = PerFrameGroupNorm(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        h = F.silu(self.norm_s(self.spatial(x)))
        if self.k_t > 1:
            # F.pad order for 5D (B, C, T, H, W): (W_l, W_r, H_l, H_r, T_left, T_right)
            h = F.pad(h, (0, 0, 0, 0, self.k_t - 1, 0))
        return self.norm_t(self.temporal(h))


class CausalSEBlock(nn.Module):
    """Per-frame Squeeze-and-Excitation (pools over H,W ONLY — strictly zero temporal leakage)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Conv3d(channels, mid, kernel_size=1, bias=True)
        self.fc2 = nn.Conv3d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W) -> squeeze spatially to (B, C, T, 1, 1)
        s = x.mean(dim=(-2, -1), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * w


class CausalResidual2Plus1DBlock(nn.Module):
    """Residual Causal 2+1D block with per-frame GroupNorm and Causal SE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride_s: int = 1,
        k_t: int = 3,
        use_se: bool = True,
    ):
        super().__init__()
        self.conv1 = CausalConv2Plus1D(in_ch, out_ch, k_t=k_t, stride_s=stride_s)
        self.conv2_spatial = nn.Conv3d(
            out_ch, out_ch, kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1), bias=False
        )
        self.norm2 = PerFrameGroupNorm(out_ch)
        self.se = CausalSEBlock(out_ch) if use_se else nn.Identity()

        if stride_s != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=(1, stride_s, stride_s), bias=False),
                PerFrameGroupNorm(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.conv1(x))
        h = self.norm2(self.conv2_spatial(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x))


def sinusoidal_encoding_1d(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(dim)))
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe.to(dtype=dtype)


def sinusoidal_encoding_2d(grid_h: int, grid_w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """2D sinusoidal positional embedding `(grid_h * grid_w, dim)`."""
    half = dim // 2
    pe_y = sinusoidal_encoding_1d(grid_h, half, device, dtype)  # (Gh, D/2)
    pe_x = sinusoidal_encoding_1d(grid_w, dim - half, device, dtype)  # (Gw, D/2)
    yy = pe_y.unsqueeze(1).expand(grid_h, grid_w, half)
    xx = pe_x.unsqueeze(0).expand(grid_h, grid_w, dim - half)
    return torch.cat([yy, xx], dim=-1).reshape(grid_h * grid_w, dim)


def weighted_cluster_pure(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    capacity: int = 16,
    iterations: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable weighted cosine k-means token memory compression (pure PyTorch)."""
    n, _ = tokens.shape
    if n <= capacity:
        return tokens, weights

    # Deterministic spread-out seed initialization across the token sequence
    idx = torch.linspace(0, n - 1, steps=capacity, device=tokens.device).round().long()
    centers = tokens[idx]
    w_f = weights.float().clamp_min(1e-4)

    for _ in range(iterations):
        sim = torch.matmul(F.normalize(tokens.float(), dim=-1), F.normalize(centers.float(), dim=-1).t())
        assign = torch.softmax(sim * 10.0, dim=-1)  # (N, K)
        weighted_assign = assign * w_f.unsqueeze(-1)  # (N, K)
        new_w = weighted_assign.sum(dim=0).clamp_min(1e-4)  # (K,)
        centers = torch.matmul(weighted_assign.t(), tokens.float()) / new_w.unsqueeze(-1)
        centers = centers.to(tokens.dtype)

    return centers, new_w.to(weights.dtype)


def interval_giou_pure(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1D temporal interval generalized IoU for `[start, end]` in `[0, 1]`."""
    p0 = torch.minimum(pred[..., 0], pred[..., 1])
    p1 = torch.maximum(pred[..., 0], pred[..., 1])
    t0 = torch.minimum(target[..., 0], target[..., 1])
    t1 = torch.maximum(target[..., 0], target[..., 1])

    inter = (torch.minimum(p1, t1) - torch.maximum(p0, t0)).clamp_min(0.0)
    len_p = (p1 - p0).clamp_min(1e-5)
    len_t = (t1 - t0).clamp_min(1e-5)
    union = (len_p + len_t - inter).clamp_min(1e-5)
    iou = inter / union

    c0 = torch.minimum(p0, t0)
    c1 = torch.maximum(p1, t1)
    enclose = (c1 - c0).clamp_min(1e-5)
    return iou - (enclose - union) / enclose


def sigmoid_focal_loss_pure(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.72,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    prob = torch.sigmoid(logits_f)
    p_t = prob * targets_f + (1.0 - prob) * (1.0 - targets_f)
    alpha_t = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
    return alpha_t * ((1.0 - p_t).clamp_min(1e-5) ** gamma) * bce


def compute_symmetric_infonce_pure(
    vis_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    hard_negatives: torch.Tensor | None = None,
    hard_negative_weight: float = 3.5,
    same_caption_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deduped Symmetric Visual-Text InfoNCE with hard-negative log-bias (FM-01/FM-03 guarded)."""
    n = vis_emb.shape[0]
    if n < 2:
        return vis_emb.new_tensor(0.0, dtype=torch.float32)

    v = F.normalize(vis_emb.float(), dim=-1)
    t = F.normalize(txt_emb.float(), dim=-1)
    scale = logit_scale.float().clamp(0.0, math.log(50.0)).exp()
    logits = scale * torch.matmul(v, t.t())  # (N, N)

    eye = torch.eye(n, device=vis_emb.device, dtype=torch.bool)
    if same_caption_mask is not None:
        # Exclude duplicate captions off the diagonal so identical actions aren't punished (FM-03)
        dup_off_diag = same_caption_mask & (~eye)
        logits = logits.masked_fill(dup_off_diag, -1e4)

    if hard_negatives is not None:
        w = float(hard_negative_weight)
        if w <= 1.0:
            raise ValueError(f"hard_negative_weight must be > 1.0 when hard_negatives is active (FM-01), got {w}")
        hn = hard_negatives & (~eye)
        if same_caption_mask is not None:
            hn = hn & (~same_caption_mask)
        logits = logits + hn.float() * math.log(w)

    labels = torch.arange(n, device=vis_emb.device, dtype=torch.long)
    loss_v2t = F.cross_entropy(logits, labels)
    loss_t2v = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_v2t + loss_t2v)
