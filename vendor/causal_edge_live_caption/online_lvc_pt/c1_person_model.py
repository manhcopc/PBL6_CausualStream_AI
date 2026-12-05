"""Stage 2 N4 / Stage 3: Open-vocabulary strictly causal per-person captioner (`C1-Person`).

Distilled from offline 8B VLM silver captions (filtered by physical & privacy consensus) onto frozen
CLIP ViT-L/14 dual crops (`tight 13%` + `context 2.5x`), shift-invariant box trajectory, and nearby
D-FINE-M COCO surveillance objects. Zero VLM on live path; zero pretrained weights loaded here.

Strict causality (AGENTS.md §3b.3):
  - Visual encoder uses `CausalEncoderBlock(..., is_causal=True)` over `tight_cls + diff + ctx_cls + traj`.
  - Caption decoder uses strictly causal triangular mask and exposes `.logits(tok_in, memory, mem_mask)`
    for direct compatibility with E8 constrained beam search (`beam=3, train_vocab, no_repeat=3`).
  - Auxiliary `clarity_head` (`high / medium / unclear`) enables calibrated `"activity unclear"` abstention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_model import NEVER_GENERATE, PAD_ID
from online_lvc_pt.infra.detector_dfine import COCO_SURVEILLANCE_OBJECTS
from online_lvc_pt.r1_model import (
    TRAJ_FEAT_DIM,
    camera_invariant_trajectory,
    causal_frame_diff,
)
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

COCO_OBJ_LIST: tuple[str, ...] = tuple(v[0] for _, v in sorted(COCO_SURVEILLANCE_OBJECTS.items()))
COCO_OBJ_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(COCO_OBJ_LIST)}
CLARITY_LABELS: tuple[str, ...] = ("high", "medium", "unclear")
CLARITY_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLARITY_LABELS)}


def encode_coco_nearby_multihot(coco_labels: list[str]) -> np.ndarray:
    """Encode list of nearby COCO object label strings -> `[15]` float32 multi-hot vector."""
    v = np.zeros((len(COCO_OBJ_LIST),), dtype=np.float32)
    for lbl in coco_labels:
        idx = COCO_OBJ_TO_IDX.get(lbl)
        if idx is not None:
            v[idx] = 1.0
    return v


@dataclass(frozen=True)
class C1PersonConfig:
    vocab_size: int = 2048
    clip_dim: int = 1024
    traj_dim: int = TRAJ_FEAT_DIM
    coco_dim: int = len(COCO_OBJ_LIST)
    d_model: int = 384
    n_heads: int = 6
    enc_layers: int = 3
    dec_layers: int = 4
    dropout: float = 0.2
    max_len: int = 36

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class C1PersonCaptioner(nn.Module):
    """Strictly causal multimodal encoder + autoregressive BPE decoder for open-vocabulary per-person captioning."""

    def __init__(self, cfg: C1PersonConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Fuse tight person crop + causal frame diff + 2.5x local context crop + shift-invariant trajectory
        vis_in = cfg.clip_dim * 3 + cfg.traj_dim
        self.vis_norm = nn.LayerNorm(vis_in)
        self.vis_proj = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(vis_in, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.enc_blocks = nn.ModuleList(
            CausalEncoderBlock(dim=d, num_heads=cfg.n_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=32)
            for _ in range(cfg.enc_layers)
        )
        self.enc_norm = RMSNorm(d)

        # Nearby COCO object context token appended to visual memory for decoder cross-attention
        self.coco_proj = nn.Sequential(
            nn.Linear(cfg.coco_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
            RMSNorm(d),
        )
        self.clarity_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, len(CLARITY_LABELS)),
        )

        # Autoregressive BPE caption decoder (compatible with `online_lvc_pt.c1_decoding.decode_beam`)
        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        dec_layer = nn.TransformerDecoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.dec_layers)
        self.dec_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, std=d ** -0.5)

    def encode_person(
        self,
        tight_cls: torch.Tensor,
        ctx_cls: torch.Tensor,
        traj: torch.Tensor,
        coco_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal person encoding -> `(memory [B, L+1, D], mem_mask [B, L+1], clarity_logits [B, 3])`."""
        tr_inv = camera_invariant_trajectory(traj)
        vis_in = torch.cat([tight_cls, causal_frame_diff(tight_cls), ctx_cls, tr_inv], dim=-1)
        h = self.vis_proj(self.vis_norm(vis_in))
        for blk in self.enc_blocks:
            h = blk(h, is_causal=True)
        h = self.enc_norm(h)
        clarity_logits = self.clarity_head(h[:, -1])
        coco_tok = self.coco_proj(coco_vec).unsqueeze(1)  # [B, 1, D]
        memory = torch.cat([h, coco_tok], dim=1)
        mem_mask = torch.ones((memory.shape[0], memory.shape[1]), dtype=torch.bool, device=memory.device)
        return memory, mem_mask, clarity_logits

    def logits(self, tokens_in: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        """Strictly causal next-token logits `[B, T, V]` (same signature as `C1Captioner.logits` for E8 beam)."""
        n = tokens_in.shape[1]
        pos = torch.arange(n, device=tokens_in.device)
        x = self.tok_emb(tokens_in) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens_in.device), diagonal=1)
        h = self.decoder(
            x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens_in == PAD_ID,
            memory_key_padding_mask=~mem_mask,
        )
        return self.lm_head(self.dec_norm(h))

    def sequence_nll(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        mem_mask: torch.Tensor,
        tokens_in: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Length-normalized per-sequence NLL `[B]` (used for CE + visual grounding margin loss)."""
        inp = tokens[:, :-1] if tokens_in is None else tokens_in[:, :-1]
        lg = self.logits(inp, memory, mem_mask).float()
        tgt = tokens[:, 1:]
        nll = nn.functional.cross_entropy(
            lg.transpose(1, 2), tgt, ignore_index=PAD_ID, reduction="none", label_smoothing=label_smoothing,
        )
        mask = tgt != PAD_ID
        return (nll * mask).sum(1) / mask.sum(1).clamp(min=1)

    @torch.no_grad()
    def generate_greedy(
        self, memory: torch.Tensor, mem_mask: torch.Tensor, bos_id: int, eos_id: int, max_len: int | None = None
    ) -> torch.Tensor:
        limit = max_len or self.cfg.max_len
        out = torch.full((memory.shape[0], 1), bos_id, dtype=torch.long, device=memory.device)
        done = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
        for _ in range(limit - 1):
            lg = self.logits(out, memory, mem_mask)[:, -1].float()
            lg[:, list(NEVER_GENERATE)] = float("-inf")
            nxt = lg.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
            out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == eos_id)
            if bool(done.all()):
                break
        return out
