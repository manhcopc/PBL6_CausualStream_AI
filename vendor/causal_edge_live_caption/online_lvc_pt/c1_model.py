"""C1: self-trained causal temporal encoder + caption decoder over frozen CLIP frame features.

Input per emission: the frames visible at emission time e (window of W seconds, all with pts <= e), each with
its age (e - time) and the elapsed time e. Self-attention inside the window is unrestricted because every frame
in it is already in the past; causality is guaranteed by the window construction (`c1_data.window_features`).

E5 (`prefix_len > 0`): the previous caption is embedded (shared token table + its own positions) and appended to
the visual memory as extra cross-attention keys. It is never mixed into the visual encoder, so the grounding margin
can pair the own prefix with another window's visual memory. An all-padding prefix is masked out, which makes a
dropped prefix exactly the model without prefix.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

PAD_ID = 0
NEVER_GENERATE = (0, 1, 3)  # <pad>, <bos>, <unk>: tied output head, never valid next tokens


@dataclass
class C1Config:
    feat_dim: int = 1024
    d_model: int = 512
    n_heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    dropout: float = 0.1
    vocab_size: int = 3072
    max_len: int = 40
    prefix_len: int = 0  # E5: tokens of the previous caption visible to the decoder (0 = C1, no prefix)

    def to_dict(self) -> dict:
        return asdict(self)


def sinusoid(values: torch.Tensor, dim: int, scale: float = 1.0) -> torch.Tensor:
    """Sinusoidal embedding of real-valued `values` (any shape) -> [..., dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=values.device, dtype=torch.float32) / half)
    ang = values.float().unsqueeze(-1) * scale * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class C1Captioner(nn.Module):
    def __init__(self, cfg: C1Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.in_proj = nn.Sequential(nn.LayerNorm(cfg.feat_dim), nn.Linear(cfg.feat_dim, d))
        self.time_proj = nn.Linear(2 * d, d)
        enc_layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, cfg.enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        dec_layer = nn.TransformerDecoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.dec_layers)
        self.dec_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, std=d ** -0.5)
        if cfg.prefix_len > 0:
            self.prefix_pos = nn.Embedding(cfg.prefix_len, d)
            self.prefix_norm = nn.LayerNorm(d)

    def encode(self, feats: torch.Tensor, ages: torch.Tensor, mask: torch.Tensor, elapsed: torch.Tensor
               ) -> torch.Tensor:
        """feats [B, L, F], ages [B, L] s, mask [B, L] True = real frame, elapsed [B] s -> memory [B, L, d]."""
        d = self.cfg.d_model
        t = torch.cat([sinusoid(ages, d, scale=1.0),
                       sinusoid(elapsed.unsqueeze(1).expand_as(ages), d, scale=0.05)], dim=-1)
        x = self.in_proj(feats) + self.time_proj(t)
        return self.enc_norm(self.encoder(x, src_key_padding_mask=~mask))

    def attach_prefix(self, memory: torch.Tensor, mem_mask: torch.Tensor, prefix: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the previous-caption tokens `prefix` [B, P] (PAD = absent) to memory [B, L, d] / mask [B, L]."""
        if self.cfg.prefix_len <= 0:
            raise ValueError("model was built without a prefix (prefix_len = 0)")
        prefix = prefix[:, :self.cfg.prefix_len]
        pos = torch.arange(prefix.shape[1], device=prefix.device)
        emb = self.prefix_norm(self.tok_emb(prefix) + self.prefix_pos(pos)).to(memory.dtype)
        return torch.cat([memory, emb], dim=1), torch.cat([mem_mask, prefix != PAD_ID], dim=1)

    def logits(self, tokens_in: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        n = tokens_in.shape[1]
        pos = torch.arange(n, device=tokens_in.device)
        x = self.tok_emb(tokens_in) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens_in.device), diagonal=1)
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens_in == PAD_ID,
                         memory_key_padding_mask=~mem_mask)
        return self.lm_head(self.dec_norm(h))

    def token_nll(self, tokens: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor,
                  tokens_in: torch.Tensor | None = None, label_smoothing: float = 0.0) -> torch.Tensor:
        """Per-token NLL [B, T-1] of tokens[:, 1:] (0 at padding). `tokens_in` overrides the decoder input."""
        inp = tokens[:, :-1] if tokens_in is None else tokens_in[:, :-1]
        logits = self.logits(inp, memory, mem_mask).float()
        tgt = tokens[:, 1:]
        nll = nn.functional.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=PAD_ID, reduction="none",
                                          label_smoothing=label_smoothing)
        return nll * (tgt != PAD_ID)

    def sequence_nll(self, tokens: torch.Tensor, memory: torch.Tensor, mem_mask: torch.Tensor,
                     tokens_in: torch.Tensor | None = None) -> torch.Tensor:
        """Length-normalised NLL per sequence [B]."""
        nll = self.token_nll(tokens, memory, mem_mask, tokens_in)
        return nll.sum(1) / (tokens[:, 1:] != PAD_ID).sum(1).clamp(min=1)

    @staticmethod
    def pooled(memory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(memory.dtype)
        return (memory * m).sum(1) / m.sum(1).clamp(min=1.0)

    @torch.no_grad()
    def generate(self, memory: torch.Tensor, mem_mask: torch.Tensor, bos_id: int, eos_id: int,
                 max_len: int | None = None) -> torch.Tensor:
        """Greedy decoding -> [B, <= max_len] token ids starting with BOS."""
        max_len = max_len or self.cfg.max_len
        out = torch.full((memory.shape[0], 1), bos_id, dtype=torch.long, device=memory.device)
        done = torch.zeros(memory.shape[0], dtype=torch.bool, device=memory.device)
        for _ in range(max_len - 1):
            step_logits = self.logits(out, memory, mem_mask)[:, -1].float()
            step_logits[:, list(NEVER_GENERATE)] = float("-inf")
            nxt = step_logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
            out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
            done |= nxt == eos_id
            if bool(done.all()):
                break
        return out
