"""OnlineLVC-V2-PureScratch: Complete 100% Pure-PyTorch Online Captioning & Chaptering Model.

Drop-in API compatible with `OnlineLVCChapterScratch` & `pbl6_ai_package/ai_engine.py`, built
entirely from self-coded primitives (`Causal2Plus1DVideoBackbone`, `DualPathSpatialRouter`,
`RMSNorm + RoPE + SwiGLU` Encoder/Boundary/Decoder, `PureBPE` 3,072 weight-tied head,
Disentangled `Verb-64` + `Object-96` + `Visual BoW-512` heads, and Reversed-Frame Grounding).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import (
    Causal2Plus1DVideoBackbone,
    CausalLocalCorrelation2d,
    CausalMotionZoomEncoder,
    DualPathSpatialRouter,
    compute_causal_motion_maps,
    detect_blank_sensor_frames,
    extract_causal_motion_zoom,
    locate_multipeak_roi_boxes,
)
from .layers import (
    CausalEncoderBlock,
    CrossAttnDecoderBlock,
    RMSNorm,
    compute_symmetric_infonce_pure,
    grad_reverse,
    interval_giou_pure,
    sigmoid_focal_loss_pure,
    sinusoidal_encoding_1d,
    weighted_cluster_pure,
)
from .semantics import (
    CORE_OBJECTS,
    CORE_VERBS,
    build_bpe_grounding_tables,
    build_grounded_english_fallback,
    clean_english_caption,
    verify_caption_grounding,
)

V2_MODEL_NAMES = ("online_lvc_v2_purescratch",)


def _has_repeated_ngram(tokens: list[int], n: int = 3) -> bool:
    if len(tokens) < n:
        return False
    tail = tuple(tokens[-n:])
    for i in range(len(tokens) - n):
        if tuple(tokens[i : i + n]) == tail:
            return True
    return False


@dataclass
class OnlineLVCV2Config:
    """Serializable configuration for `OnlineLVCV2PureScratch` (~24.6M params at default dim=384)."""

    architecture: str = "online_lvc_v2_purescratch"
    vocab_size: int = 3072
    dim: int = 384
    base_ch: int = 48
    num_heads: int = 6
    enc_layers: int = 2
    stream_layers: int = 2
    dec_layers: int = 4
    dropout: float = 0.15
    max_words: int = 48
    memory_capacity: int = 16
    bow_size: int = 512
    num_verbs: int = len(CORE_VERBS)
    num_objects: int = len(CORE_OBJECTS)
    contrast_dim: int = 256
    seed: int = 17

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OnlineLVCV2Config:
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in valid})


class OnlineTokenMemoryPure(nn.Module):
    """Streaming token memory using differentiable cosine `weighted_cluster_pure`."""

    def __init__(self, capacity: int = 16):
        super().__init__()
        self.capacity = int(capacity)

    def update(
        self,
        new_tokens: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = new_tokens.shape
        new_w = torch.ones((b, n), device=new_tokens.device, dtype=torch.float32)
        if prev_tokens is not None and prev_weights is not None:
            merged_t = torch.cat([prev_tokens.to(new_tokens.dtype), new_tokens], dim=1)
            merged_w = torch.cat([prev_weights.float() * 0.88, new_w], dim=1)
        else:
            merged_t = new_tokens
            merged_w = new_w

        out_t: list[torch.Tensor] = []
        out_w: list[torch.Tensor] = []
        for bi in range(b):
            ct, cw = weighted_cluster_pure(merged_t[bi], merged_w[bi], capacity=self.capacity, iterations=2)
            if ct.shape[0] < self.capacity:
                pad_n = self.capacity - ct.shape[0]
                ct = torch.cat([ct, ct.new_zeros((pad_n, ct.shape[-1]))], dim=0)
                cw = torch.cat([cw, cw.new_zeros((pad_n,))], dim=0)
            out_t.append(ct)
            out_w.append(cw)
        return torch.stack(out_t, dim=0), torch.stack(out_w, dim=0)


class CausalStreamBoundaryModuleV2(nn.Module):
    """Strictly causal stream boundary detector predicting `[p_active, p_start, p_end, p_shift]`."""

    def __init__(
        self,
        dim: int = 384,
        num_heads: int = 6,
        num_layers: int = 2,
        dropout: float = 0.15,
        contrast_dim: int = 256,
        max_stream_len: int = 64,
    ):
        super().__init__()
        self.delta_proj = nn.Sequential(
            nn.Linear(dim * 3 + 5, dim, bias=False),
            RMSNorm(dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim, bias=False),
        )
        self.blocks = nn.ModuleList(
            [
                CausalEncoderBlock(
                    dim=dim, num_heads=num_heads, dropout=dropout, use_rope=True, max_seq_len=max_stream_len
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = RMSNorm(dim)
        self.boundary_head = nn.Linear(dim, 4)
        self.chapter_contrast_proj = nn.Linear(dim, contrast_dim, bias=False)

    def forward(
        self,
        seg_embeds: torch.Tensor,
        motion_stats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # seg_embeds: (B, S, D), motion_stats: (B, S, 4)
        _, s, _ = seg_embeds.shape
        prev = torch.cat([seg_embeds[:, :1], seg_embeds[:, :-1]], dim=1)
        delta = seg_embeds - prev
        abs_delta = delta.abs()
        cos_sim = F.cosine_similarity(seg_embeds.float(), prev.float(), dim=-1).clamp(-1.0, 1.0)
        cos_dist = (1.0 - cos_sim).to(dtype=seg_embeds.dtype)  # (B, S) in [0, 2]
        if s > 0:
            cos_dist[:, 0] = 0.0

        fused = torch.cat(
            [seg_embeds, delta, abs_delta, cos_dist.unsqueeze(-1), motion_stats.to(dtype=seg_embeds.dtype)],
            dim=-1,
        )
        h = self.delta_proj(fused)
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        h = self.out_norm(h)
        logits = self.boundary_head(h)  # (B, S, 4)
        return {
            "stream_ctx": h,
            "boundary_logits": logits,
            "cos_dist": cos_dist,
        }


class PureCrossAttnDecoder(nn.Module):
    """4-Layer Pure-PyTorch Cross-Attention Decoder (`RMSNorm + RoPE + SwiGLU`, Weight-Tied BPE)."""

    def __init__(
        self,
        vocab_size: int = 3072,
        dim: int = 384,
        num_layers: int = 4,
        num_heads: int = 6,
        dropout: float = 0.15,
        max_words: int = 48,
        contrast_dim: int = 256,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.max_words = int(max_words)

        self.token_embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        # 3 strictly separated decoder modes: 0=full_frame scene, 1=person_crop entity, 2=chapter summary
        self.mode_embed = nn.Embedding(3, dim)
        self.mode_vocab_bias = nn.Embedding(3, vocab_size)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                CrossAttnDecoderBlock(
                    dim=dim, num_heads=num_heads, dropout=dropout, max_seq_len=max_words + 8
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        # Weight tying saves ~1.18M params and improves subword generalization
        self.lm_head.weight = self.token_embed.weight

        # Text contrast encoder for Symmetric InfoNCE
        self.text_contrast_proj = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            RMSNorm(dim),
            nn.SiLU(inplace=True),
            nn.Linear(dim, contrast_dim, bias=False),
        )
        self.reset_mode_vocab_bias()

    def reset_mode_vocab_bias(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.mode_vocab_bias.weight)

    def _resolve_mode_tensor(
        self,
        mode_id: torch.Tensor | int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(mode_id, int):
            m = max(0, min(self.mode_embed.num_embeddings - 1, int(mode_id)))
            return torch.full((batch_size,), m, device=device, dtype=torch.long)
        return mode_id.to(device=device, dtype=torch.long).view(batch_size).clamp(
            0, self.mode_embed.num_embeddings - 1
        )

    def encode_text_contrast(self, token_ids: torch.Tensor) -> torch.Tensor:
        valid = (token_ids > 3).float()  # Ignore <pad>, <bos>, <eos>, <unk>
        emb = self.token_embed(token_ids)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0).to(dtype=emb.dtype)
        pooled = (emb * valid.unsqueeze(-1).to(dtype=emb.dtype)).sum(dim=1) / denom
        return self.text_contrast_proj(pooled)

    def forward_logits(
        self,
        memory: torch.Tensor,
        inp_ids: torch.Tensor,
        mode_id: torch.Tensor | int = 0,
        memory_key_padding_mask: torch.Tensor | None = None,
        word_dropout: float = 0.0,
    ) -> torch.Tensor:
        ids = inp_ids
        if self.training and word_dropout > 0.0 and ids.shape[1] > 1:
            # Drop non-BOS, non-PAD content tokens to force visual cross-attention reliance
            drop_mask = (torch.rand_like(ids.float()) < word_dropout) & (ids > 3)
            ids = ids.masked_fill(drop_mask, 3)

        b = memory.shape[0]
        m_t = self._resolve_mode_tensor(mode_id, b, memory.device)
        m_emb = self.mode_embed(m_t).unsqueeze(1)  # (B, 1, D)
        m_bias = self.mode_vocab_bias(m_t).unsqueeze(1)  # (B, 1, V)
        x = self.emb_drop(self.token_embed(ids) + m_emb)
        for blk in self.blocks:
            x = blk(x, memory, memory_key_padding_mask=memory_key_padding_mask)
        x = self.final_norm(x)
        return self.lm_head(x) + m_bias.to(dtype=x.dtype)

    @torch.no_grad()
    def _step_cached(
        self,
        step_ids: torch.Tensor,
        m_emb: torch.Tensor,
        m_bias: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor] | None],
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        pos_offset: int,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.token_embed(step_ids) + m_emb
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            x, c_i = blk(
                x,
                memory=None,
                cross_kv=cross_kvs[idx],
                memory_key_padding_mask=memory_key_padding_mask,
                kv_cache=caches[idx],
                pos_offset=pos_offset,
                return_kv=True,
            )
            new_caches.append(c_i)
        logits = self.lm_head(self.final_norm(x))[:, -1, :] + m_bias.to(dtype=x.dtype)
        return logits, new_caches

    @torch.no_grad()
    def _greedy_decode_tensors(
        self,
        memory: torch.Tensor,
        m_all: torch.Tensor,
        max_len: int,
        min_tokens: int = 3,
        memory_key_padding_mask: torch.Tensor | None = None,
        allow_early_stop_sync: bool = True,
        token_logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure-GPU KV-cached greedy decoding returning token tensor `(B, max_len)` (CUDA Graph safe!).

        Pre-casts decoder weights to compute dtype ONCE before the `max_len` loop so `cache_enabled=False`
        CUDA Graph capture never re-casts 13M decoder parameters `max_len` times (~1.9 GB saved/clip).
        """
        b = memory.shape[0]
        device = memory.device
        dt = torch.get_autocast_dtype("cuda") if (memory.is_cuda and torch.is_autocast_enabled("cuda")) else memory.dtype

        with torch.amp.autocast("cuda", enabled=False):
            mem_dt = memory.to(dtype=dt)
            tok_w = self.token_embed.weight.to(dtype=dt)
            m_emb = self.mode_embed.weight[m_all].to(dtype=dt).unsqueeze(1)  # (B, 1, D)
            m_bias = self.mode_vocab_bias.weight[m_all].float()  # (B, V)
            if token_logit_bias is not None:
                m_bias = m_bias + token_logit_bias.to(device=device, dtype=torch.float32)
            fn_w = self.final_norm.weight.to(dtype=dt)
            fn_eps = self.final_norm.eps

            layer_pack = []
            for blk in self.blocks:
                sa = blk.self_attn
                ca = blk.cross_attn
                lk = mem_dt.shape[1]
                ck = F.linear(mem_dt, ca.k_proj.weight.to(dtype=dt)).view(b, lk, ca.num_heads, ca.head_dim).transpose(1, 2)
                cv = F.linear(mem_dt, ca.v_proj.weight.to(dtype=dt)).view(b, lk, ca.num_heads, ca.head_dim).transpose(1, 2)
                layer_pack.append(
                    (
                        blk.norm1.weight.to(dtype=dt),
                        blk.norm1.eps,
                        torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0).to(dtype=dt),
                        sa.o_proj.weight.to(dtype=dt),
                        sa.rope,
                        sa.num_heads,
                        sa.head_dim,
                        blk.norm2.weight.to(dtype=dt),
                        blk.norm2.eps,
                        ca.q_proj.weight.to(dtype=dt),
                        ca.o_proj.weight.to(dtype=dt),
                        ck,
                        cv,
                        blk.norm3.weight.to(dtype=dt),
                        blk.norm3.eps,
                        blk.ffn.w_gate_up.weight.to(dtype=dt),
                        blk.ffn.w_down.weight.to(dtype=dt),
                    )
                )

            kpm_mask: torch.Tensor | None = None
            if memory_key_padding_mask is not None:
                kpm_mask = torch.zeros((b, 1, 1, mem_dt.shape[1]), device=device, dtype=dt).masked_fill(
                    memory_key_padding_mask.view(b, 1, 1, mem_dt.shape[1]), float("-inf")
                )

            step_ids = torch.ones((b, 1), dtype=torch.long, device=device)  # <bos>=1
            caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.blocks)
            gen_buf = torch.full((b, max_len), 2, dtype=torch.long, device=device)
            finished = torch.zeros((b,), dtype=torch.bool, device=device)
            eos_col = torch.full((b,), 2, dtype=torch.long, device=device)

            for step in range(max_len):
                x = F.embedding(step_ids, tok_w) + m_emb  # (B, 1, D)
                new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
                for idx, lp in enumerate(layer_pack):
                    (
                        n1_w, n1_eps, qkv_w, sao_w, rope, n_h, h_d,
                        n2_w, n2_eps, caq_w, cao_w, ck, cv,
                        n3_w, n3_eps, gu_w, dn_w,
                    ) = lp
                    xn1 = F.rms_norm(x, (self.dim,), n1_w, n1_eps)
                    qkv = F.linear(xn1, qkv_w)
                    q_s, k_s, v_s = qkv.chunk(3, dim=-1)
                    q_s = q_s.view(b, 1, n_h, h_d).transpose(1, 2)
                    k_s = k_s.view(b, 1, n_h, h_d).transpose(1, 2)
                    v_s = v_s.view(b, 1, n_h, h_d).transpose(1, 2)
                    if rope is not None:
                        cos, sin = rope.get_cos_sin(1, offset=step)
                        cos_b = cos.view(1, 1, 1, h_d).to(dtype=dt)
                        sin_b = sin.view(1, 1, 1, h_d).to(dtype=dt)
                        half = h_d // 2
                        q_s = (q_s * cos_b) + (torch.cat([-q_s[..., half:], q_s[..., :half]], dim=-1) * sin_b)
                        k_s = (k_s * cos_b) + (torch.cat([-k_s[..., half:], k_s[..., :half]], dim=-1) * sin_b)
                    prev_kv = caches[idx]
                    if prev_kv is not None:
                        k_s = torch.cat([prev_kv[0], k_s], dim=2)
                        v_s = torch.cat([prev_kv[1], v_s], dim=2)
                    new_caches.append((k_s, v_s))
                    sa_h = F.scaled_dot_product_attention(q_s, k_s, v_s).transpose(1, 2).reshape(b, 1, self.dim)
                    x = x + F.linear(sa_h, sao_w)

                    xn2 = F.rms_norm(x, (self.dim,), n2_w, n2_eps)
                    q_c = F.linear(xn2, caq_w).view(b, 1, n_h, h_d).transpose(1, 2)
                    ca_h = F.scaled_dot_product_attention(q_c, ck, cv, attn_mask=kpm_mask).transpose(1, 2).reshape(
                        b, 1, self.dim
                    )
                    x = x + F.linear(ca_h, cao_w)

                    xn3 = F.rms_norm(x, (self.dim,), n3_w, n3_eps)
                    gate, up = F.linear(xn3, gu_w).chunk(2, dim=-1)
                    x = x + F.linear(F.silu(gate) * up, dn_w)

                caches = new_caches
                x_f = F.rms_norm(x, (self.dim,), fn_w, fn_eps)
                logits = F.linear(x_f, tok_w)[:, -1, :].float() + m_bias
                logits[:, :2].fill_(-1e9)
                logits[:, 3:36].fill_(-1e9)  # Ban UNK (3) and raw ASCII control bytes 0x00..0x1f (4..35)
                if step == 0:
                    logits[:, 36:37].fill_(-1e9)  # Ban bare leading space at token 0
                if step < min_tokens:
                    logits[:, 2:3].fill_(-1e9)

                if step >= 1:
                    prev_tok = gen_buf[:, step - 1 : step]
                    rep_pen = torch.where(
                        prev_tok == 2,
                        torch.zeros((b, 1), device=device, dtype=logits.dtype),
                        torch.full((b, 1), -2.5, device=device, dtype=logits.dtype),
                    )
                    logits.scatter_add_(1, prev_tok, rep_pen)

                if step >= 3:
                    prefix_2 = gen_buf[:, step - 2 : step]
                    windows_2 = gen_buf[:, : step - 1].unfold(1, 2, 1)
                    matches = (windows_2 == prefix_2.unsqueeze(1)).all(dim=-1)
                    banned_toks = gen_buf[:, 2:step]
                    ban_vals = torch.where(
                        matches & (banned_toks != 2),
                        torch.full_like(banned_toks, -1e9, dtype=logits.dtype),
                        torch.zeros_like(banned_toks, dtype=logits.dtype),
                    )
                    logits.scatter_add_(1, banned_toks, ban_vals)

                chosen = logits.argmax(dim=-1)
                chosen = torch.where(finished, eos_col, chosen)
                gen_buf[:, step] = chosen
                finished = finished | (chosen == 2)
                step_ids = chosen.unsqueeze(1)
                if allow_early_stop_sync and step >= min_tokens + 2 and (step % 6 == 5) and bool(finished.all()):
                    break

        return gen_buf

    @torch.no_grad()
    def generate(
        self,
        memory: torch.Tensor,
        vocab: Any,
        mode_id: torch.Tensor | int = 0,
        beam_size: int = 1,
        max_words: int | None = None,
        min_tokens: int = 3,
        length_penalty: float = 0.72,
        memory_key_padding_mask: torch.Tensor | None = None,
        token_logit_bias: torch.Tensor | None = None,
        return_candidates: bool = False,
    ) -> list[str] | list[list[tuple[float, list[int], str]]]:
        b = memory.shape[0]
        device = memory.device
        max_len = min(self.max_words - 2, int(max_words or (self.max_words - 2)))
        m_all = self._resolve_mode_tensor(mode_id, b, device)

        if beam_size <= 1:
            gen_buf = self._greedy_decode_tensors(
                memory,
                m_all,
                max_len=max_len,
                min_tokens=min_tokens,
                memory_key_padding_mask=memory_key_padding_mask,
                allow_early_stop_sync=True,
                token_logit_bias=token_logit_bias,
            )
            rows_cpu = gen_buf.cpu().tolist()
            decoded_out: list[str] = []
            cand_rows: list[list[tuple[float, list[int], str]]] = []
            for row in rows_cpu:
                if 2 in row:
                    row = row[: row.index(2)]
                txt = vocab.decode(row)
                decoded_out.append(txt)
                if return_candidates:
                    cand_rows.append([(0.0, [1, *row], txt)])
            return cand_rows if return_candidates else decoded_out

        # Fast KV-cached beam search for grounded chapter summaries & multi-candidate reranking
        outputs: list[str] = []
        all_candidates: list[list[tuple[float, list[int], str]]] = []
        lk = memory.shape[1]
        for bi in range(b):
            mem_i = memory[bi : bi + 1]
            if not (mem_i.is_cuda and torch.is_autocast_enabled("cuda")):
                mem_i = mem_i.to(dtype=self.token_embed.weight.dtype)
            mode_t = m_all[bi : bi + 1]
            pm_i = memory_key_padding_mask[bi : bi + 1] if memory_key_padding_mask is not None else None
            m_emb_1 = self.mode_embed(mode_t).unsqueeze(1)  # (1, 1, D)
            m_bias_1 = self.mode_vocab_bias(mode_t).float()  # (1, V)
            if token_logit_bias is not None:
                m_bias_1 = m_bias_1 + token_logit_bias[bi : bi + 1].to(device=device, dtype=torch.float32)

            cross_kvs_1 = [
                (
                    blk.cross_attn.k_proj(mem_i)
                    .view(1, lk, blk.cross_attn.num_heads, blk.cross_attn.head_dim)
                    .transpose(1, 2),
                    blk.cross_attn.v_proj(mem_i)
                    .view(1, lk, blk.cross_attn.num_heads, blk.cross_attn.head_dim)
                    .transpose(1, 2),
                )
                for blk in self.blocks
            ]

            active_beams: list[tuple[float, list[int]]] = [(0.0, [1])]
            done_beams: list[tuple[float, list[int]]] = []
            caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.blocks)
            k_top = min(beam_size + 4, self.vocab_size)

            for step in range(max_len):
                n_act = len(active_beams)
                if n_act == 0:
                    break
                step_ids = torch.tensor([[bm[1][-1]] for bm in active_beams], dtype=torch.long, device=device)
                m_emb_b = m_emb_1.expand(n_act, -1, -1)
                m_bias_b = m_bias_1.expand(n_act, -1)
                ckv_b = [(ck.expand(n_act, -1, -1, -1), cv.expand(n_act, -1, -1, -1)) for ck, cv in cross_kvs_1]
                pm_b = pm_i.expand(n_act, -1) if pm_i is not None else None

                logits_raw, next_caches = self._step_cached(
                    step_ids,
                    m_emb_b,
                    m_bias_b,
                    caches,
                    ckv_b,
                    pos_offset=step,
                    memory_key_padding_mask=pm_b,
                )
                logits = logits_raw.float()
                logits[:, :2] = -1e9
                logits[:, 3:36] = -1e9
                if step == 0:
                    logits[:, 36:37] = -1e9
                if step < min_tokens:
                    logits[:, 2:3] = -1e9
                if step >= 1:
                    for r_i, (_, tks) in enumerate(active_beams):
                        if tks[-1] != 2:
                            logits[r_i, tks[-1]] -= 2.5

                logp = F.log_softmax(logits, dim=-1)
                topv, topi = logp.topk(k_top, dim=-1)

                # Candidate tuple: (norm_score, raw_score, toks, is_done, parent_act_row)
                pool: list[tuple[float, float, list[int], bool, int]] = [
                    (sc / ((max(1, len(tks) - 1)) ** length_penalty), sc, tks, True, -1)
                    for sc, tks in done_beams
                ]
                for r_i, (sc, toks) in enumerate(active_beams):
                    added = 0
                    for v, idx in zip(topv[r_i].tolist(), topi[r_i].tolist()):
                        if idx == 2:
                            new_sc = sc + v
                            norm_sc = new_sc / ((max(1, len(toks) - 1)) ** length_penalty)
                            pool.append((norm_sc, new_sc, toks, True, -1))
                            added += 1
                        else:
                            if len(toks) >= 2 and idx == toks[-1]:
                                continue
                            if _has_repeated_ngram(toks[1:] + [idx], n=3):
                                continue
                            new_toks = toks + [idx]
                            new_sc = sc + v
                            norm_sc = new_sc / ((max(1, len(new_toks) - 1)) ** length_penalty)
                            pool.append((norm_sc, new_sc, new_toks, False, r_i))
                            added += 1
                        if added >= beam_size:
                            break

                pool.sort(key=lambda item: item[0], reverse=True)
                kept = pool[:beam_size]
                done_beams = [(raw_sc, tks) for _, raw_sc, tks, is_d, _ in kept if is_d]
                active_beams = []
                parent_rows: list[int] = []
                for _, raw_sc, tks, is_d, p_row in kept:
                    if not is_d:
                        active_beams.append((raw_sc, tks))
                        parent_rows.append(p_row)
                if active_beams:
                    p_idx = torch.tensor(parent_rows, dtype=torch.long, device=device)
                    caches = [(ck.index_select(0, p_idx), cv.index_select(0, p_idx)) for ck, cv in next_caches]

            final_pool: list[tuple[float, list[int]]] = [
                (sc / ((max(1, len(tks) - 1)) ** length_penalty), tks)
                for sc, tks in (done_beams + active_beams)
            ]
            final_pool.sort(key=lambda item: item[0], reverse=True)
            if not final_pool:
                final_pool = [(0.0, [1])]
            cands_bi = [(n_sc, tks, vocab.decode(tks[1:])) for n_sc, tks in final_pool[:beam_size]]
            outputs.append(cands_bi[0][2])
            if return_candidates:
                all_candidates.append(cands_bi)
        return all_candidates if return_candidates else outputs


@dataclass
class OnlineV2StreamState:
    """Stateful causal streaming buffer for `OnlineLVCV2PureScratch` (drop-in for v4)."""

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


class OnlineLVCV2PureScratch(nn.Module):
    """Level-2 100% Pure-PyTorch Online Live Video Captioning & Chaptering Architecture."""

    def __init__(self, cfg: OnlineLVCV2Config):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.max_words = cfg.max_words
        self.bow_size = cfg.bow_size
        self.arch_name = "online_lvc_v2_purescratch"
        self._initialization = "random_100pct_zero_pretrain_pure_pytorch"
        self.zero_pretrain = True

        d = cfg.dim
        self.backbone = Causal2Plus1DVideoBackbone(base_ch=cfg.base_ch, out_dim=d)
        self.zoom_encoder = CausalMotionZoomEncoder(base_ch=cfg.base_ch, out_dim=d)
        self.router = DualPathSpatialRouter(c3=self.backbone.c3, dim=d)

        # Strictly causal temporal encoder over frame trajectory tokens
        self.temporal_blocks = nn.ModuleList(
            [
                CausalEncoderBlock(
                    dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=32
                )
                for _ in range(cfg.enc_layers)
            ]
        )
        self.temporal_norm = RMSNorm(d)
        self.spatial_norm = RMSNorm(d)

        # Online streaming token memory
        self.token_memory = OnlineTokenMemoryPure(capacity=cfg.memory_capacity)

        # Visual pooling & multi-task semantic heads
        self.seg_attn_pool = nn.Linear(d, 1)
        self.count_head = nn.Sequential(nn.Linear(d + 4, d // 2), nn.SiLU(inplace=True), nn.Linear(d // 2, 2))
        self.span_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(inplace=True), nn.Linear(d // 2, 2))
        self.verb_head = nn.Linear(d, cfg.num_verbs)
        self.object_head = nn.Linear(d, cfg.num_objects)
        self.bow_head = nn.Linear(d, cfg.bow_size) if cfg.bow_size > 0 else None
        self.vis_contrast_proj = nn.Sequential(
            nn.Linear(d, d, bias=False),
            RMSNorm(d),
            nn.SiLU(inplace=True),
            nn.Linear(d, cfg.contrast_dim, bias=False),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

        # Stream Boundary Module & Modern 4-Layer Cross-Attention Decoder
        self.stream_boundary = CausalStreamBoundaryModuleV2(
            dim=d,
            num_heads=cfg.num_heads,
            num_layers=cfg.stream_layers,
            dropout=cfg.dropout,
            contrast_dim=cfg.contrast_dim,
            max_stream_len=64,
        )
        self.decoder = PureCrossAttnDecoder(
            vocab_size=cfg.vocab_size,
            dim=d,
            num_layers=cfg.dec_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            max_words=cfg.max_words,
            contrast_dim=cfg.contrast_dim,
        )
        self.chapter_pool_attn = nn.Linear(d, 1)
        # Learnable projection strength stripping static camera-background direction from verb/contrastive heads
        self.bg_orth_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        # Training-only Adversarial Camera-Background Classifier (GRL) & Causal Future-Motion SSL Head (0 infer cost)
        self.bg_adv_head = nn.Sequential(
            nn.Linear(d, d // 2, bias=False),
            RMSNorm(d // 2),
            nn.SiLU(inplace=True),
            nn.Linear(d // 2, d, bias=False),
        )
        self.ssl_motion_head = nn.Linear(d, 49)
        # Instantiate V2.5 correlation & chapter-progress modules last to preserve base RNG sequence
        self.corr_2d = CausalLocalCorrelation2d(in_ch=self.backbone.c3, corr_dim=48, max_disp=2)
        self.chapter_pos_proj = nn.Linear(1, d, bias=False)
        self._cuda_graph_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._init_weights()

    def train(self, mode: bool = True) -> OnlineLVCV2PureScratch:
        if mode and self._cuda_graph_cache:
            self._cuda_graph_cache.clear()
        return super().train(mode)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        # Preserve zero-init residual adapters & per-mode vocab bias after generic module init
        self.router.reset_zoom_zero_init()
        self.decoder.reset_mode_vocab_bias()
        with torch.no_grad():
            nn.init.zeros_(self.chapter_pos_proj.weight)

    def load_compatible_state_dict(self, state_dict: dict[str, Any]) -> dict[str, list[str]]:
        """Load either a current 3-mode checkpoint or upgrade a legacy 2-mode (`exp005`..`exp010`) checkpoint."""
        self._cuda_graph_cache.clear()
        upgraded = dict(state_dict)
        old_me = upgraded.get("decoder.mode_embed.weight")
        if torch.is_tensor(old_me) and old_me.shape[0] == 2 and self.decoder.mode_embed.num_embeddings == 3:
            # Map legacy row 0 -> new rows 0 (full_frame) & 1 (person_crop); legacy row 1 -> new row 2 (chapter)
            new_me = torch.empty_like(self.decoder.mode_embed.weight, dtype=old_me.dtype, device=old_me.device)
            new_me[0] = old_me[0]
            new_me[1] = old_me[0]
            new_me[2] = old_me[1]
            upgraded["decoder.mode_embed.weight"] = new_me

        allowed_new_prefixes = (
            "corr_2d.",
            "zoom_encoder.",
            "router.zoom_spatial_proj.",
            "router.zoom_delta_proj.",
            "router.corr_frame_proj.",
            "router.corr_delta_proj.",
            "chapter_pos_proj.",
            "bg_adv_head.",
            "ssl_motion_head.",
        )
        allowed_new_exact = {
            "bg_orth_logit",
            "decoder.mode_vocab_bias.weight",
        }
        inc = self.load_state_dict(upgraded, strict=False)
        unexpected_missing = [
            k for k in inc.missing_keys if (k not in allowed_new_exact and not k.startswith(allowed_new_prefixes))
        ]
        if unexpected_missing or inc.unexpected_keys:
            raise RuntimeError(
                f"Incompatible state_dict: missing={unexpected_missing}, unexpected={list(inc.unexpected_keys)}"
            )
        return {"missing_initialized": list(inc.missing_keys), "unexpected": list(inc.unexpected_keys)}

    def encode_strictly_causal_frames(
        self,
        frames: torch.Tensor,
        input_mode: torch.Tensor | int = 0,
    ) -> torch.Tensor:
        """Return strictly causal per-frame features `(B, T, D)` for mathematical causality audit.

        Perturbing any pixel in `frames[:, t+1:]` yields exact zero diff in output `[:, :t+1]`.
        """
        _ = input_mode
        f14, f7 = self.backbone(frames)
        corr_f14 = self.corr_2d(frames, f14)
        m14, _ = compute_causal_motion_maps(frames, grid_n=14)
        h = self.router.encode_strictly_causal_frame_tokens(f7, m14, corr_f14=corr_f14)
        for blk in self.temporal_blocks:
            h = blk(h, is_causal=True)
        return self.temporal_norm(h)

    def encode_segment(
        self,
        frames: torch.Tensor,
        input_mode: torch.Tensor | int = 0,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Causal 2+1D encoding + 14x14 Causal Correlation + 6-ch Motion-Tube Zoom (`112x112`)."""
        m14, motion_stats = compute_causal_motion_maps(frames, grid_n=14)
        t_len = frames.shape[1]
        seg_m14 = m14[:, 1:].mean(dim=1) if t_len > 1 else m14[:, 0]
        roi_boxes_all, roi_confs = locate_multipeak_roi_boxes(seg_m14, max_peaks=2)

        # Keep raw frames into main backbone (preserves 100% exact warm-start alignment!)
        f14, f7 = self.backbone(frames)
        corr_f14 = self.corr_2d(frames, f14)

        # 6-channel [RGB_zoom, causal_BG_subtracted_zoom] at 112x112 via dedicated fast zoom_encoder
        zoom_112 = extract_causal_motion_zoom(
            frames, roi_boxes_all[:, 0], roi_confs[:, 0], input_mode=input_mode, out_size=112
        )
        zoom_f7 = self.zoom_encoder(zoom_112)

        valid_mask = (frames.float().mean(dim=2) > -0.92).float()
        routed = self.router(
            f14,
            f7,
            m14,
            input_mode=input_mode,
            valid_mask=valid_mask,
            zoom_f7=zoom_f7,
            corr_f14=corr_f14,
            precomputed_rois=(roi_boxes_all, roi_confs),
        )

        t_seq = routed["frame_tokens"]  # (B, T, D)
        for blk in self.temporal_blocks:
            t_seq = blk(t_seq, is_causal=True)
        # Gentle scaled 1D temporal stamp (0.12x) after causal blocks preserves warm-start feature alignment
        # while breaking Cross-Attention permutation symmetry between t=0 and t=7 (0 learnable params)
        pe_t = sinusoidal_encoding_1d(t_seq.shape[1], t_seq.shape[2], t_seq.device, t_seq.dtype).unsqueeze(0)
        t_seq = self.temporal_norm(t_seq) + (0.12 * pe_t)
        s_seq = self.spatial_norm(routed["spatial_tokens"])  # (B, 24, D)

        # Unified visual memory sequence (B, T + 24 = 32, D)
        rich_tokens = torch.cat([t_seq, s_seq], dim=1)

        # Attention-pooled segment representation
        pool_w = torch.softmax(self.seg_attn_pool(rich_tokens).float().squeeze(-1), dim=-1)
        seg_embed = (rich_tokens.float() * pool_w.unsqueeze(-1)).sum(dim=1).to(dtype=rich_tokens.dtype)

        # Orthogonalize action representation against detached static camera-background signature
        bg_hat = F.normalize(routed["bg_vec"].float(), dim=-1)
        alpha_bg = 0.55 * torch.sigmoid(self.bg_orth_logit.float())
        bg_proj = (seg_embed.float() * bg_hat).sum(dim=-1, keepdim=True) * bg_hat
        act_embed = (seg_embed.float() - alpha_bg * bg_proj).to(dtype=seg_embed.dtype)

        # Update streaming OnlineTokenMemory
        mem_tokens, mem_weights = self.token_memory.update(rich_tokens, prev_memory, prev_weights)

        # Auxiliary heads & physical blank/black-sensor gate
        blank_mask = detect_blank_sensor_frames(frames)
        count_in = torch.cat([seg_embed, motion_stats.to(dtype=seg_embed.dtype)], dim=-1)
        count_logits = self.count_head(count_in)
        raw_span = torch.sigmoid(self.span_head(seg_embed))
        span_start = torch.minimum(raw_span[:, 0], raw_span[:, 1])
        span_end = torch.maximum(raw_span[:, 0], raw_span[:, 1])
        spans = torch.stack([span_start, span_end], dim=-1)

        return {
            "rich_tokens": rich_tokens,
            "frame_seq": t_seq,
            "seg_embed": seg_embed,
            "act_embed": act_embed,
            "mem_tokens": mem_tokens,
            "mem_weights": mem_weights,
            "count_logits": count_logits,
            "spans": spans,
            "verb_logits": self.verb_head(act_embed),
            "object_logits": self.object_head(seg_embed),
            "bow_logits": self.bow_head(seg_embed) if self.bow_head is not None else None,
            "vis_contrast": self.vis_contrast_proj(act_embed),
            "roi_boxes": routed["roi_boxes"],
            "roi_boxes_all": routed["roi_boxes_all"],
            "motion_stats": motion_stats,
            "blank_mask": blank_mask,
            "bg_vec": routed["bg_vec"],
            "m14": m14,
        }

    def _pool_chapter_memory(
        self,
        seg_mem_list: list[torch.Tensor],
        stream_ctx_slice: torch.Tensor | None = None,
        capacity: int = 16,
    ) -> torch.Tensor:
        n_segs = len(seg_mem_list)
        if n_segs > 1:
            pos_vals = torch.linspace(
                -1.0, 1.0, n_segs, device=seg_mem_list[0].device, dtype=seg_mem_list[0].dtype
            ).unsqueeze(-1)
            pos_emb = self.chapter_pos_proj(pos_vals)  # (n_segs, D)
            stamped = [m + pos_emb[i : i + 1] for i, m in enumerate(seg_mem_list)]
            cat_toks = torch.cat(stamped, dim=0)
        else:
            cat_toks = torch.cat(seg_mem_list, dim=0)
        if stream_ctx_slice is not None and stream_ctx_slice.shape[0] > 0:
            cat_toks = torch.cat([cat_toks, stream_ctx_slice.to(cat_toks.dtype)], dim=0)
        weights = torch.ones((cat_toks.shape[0],), device=cat_toks.device, dtype=torch.float32)
        pooled, _ = weighted_cluster_pure(cat_toks, weights, capacity=capacity, iterations=2)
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
        input_mode: torch.Tensor | int = 0,
        bow_targets: torch.Tensor | None = None,
        verb_targets: torch.Tensor | None = None,
        object_targets: torch.Tensor | None = None,
        label_smoothing: float = 0.04,
        span_supervised: torch.Tensor | None = None,
        hard_negatives: torch.Tensor | None = None,
        hard_negative_weight: float = 3.5,
        grounding_weight: float = 0.45,
        grounding_margin: float = 0.25,
        black_margin: float = 0.35,
        reversed_margin: float = 0.12,
        reversed_weight: float = 0.35,
        reversed_batch_cap: int = 4,
        reversed_motion_thresh: float = 0.0,
        directional_mask: torch.Tensor | None = None,
        antonym_token_ids: torch.Tensor | None = None,
        antonym_mask: torch.Tensor | None = None,
        antonym_margin: float = 0.22,
        antonym_weight: float = 0.35,
        word_dropout: float = 0.15,
        silence_class_weight: float = 2.8,
        cap_weight: float = 1.60,
        dedup_infonce: bool = True,
        bg_adv_weight: float = 0.25,
        bg_adv_lambda: float = 0.40,
        ssl_motion_weight: float = 0.35,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-task clip training loss with Disentangled Verb/Object, 3x Grounding, GRL BG-Adv & Causal-SSL."""
        enc = self.encode_segment(frames, input_mode=input_mode)
        count_targets = active_mask.long()
        count_w = frames.new_tensor([float(silence_class_weight), 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        # 1. Causal Motion Self-Supervised Loss (0 labels, 0 external pretrain):
        # Predict next-frame 7x7 spatial motion map from strictly causal frame_seq[:, t] -> m7[:, t+1]
        loss_ssl_motion = frames.new_tensor(0.0, dtype=torch.float32)
        if ssl_motion_weight > 0.0 and frames.shape[1] > 1:
            f_seq = enc["frame_seq"][:, :-1]  # (B, T-1, D)
            pred_m7 = self.ssl_motion_head(f_seq).float()  # (B, T-1, 49)
            m14_next = enc["m14"][:, 1:].detach().float()  # (B, T-1, 14, 14)
            b_s, tm1 = m14_next.shape[0], m14_next.shape[1]
            tgt_m7 = F.adaptive_avg_pool2d(m14_next.reshape(b_s * tm1, 1, 14, 14), (7, 7)).view(b_s, tm1, 49)
            tgt_prob = torch.softmax(tgt_m7 * 15.0, dim=-1)
            log_pred = F.log_softmax(pred_m7, dim=-1)
            loss_ssl_motion = F.kl_div(log_pred, tgt_prob, reduction="batchmean") / float(max(1, tm1))

        # 2. Adversarial Camera-Background Invariance Loss via Gradient Reversal (GRL):
        # `bg_adv_head` tries to retrieve clip's static background `bg_vec` from `act_embed`;
        # GRL pushes encoder to make `act_embed` invariant to static camera background!
        loss_bg_adv = frames.new_tensor(0.0, dtype=torch.float32)
        if bg_adv_weight > 0.0 and frames.shape[0] >= 4:
            rev_act = grad_reverse(enc["act_embed"], lambd=bg_adv_lambda)
            pred_bg = F.normalize(self.bg_adv_head(rev_act).float(), dim=-1)
            true_bg = F.normalize(enc["bg_vec"].detach().float(), dim=-1)
            adv_logits = 12.0 * torch.matmul(pred_bg, true_bg.t())
            adv_labels = torch.arange(frames.shape[0], device=frames.device, dtype=torch.long)
            loss_bg_adv = F.cross_entropy(adv_logits, adv_labels)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        loss_ground = frames.new_tensor(0.0, dtype=torch.float32)
        loss_verb = frames.new_tensor(0.0, dtype=torch.float32)
        loss_obj = frames.new_tensor(0.0, dtype=torch.float32)
        loss_bow = frames.new_tensor(0.0, dtype=torch.float32)
        swap_acc = 0.0
        black_acc = 0.0
        rev_acc = 0.0

        if act_idx.numel() > 0:
            vis_mem = enc["rich_tokens"][act_idx]
            toks = token_ids[act_idx]

            # Span L1 + GIoU
            span_idx = act_idx if span_supervised is None else act_idx[span_supervised[act_idx]]
            if span_idx.numel():
                spans_act = enc["spans"][span_idx]
                spans_gt = gt_spans[span_idx]
                loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
                loss_giou = (1.0 - interval_giou_pure(spans_act, spans_gt)).mean()
            else:
                loss_l1 = loss_giou = frames.new_zeros((), dtype=torch.float32)

            # Duplicate-caption detection (FM-03 guard)
            same_cap = (toks.unsqueeze(1) == toks.unsqueeze(0)).all(dim=-1)
            hard_act = hard_negatives[act_idx][:, act_idx] if hard_negatives is not None else None
            if hard_act is not None and dedup_infonce:
                hard_act = hard_act & (~same_cap)

            # Symmetric Dedup InfoNCE
            txt_emb = self.decoder.encode_text_contrast(toks)
            loss_infonce = compute_symmetric_infonce_pure(
                enc["vis_contrast"][act_idx],
                txt_emb,
                self.logit_scale,
                hard_negatives=hard_act,
                hard_negative_weight=hard_negative_weight,
                same_caption_mask=same_cap if dedup_infonce else None,
            )

            # Disentangled Verb-64, Object-96, and Visual BoW-512 losses
            if verb_targets is not None:
                vt = verb_targets[act_idx].float()
                if float(vt.sum()) > 0.0:
                    pos_w = vt.new_full((vt.shape[-1],), 6.0)
                    loss_verb = F.binary_cross_entropy_with_logits(
                        enc["verb_logits"][act_idx].float(), vt, pos_weight=pos_w
                    )
            if object_targets is not None:
                ot = object_targets[act_idx].float()
                if float(ot.sum()) > 0.0:
                    pos_w = ot.new_full((ot.shape[-1],), 6.0)
                    loss_obj = F.binary_cross_entropy_with_logits(
                        enc["object_logits"][act_idx].float(), ot, pos_weight=pos_w
                    )
            if bow_targets is not None and enc["bow_logits"] is not None:
                bt = bow_targets[act_idx].float()
                if float(bt.sum()) > 0.0:
                    pos_w = bt.new_full((bt.shape[-1],), 6.0)
                    loss_bow = F.binary_cross_entropy_with_logits(
                        enc["bow_logits"][act_idx].float(), bt, pos_weight=pos_w
                    )

            if isinstance(input_mode, int):
                act_modes = torch.full((act_idx.numel(),), int(input_mode), device=frames.device, dtype=torch.long)
            else:
                act_modes = input_mode.to(device=frames.device, dtype=torch.long).view(-1)[act_idx]

            # Teacher-forced 4-Layer Pure Cross-Attn Decoder Loss (strictly routed by per-sample act_modes: 0 vs 1!)
            cap_lg = self.decoder.forward_logits(
                vis_mem, toks[:, :-1], mode_id=act_modes, word_dropout=word_dropout
            ).float()
            tgt = toks[:, 1:]
            ce = F.cross_entropy(
                cap_lg.transpose(1, 2),
                tgt,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt.ne(0)
            tok_counts = non_pad.sum(dim=1).clamp_min(1)
            loss_cap = (ce.sum(dim=1) / tok_counts).mean()
            tok_acc = float((cap_lg.argmax(dim=-1).eq(tgt) & non_pad).sum()) / max(1, int(non_pad.sum()))

            # 3-Way Direct Decoder Grounding Margin: real < swapped, real < black, real < reversed
            # FM-15 fix:
            #   1) Evaluate counterfactual NLL margins with word_dropout=0.0 so random token-mask
            #      jitter never corrupts (real_nll - alt_nll), matching eval-time grounding scoring.
            #   2) Keep full gradients flowing through `rev_enc` (NO torch.no_grad / detach!) so
            #      `backbone`, `router.delta_proj`, and `temporal_blocks` actively learn temporal order.
            n_act = int(act_idx.numel())
            if grounding_weight > 0.0 and n_act >= 2:
                diff_mask = ~same_cap
                has_diff = diff_mask.any(dim=1)
                if bool(has_diff.any()):
                    neg_scores = torch.rand((n_act, n_act), device=frames.device)
                    if hard_act is not None:
                        neg_scores = neg_scores + hard_act.float() * 10.0
                    neg_scores = neg_scores.masked_fill(~diff_mask, -1e9)
                    swap_idx = neg_scores.argmax(dim=1)

                    clean_lg = (
                        self.decoder.forward_logits(vis_mem, toks[:, :-1], mode_id=act_modes, word_dropout=0.0).float()
                        if word_dropout > 0.0
                        else cap_lg
                    )
                    real_nll_raw = F.cross_entropy(
                        clean_lg.transpose(1, 2), tgt, ignore_index=0, reduction="none"
                    ).sum(dim=1) / tok_counts

                    swap_lg = self.decoder.forward_logits(
                        vis_mem[swap_idx], toks[:, :-1], mode_id=act_modes, word_dropout=0.0
                    ).float()
                    swap_nll = F.cross_entropy(
                        swap_lg.transpose(1, 2), tgt, ignore_index=0, reduction="none"
                    ).sum(dim=1) / tok_counts

                    black_frames = frames.new_full((1,) + frames.shape[1:], -1.0)
                    with torch.no_grad():
                        black_mem = self.encode_segment(black_frames, input_mode=0)["rich_tokens"].detach()
                    black_lg = self.decoder.forward_logits(
                        black_mem.expand(n_act, -1, -1), toks[:, :-1], mode_id=act_modes, word_dropout=0.0
                    ).float()
                    black_nll = F.cross_entropy(
                        black_lg.transpose(1, 2), tgt, ignore_index=0, reduction="none"
                    ).sum(dim=1) / tok_counts

                    # Differentiable temporal-order grounding via reversed frame sequence (FM-15 fix)
                    # Only apply caption reversal margin to genuinely directional actions when `directional_mask`
                    # is supplied, avoiding contradictory gradients on time-symmetric static postures.
                    if directional_mask is not None:
                        cand_pos = torch.nonzero(directional_mask[act_idx], as_tuple=False).squeeze(-1)
                    else:
                        cand_pos = torch.arange(n_act, device=frames.device)

                    if cand_pos.numel() > 0:
                        sel_pos = cand_pos[: int(reversed_batch_cap)]
                        sel_act = act_idx[sel_pos]
                        rev_frames = torch.flip(frames[sel_act], dims=[1])
                        rev_mode = act_modes[sel_pos]
                        rev_enc = self.encode_segment(rev_frames, input_mode=rev_mode)
                        rev_mem = rev_enc["rich_tokens"]
                        rev_lg = self.decoder.forward_logits(
                            rev_mem, toks[sel_pos, :-1], mode_id=rev_mode, word_dropout=0.0
                        ).float()
                        rev_nll = F.cross_entropy(
                            rev_lg.transpose(1, 2), tgt[sel_pos], ignore_index=0, reduction="none"
                        ).sum(dim=1) / tok_counts[sel_pos]

                        real_vis_n = F.normalize(enc["vis_contrast"][sel_act].float(), dim=-1)
                        rev_vis_n = F.normalize(rev_enc["vis_contrast"].float(), dim=-1)
                        txt_sub_n = F.normalize(txt_emb[sel_pos].float().detach(), dim=-1)
                        cos_real = (real_vis_n * txt_sub_n).sum(dim=-1)
                        cos_rev = (rev_vis_n * txt_sub_n).sum(dim=-1)
                        rev_nce_hinge = F.relu(0.15 + cos_rev - cos_real)

                        rev_hinge = F.relu(reversed_margin + real_nll_raw[sel_pos] - rev_nll) + 0.50 * rev_nce_hinge
                        if reversed_motion_thresh > 0.0 and rev_frames.shape[1] > 1:
                            rev_motion = (rev_frames[:, 1:] - rev_frames[:, :-1]).abs().float().mean(dim=(1, 2, 3, 4))
                            mov_mask = rev_motion >= float(reversed_motion_thresh)
                            if bool(mov_mask.any()):
                                rev_loss = rev_hinge[mov_mask].mean()
                            else:
                                rev_loss = frames.new_tensor(0.0, dtype=torch.float32)
                        else:
                            rev_loss = rev_hinge.mean()
                        rev_acc = float((real_nll_raw[sel_pos] < rev_nll).float().mean().detach())
                    else:
                        rev_loss = frames.new_tensor(0.0, dtype=torch.float32)
                        rev_acc = 0.0

                    swap_loss = F.relu(grounding_margin + real_nll_raw - swap_nll)[has_diff].mean()
                    black_loss = F.relu(black_margin + real_nll_raw - black_nll).mean()
                    ant_loss = frames.new_tensor(0.0, dtype=torch.float32)
                    if antonym_weight > 0.0 and antonym_token_ids is not None and antonym_mask is not None:
                        ant_pos = torch.nonzero(antonym_mask[act_idx], as_tuple=False).squeeze(-1)
                        if ant_pos.numel() > 0:
                            ant_toks = antonym_token_ids[act_idx[ant_pos]]
                            ant_tgt = ant_toks[:, 1:]
                            ant_cnt = ant_tgt.ne(0).sum(dim=1).clamp_min(1)
                            ant_lg = self.decoder.forward_logits(
                                vis_mem[ant_pos], ant_toks[:, :-1], mode_id=act_modes[ant_pos], word_dropout=0.0
                            ).float()
                            ant_nll = F.cross_entropy(
                                ant_lg.transpose(1, 2), ant_tgt, ignore_index=0, reduction="none"
                            ).sum(dim=1) / ant_cnt
                            ant_loss = F.relu(float(antonym_margin) + real_nll_raw[ant_pos] - ant_nll).mean()

                    loss_ground = (
                        swap_loss
                        + 0.50 * black_loss
                        + float(reversed_weight) * rev_loss
                        + float(antonym_weight) * ant_loss
                    )

                    swap_acc = float((real_nll_raw[has_diff] < swap_nll[has_diff]).float().mean().detach())
                    black_acc = float((real_nll_raw < black_nll).float().mean().detach())
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            loss_infonce = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = (
            float(cap_weight) * loss_cap
            + float(grounding_weight) * loss_ground
            + 1.05 * loss_count
            + 0.40 * loss_infonce
            + 0.45 * loss_verb
            + 0.35 * loss_obj
            + 0.45 * loss_bow
            + 0.25 * loss_l1
            + 0.25 * loss_giou
            + float(bg_adv_weight) * loss_bg_adv
            + float(ssl_motion_weight) * loss_ssl_motion
        )
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "ground_loss": float(loss_ground.detach()),
            "swap_acc": float(swap_acc),
            "black_acc": float(black_acc),
            "rev_acc": float(rev_acc),
            "count_loss": float(loss_count.detach()),
            "infonce_loss": float(loss_infonce.detach()),
            "verb_loss": float(loss_verb.detach()),
            "obj_loss": float(loss_obj.detach()),
            "bow_loss": float(loss_bow.detach()),
            "bg_adv_loss": float(loss_bg_adv.detach()),
            "ssl_motion_loss": float(loss_ssl_motion.detach()),
            "token_acc": float(tok_acc),
        }

    def compute_stream_chapter_loss(
        self,
        stream_frames: torch.Tensor,
        boundary_targets: torch.Tensor,
        chapter_spans: list[list[tuple[int, int, torch.Tensor]]],
        label_smoothing: float = 0.04,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-Event Stream Loss: Causal Boundary Head + Chapter Memory Pooling + Chapter Decoder."""
        b, s, t, c, h, w = stream_frames.shape
        flat_frames = stream_frames.reshape(b * s, t, c, h, w)

        enc = self.encode_segment(flat_frames, input_mode=0)
        seg_embeds = enc["seg_embed"].view(b, s, self.cfg.dim)
        motion_stats = enc["motion_stats"].view(b, s, 4)
        mem_tokens = enc["mem_tokens"].view(b, s, -1, self.cfg.dim)

        bnd_out = self.stream_boundary(seg_embeds, motion_stats)
        b_logits = bnd_out["boundary_logits"].float()
        b_tgts = boundary_targets.float()

        loss_act = F.binary_cross_entropy_with_logits(b_logits[..., 0], b_tgts[..., 0])
        loss_start = sigmoid_focal_loss_pure(b_logits[..., 1], b_tgts[..., 1], alpha=0.50, gamma=2.0).mean()
        loss_end = sigmoid_focal_loss_pure(b_logits[..., 2], b_tgts[..., 2], alpha=0.50, gamma=2.0).mean()
        loss_shift = sigmoid_focal_loss_pure(b_logits[..., 3], b_tgts[..., 3], alpha=0.50, gamma=2.0).mean()
        # Intra-chapter continuity regularizer: suppress false shift/end spikes inside active ongoing chapters
        non_end = (1.0 - b_tgts[..., 2]).clamp_min(0.0) * b_tgts[..., 0]
        non_shift = (1.0 - b_tgts[..., 3]).clamp_min(0.0) * b_tgts[..., 0]
        p_end = torch.sigmoid(b_logits[..., 2])
        p_shift = torch.sigmoid(b_logits[..., 3])
        loss_cont = (
            non_shift * F.relu(p_shift - 0.28).pow(2) + non_end * F.relu(p_end - 0.32).pow(2)
        ).mean()
        loss_boundary = 0.85 * loss_act + 1.35 * (loss_start + loss_end + loss_shift) + 0.55 * loss_cont

        if s > 1:
            cos_d = bnd_out["cos_dist"][:, 1:].float()
            is_shift_gt = (b_tgts[:, 1:, 3] > 0.5).float()
            same_loss = (1.0 - is_shift_gt) * cos_d
            diff_loss = is_shift_gt * (0.45 - cos_d).clamp_min(0.0)
            loss_coherence = (same_loss + 2.0 * diff_loss).mean()
        else:
            loss_coherence = stream_frames.new_tensor(0.0, dtype=torch.float32)

        chap_mems: list[torch.Tensor] = []
        chap_vis_vecs: list[torch.Tensor] = []
        chap_toks: list[torch.Tensor] = []
        stream_ctx = bnd_out["stream_ctx"]

        for bi in range(b):
            for seg_s, seg_e, tok_1d in chapter_spans[bi]:
                seg_s = max(0, min(s - 1, int(seg_s)))
                seg_e = max(seg_s, min(s - 1, int(seg_e)))
                slice_mems = [mem_tokens[bi, si] for si in range(seg_s, seg_e + 1)]
                ctx_slice = stream_ctx[bi, seg_s : seg_e + 1]
                pooled_mem = self._pool_chapter_memory(slice_mems, ctx_slice, capacity=self.cfg.memory_capacity)
                chap_mems.append(pooled_mem)
                w_a = torch.softmax(self.chapter_pool_attn(pooled_mem).float().squeeze(-1), dim=0)
                pooled_vec = (pooled_mem.float() * w_a.unsqueeze(-1)).sum(dim=0).to(dtype=pooled_mem.dtype)
                chap_vis_vecs.append(self.stream_boundary.chapter_contrast_proj(pooled_vec))
                chap_toks.append(tok_1d)

        if chap_mems:
            cmem_t = torch.stack(chap_mems, dim=0)
            cvis_t = torch.stack(chap_vis_vecs, dim=0)
            ctok_t = torch.stack(chap_toks, dim=0).to(stream_frames.device)

            chap_lg = self.decoder.forward_logits(cmem_t, ctok_t[:, :-1], mode_id=2).float()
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
            same_chap = (ctok_t.unsqueeze(1) == ctok_t.unsqueeze(0)).all(dim=-1)
            loss_chap_nce = compute_symmetric_infonce_pure(
                cvis_t, ctxt_emb, self.logit_scale, same_caption_mask=same_chap
            )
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
    def _infer_graphed_greedy(
        self,
        frames: torch.Tensor,
        mode_vec: torch.Tensor,
        max_len: int,
    ) -> dict[str, torch.Tensor]:
        """Replay cached `torch.cuda.CUDAGraph` with fused post-processing (single D2H sync, `<20ms`)."""
        amp_enabled = torch.is_autocast_enabled("cuda")
        amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else frames.dtype
        key = (
            tuple(frames.shape),
            frames.dtype,
            frames.device,
            max_len,
            amp_enabled,
            amp_dtype,
        )

        def _post_pack(enc_d: dict[str, torch.Tensor], gen_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Pack all float outputs [count_probs(2), spans(2), roi_box(4), roi_all(8), stats(4)] -> (B, 20)
            c_prob = enc_d["count_logits"].float().softmax(dim=-1)
            f_pack = torch.cat(
                [
                    c_prob,
                    enc_d["spans"].float(),
                    enc_d["roi_boxes"].float(),
                    enc_d["roi_boxes_all"].float().flatten(1),
                    enc_d["motion_stats"].float(),
                ],
                dim=-1,
            )
            # Pack all int outputs [blank(1), verb_top(3), obj_top(3), gen_tokens(max_len)] -> (B, 7 + max_len)
            v_top = enc_d["verb_logits"].float().topk(3, dim=-1).indices
            o_top = enc_d["object_logits"].float().topk(3, dim=-1).indices
            i_pack = torch.cat(
                [enc_d["blank_mask"].long().unsqueeze(-1), v_top, o_top, gen_d],
                dim=-1,
            )
            return f_pack, i_pack

        entry = self._cuda_graph_cache.get(key)
        if entry is None:
            static_frames = torch.empty_like(frames)
            static_modes = torch.empty_like(mode_vec)
            static_frames.copy_(frames)
            static_modes.copy_(mode_vec)
            s = torch.cuda.Stream(device=frames.device)
            s.wait_stream(torch.cuda.current_stream(device=frames.device))
            with torch.cuda.stream(s), torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=amp_enabled, cache_enabled=False
            ):
                for _ in range(2):
                    enc_w = self.encode_segment(static_frames, input_mode=static_modes)
                    gen_w = self.decoder._greedy_decode_tensors(
                        enc_w["rich_tokens"], static_modes, max_len=max_len, allow_early_stop_sync=False
                    )
                    _ = _post_pack(enc_w, gen_w)
            torch.cuda.current_stream(device=frames.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=amp_enabled, cache_enabled=False
            ):
                enc_g = self.encode_segment(static_frames, input_mode=static_modes)
                gen_g = self.decoder._greedy_decode_tensors(
                    enc_g["rich_tokens"], static_modes, max_len=max_len, allow_early_stop_sync=False
                )
                f_pack_g, i_pack_g = _post_pack(enc_g, gen_g)
            entry = {
                "graph": g,
                "frames": static_frames,
                "modes": static_modes,
                "mem_tokens": enc_g["mem_tokens"],
                "mem_weights": enc_g["mem_weights"],
                "f_pack": f_pack_g,
                "i_pack": i_pack_g,
            }
            self._cuda_graph_cache[key] = entry
        else:
            entry["frames"].copy_(frames)
            entry["modes"].copy_(mode_vec)

        entry["graph"].replay()
        return entry

    def _build_dynamic_token_bias(
        self,
        vocab: Any,
        object_logits: torch.Tensor,
        *,
        suppress_hazards: bool = True,
        penalty: float = -6.0,
    ) -> torch.Tensor | None:
        if not hasattr(vocab, "id_to_bytes") or len(vocab) > self.vocab_size:
            return None
        b = object_logits.shape[0]
        device = object_logits.device
        tables = build_bpe_grounding_tables(vocab, device)
        bias = torch.zeros((b, self.vocab_size), device=device, dtype=torch.float32)
        if len(vocab) < self.vocab_size:
            bias[:, len(vocab) :] = -1e9
        haz_ids = tables["hazard_ids"]
        if suppress_hazards and haz_ids.numel() > 0:
            bias[:, haz_ids] = -1e4
        bpe_tids = tables["bpe_tids"]
        if bpe_tids.numel() > 0:
            o_probs = object_logits.float().sigmoid()
            low_mask = o_probs[:, tables["obj_indices"]] < tables["obj_gates"].unsqueeze(0)
            pen_vals = torch.where(
                low_mask,
                torch.full_like(low_mask, float(penalty), dtype=torch.float32),
                torch.zeros_like(low_mask, dtype=torch.float32),
            )
            bias.scatter_add_(1, bpe_tids.unsqueeze(0).expand(b, -1), pen_vals)
        return bias

    def _finalize_grounded_text(
        self,
        raw_cap: str,
        verb_probs: list[float],
        obj_probs: list[float],
        *,
        input_mode: int = 0,
        normalize_actor_prefix: bool = True,
    ) -> tuple[str, bool, str]:
        ok, reason = verify_caption_grounding(raw_cap, verb_probs, obj_probs)
        if ok:
            cleaned = clean_english_caption(raw_cap, normalize_actor_prefix=normalize_actor_prefix)
            if cleaned and cleaned.lower() != "silence":
                return cleaned, True, "ok"
        fb = build_grounded_english_fallback(verb_probs, obj_probs, input_mode=input_mode)
        return fb, False, reason

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        vocab: Any,
        beam_size: int = 1,
        max_words: int | None = None,
        act_threshold: float = 0.45,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
        input_mode: torch.Tensor | int = 0,
        grounded_decode: bool = False,
    ) -> list[dict[str, Any]]:
        """Drop-in single-segment causal inference supporting `input_mode` (0=full_frame, 1=person_crop)."""
        self.eval()
        b = frames.shape[0]
        max_len = min(self.max_words - 2, int(max_words or (self.max_words - 2)))
        if (
            (not self.training)
            and (not grounded_decode)
            and frames.is_cuda
            and beam_size <= 1
            and prev_memory is None
            and prev_weights is None
            and b <= 8
        ):
            with torch.inference_mode(False):
                if isinstance(input_mode, int):
                    mode_vec = torch.full((b,), int(input_mode), device=frames.device, dtype=torch.long)
                else:
                    mode_vec = input_mode.detach().to(device=frames.device, dtype=torch.long).view(b)
                entry = self._infer_graphed_greedy(frames.detach(), mode_vec, max_len=max_len)
                self._last_memory = (entry["mem_tokens"], entry["mem_weights"])
                f_rows = entry["f_pack"].cpu().tolist()
                i_rows = entry["i_pack"].cpu().tolist()

            results: list[dict[str, Any]] = []
            for i in range(b):
                fr = f_rows[i]
                ir = i_rows[i]
                is_blank = bool(ir[0])
                sil_p = 1.0 if is_blank else float(fr[0])
                act_p = 0.0 if is_blank else float(fr[1])
                is_sil = is_blank or (act_p < act_threshold)
                if is_sil:
                    cap = ""
                else:
                    tok_row = ir[7:]
                    if 2 in tok_row:
                        tok_row = tok_row[: tok_row.index(2)]
                    cap = vocab.decode(tok_row)
                    if not cap.strip():
                        is_sil = True
                results.append(
                    {
                        "is_silence": is_sil,
                        "caption": "silence" if is_sil else cap,
                        "active_prob": act_p,
                        "silence_prob": sil_p,
                        "span": [round(float(fr[2]), 3), round(float(fr[3]), 3)],
                        "roi_box": [round(float(v), 4) for v in fr[4:8]],
                        "roi_boxes_all": [
                            [round(float(v), 4) for v in fr[8:12]],
                            [round(float(v), 4) for v in fr[12:16]],
                        ],
                        "motion_stats": [round(float(v), 4) for v in fr[16:20]],
                        "top_verbs": [CORE_VERBS[j] for j in ir[1:4]],
                        "top_objects": [CORE_OBJECTS[j] for j in ir[4:7]],
                    }
                )
            return results

        if isinstance(input_mode, int):
            mode_vec = torch.full((b,), int(input_mode), device=frames.device, dtype=torch.long)
        else:
            mode_vec = input_mode.to(device=frames.device, dtype=torch.long).view(b)
        enc = self.encode_segment(
            frames, input_mode=mode_vec, prev_memory=prev_memory, prev_weights=prev_weights
        )
        self._last_memory = (enc["mem_tokens"], enc["mem_weights"])
        count_probs_t = enc["count_logits"].float().softmax(dim=-1)
        blank_t = enc["blank_mask"]
        act_mask_infer = (count_probs_t[:, 1] >= act_threshold) & (~blank_t)
        active_indices = torch.nonzero(act_mask_infer, as_tuple=False).squeeze(-1).cpu().tolist()
        decoded_map: dict[int, str] = {}
        if active_indices:
            act_mem = enc["rich_tokens"][act_mask_infer]
            act_modes = mode_vec[act_mask_infer]
            tok_bias = (
                self._build_dynamic_token_bias(vocab, enc["object_logits"][act_mask_infer])
                if grounded_decode
                else None
            )
            caps = self.decoder.generate(
                act_mem,
                vocab,
                mode_id=act_modes,
                beam_size=beam_size,
                max_words=max_words,
                token_logit_bias=tok_bias,
            )
            for idx, cap in zip(active_indices, caps):
                decoded_map[idx] = str(cap)

        # Single fused host transfer after GPU decoding
        count_probs = count_probs_t.cpu().tolist()
        blank_flags = blank_t.cpu().tolist()
        spans_all = enc["spans"].float().cpu().tolist()
        roi_boxes = enc["roi_boxes"].float().cpu().tolist()
        roi_boxes_all = enc["roi_boxes_all"].float().cpu().tolist()
        stats_all = enc["motion_stats"].float().cpu().tolist()
        v_probs_t = enc["verb_logits"].float().sigmoid()
        o_probs_t = enc["object_logits"].float().sigmoid()
        v_top = v_probs_t.topk(5, dim=-1)
        o_top = o_probs_t.topk(5, dim=-1)
        verb_top = v_top.indices.cpu().tolist()
        verb_val = v_top.values.cpu().tolist()
        obj_top = o_top.indices.cpu().tolist()
        obj_val = o_top.values.cpu().tolist()
        v_full_cpu = v_probs_t.cpu().tolist() if grounded_decode else None
        o_full_cpu = o_probs_t.cpu().tolist() if grounded_decode else None
        modes_cpu = mode_vec.cpu().tolist() if grounded_decode else None

        results: list[dict[str, Any]] = []
        for i in range(b):
            is_blank = bool(blank_flags[i])
            sil_p = 1.0 if is_blank else float(count_probs[i][0])
            act_p = 0.0 if is_blank else float(count_probs[i][1])
            is_sil = is_blank or (act_p < act_threshold)
            raw_cap = "" if is_sil else decoded_map.get(i, "")
            cap = raw_cap
            cap_grounded = True
            if not is_sil and grounded_decode and v_full_cpu is not None and o_full_cpu is not None:
                m_i = int(modes_cpu[i]) if modes_cpu is not None else 0
                cap, cap_grounded, _ = self._finalize_grounded_text(
                    raw_cap, v_full_cpu[i], o_full_cpu[i], input_mode=m_i
                )
            if not cap.strip():
                is_sil = True
            results.append(
                {
                    "is_silence": is_sil,
                    "caption": "silence" if is_sil else cap,
                    "raw_unverified_caption": "silence" if is_sil else raw_cap,
                    "caption_grounded": cap_grounded,
                    "active_prob": act_p,
                    "silence_prob": sil_p,
                    "span": [round(float(spans_all[i][0]), 3), round(float(spans_all[i][1]), 3)],
                    "roi_box": [round(float(v), 4) for v in roi_boxes[i]],
                    "roi_boxes_all": [[round(float(v), 4) for v in bx] for bx in roi_boxes_all[i]],
                    "motion_stats": [round(float(v), 4) for v in stats_all[i]],
                    "top_verbs": [CORE_VERBS[j] for j in verb_top[i][:3]],
                    "top_objects": [CORE_OBJECTS[j] for j in obj_top[i][:3]],
                    "top_verbs_scored": [
                        {"label": CORE_VERBS[j], "prob": round(float(p), 4)}
                        for j, p in zip(verb_top[i], verb_val[i])
                    ],
                    "top_objects_scored": [
                        {"label": CORE_OBJECTS[j], "prob": round(float(p), 4)}
                        for j, p in zip(obj_top[i], obj_val[i])
                    ],
                }
            )
        return results

    @torch.no_grad()
    def record_chapter_step(
        self,
        frames_8f: torch.Tensor,
        state: OnlineV2StreamState,
        input_mode: int = 0,
    ) -> None:
        """Append one causal segment's visual tokens to the active chapter memory (`[start_sec, end_sec)`)."""
        self.eval()
        enc = self.encode_segment(
            frames_8f,
            input_mode=input_mode,
            prev_memory=state.mem_tokens,
            prev_weights=state.mem_weights,
        )
        state.mem_tokens = enc["mem_tokens"].detach()
        state.mem_weights = enc["mem_weights"].detach()
        state.chapter_rich_tokens.append(enc["mem_tokens"][0].detach())
        state.chapter_seg_embeds.append(enc["seg_embed"][0].detach())

    @torch.no_grad()
    def step_causal_stream(
        self,
        frames_8f: torch.Tensor,
        state: OnlineV2StreamState,
        vocab: Any,
        beam_size: int = 1,
        act_threshold: float = 0.45,
        max_words: int = 36,
        input_mode: int = 0,
        record_chapter: bool = True,
        grounded_decode: bool = True,
    ) -> dict[str, Any]:
        """Execute ONE strictly causal live-stream step (`100%` drop-in for `ai_engine.py`)."""
        self.eval()
        enc = self.encode_segment(
            frames_8f,
            input_mode=input_mode,
            prev_memory=state.mem_tokens,
            prev_weights=state.mem_weights,
        )
        state.mem_tokens = enc["mem_tokens"].detach()
        state.mem_weights = enc["mem_weights"].detach()

        seg_e = enc["seg_embed"][0].detach()
        m_stat = enc["motion_stats"][0].detach()
        state.seg_embeds.append(seg_e)
        state.motion_stats.append(m_stat)
        if len(state.seg_embeds) > state.max_history:
            state.seg_embeds.pop(0)
            state.motion_stats.pop(0)

        if record_chapter:
            state.chapter_rich_tokens.append(enc["mem_tokens"][0].detach())
            state.chapter_seg_embeds.append(seg_e)

        seg_seq = torch.stack(state.seg_embeds, dim=0).unsqueeze(0)
        stat_seq = torch.stack(state.motion_stats, dim=0).unsqueeze(0)
        bnd = self.stream_boundary(seg_seq, stat_seq)
        probs = torch.sigmoid(bnd["boundary_logits"][0, -1].float()).cpu().tolist()
        b_active_p, start_p, end_p, shift_p = [float(x) for x in probs]

        is_blank = bool(enc["blank_mask"][0].item())
        clip_probs = enc["count_logits"][0].float().softmax(dim=-1).cpu().tolist()
        clip_act_p = float(clip_probs[1])
        act_p = 0.0 if is_blank else (0.65 * clip_act_p + 0.35 * b_active_p)
        sil_p = 1.0 - act_p
        boundary_p = max(end_p, shift_p)

        v_probs_1d = enc["verb_logits"][0].float().sigmoid()
        o_probs_1d = enc["object_logits"][0].float().sigmoid()
        v_full_list = v_probs_1d.cpu().tolist()
        o_full_list = o_probs_1d.cpu().tolist()

        raw_unverified = "silence"
        cap_grounded = True
        if is_blank or act_p < act_threshold:
            is_sil = True
            caption = "silence"
        else:
            tok_bias = self._build_dynamic_token_bias(vocab, enc["object_logits"]) if grounded_decode else None
            raw_unverified = str(
                self.decoder.generate(
                    enc["rich_tokens"],
                    vocab,
                    mode_id=int(input_mode),
                    beam_size=beam_size,
                    max_words=max_words,
                    token_logit_bias=tok_bias,
                )[0]
            )
            if grounded_decode:
                caption, cap_grounded, _ = self._finalize_grounded_text(
                    raw_unverified, v_full_list, o_full_list, input_mode=int(input_mode)
                )
            else:
                caption = raw_unverified
            is_sil = not caption.strip()
            if is_sil:
                caption = "silence"

        span = enc["spans"][0].float().cpu().tolist()
        v_top = v_probs_1d.topk(5)
        o_top = o_probs_1d.topk(5)
        verb_idx = v_top.indices.cpu().tolist()
        verb_val = v_top.values.cpu().tolist()
        obj_idx = o_top.indices.cpu().tolist()
        obj_val = o_top.values.cpu().tolist()
        return {
            "is_silence": is_sil,
            "caption": caption,
            "raw_unverified_caption": raw_unverified,
            "caption_grounded": cap_grounded,
            "active_prob": round(act_p, 4),
            "silence_prob": round(sil_p, 4),
            "start_prob": round(start_p, 4),
            "end_prob": round(end_p, 4),
            "shift_prob": round(shift_p, 4),
            "boundary_prob": round(boundary_p, 4),
            "span": [round(float(span[0]), 3), round(float(span[1]), 3)],
            "roi_box": [round(float(v), 4) for v in enc["roi_boxes"][0].float().cpu().tolist()],
            "roi_boxes_all": [[round(float(v), 4) for v in bx] for bx in enc["roi_boxes_all"][0].float().cpu().tolist()],
            "motion_stats": [round(float(v), 4) for v in m_stat.float().cpu().tolist()],
            "top_verbs": [CORE_VERBS[j] for j in verb_idx[:3]],
            "top_objects": [CORE_OBJECTS[j] for j in obj_idx[:3]],
            "top_verbs_scored": [
                {"label": CORE_VERBS[j], "prob": round(float(p), 4)} for j, p in zip(verb_idx, verb_val)
            ],
            "top_objects_scored": [
                {"label": CORE_OBJECTS[j], "prob": round(float(p), 4)} for j, p in zip(obj_idx, obj_val)
            ],
        }

    @torch.no_grad()
    def decode_chapter_from_state(
        self,
        state: OnlineV2StreamState,
        vocab: Any,
        beam_size: int = 3,
        max_words: int = 40,
        grounded_decode: bool = True,
    ) -> str:
        self.eval()
        if not state.chapter_rich_tokens:
            return ""
        ctx_t = torch.stack(state.chapter_seg_embeds, dim=0) if state.chapter_seg_embeds else None
        pooled_2d = self._pool_chapter_memory(
            state.chapter_rich_tokens, ctx_t, capacity=self.cfg.memory_capacity
        )
        pooled = pooled_2d.unsqueeze(0)
        if not grounded_decode or ctx_t is None:
            return str(self.decoder.generate(pooled, vocab, mode_id=2, beam_size=beam_size, max_words=max_words)[0])

        head_dt = (
            pooled.dtype
            if (pooled.is_cuda and torch.is_autocast_enabled("cuda"))
            else self.object_head.weight.dtype
        )
        chap_seg_mean = ctx_t.float().mean(dim=0, keepdim=True).to(dtype=head_dt)
        chap_obj_logits = self.object_head(chap_seg_mean)
        chap_verb_logits = self.verb_head(chap_seg_mean)
        tok_bias = self._build_dynamic_token_bias(vocab, chap_obj_logits)

        cand_lists = self.decoder.generate(
            pooled,
            vocab,
            mode_id=2,
            beam_size=max(1, int(beam_size)),
            max_words=max_words,
            token_logit_bias=tok_bias,
            return_candidates=True,
        )
        cands = cand_lists[0] if cand_lists else []
        v_probs = chap_verb_logits[0].float().sigmoid().cpu().tolist()
        o_probs = chap_obj_logits[0].float().sigmoid().cpu().tolist()

        w_a = torch.softmax(self.chapter_pool_attn(pooled_2d).float().squeeze(-1), dim=0)
        pooled_vec = (pooled_2d.float() * w_a.unsqueeze(-1)).sum(dim=0).to(dtype=pooled_2d.dtype)
        chap_vis_n = F.normalize(self.stream_boundary.chapter_contrast_proj(pooled_vec).float(), dim=-1)

        best_verified: tuple[float, str] | None = None
        for norm_lp, tok_ids, raw_txt in cands:
            ok, _ = verify_caption_grounding(raw_txt, v_probs, o_probs)
            if not ok:
                continue
            cleaned = clean_english_caption(raw_txt, normalize_actor_prefix=True)
            if not cleaned or cleaned.lower() == "silence":
                continue
            t_in = torch.tensor([tok_ids + [2]], dtype=torch.long, device=pooled.device)
            txt_n = F.normalize(self.decoder.encode_text_contrast(t_in)[0].float(), dim=-1)
            nce_cos = float((chap_vis_n * txt_n).sum().item())
            score = float(norm_lp) + 0.45 * nce_cos
            if best_verified is None or score > best_verified[0]:
                best_verified = (score, cleaned)

        if best_verified is not None:
            return best_verified[1]
        return build_grounded_english_fallback(v_probs, o_probs, input_mode=0)

    @torch.no_grad()
    def predict_stream_chapters(
        self,
        stream_frames: torch.Tensor,
        segment_times: list[tuple[float, float]],
        vocab: Any,
        boundary_thresh: float = 0.42,
        active_thresh: float = 0.42,
        beam_size: int = 1,
        min_chapter_segs: int = 3,
        silence_hysteresis: int = 2,
        merge_dup_jaccard: float = 0.72,
        max_history: int = 16,
    ) -> dict[str, Any]:
        """Strictly causal multi-segment inference with sliding-window RoPE, hysteresis & dedup."""
        self.eval()
        s = stream_frames.shape[0]
        enc = self.encode_segment(stream_frames, input_mode=0)
        seg_embeds = enc["seg_embed"].unsqueeze(0)
        motion_stats = enc["motion_stats"].unsqueeze(0)
        mem_tokens = enc["mem_tokens"]
        clip_act_probs = enc["count_logits"].float().softmax(dim=-1)[:, 1].cpu().tolist()

        win_h = max(4, int(max_history))
        if s <= win_h:
            bnd = self.stream_boundary(seg_embeds, motion_stats)
            b_probs = torch.sigmoid(bnd["boundary_logits"][0].float()).cpu().tolist()
            stream_ctx = bnd["stream_ctx"][0]
        else:
            # Causal Sliding-Window evaluation (matches `step_causal_stream` & prevents RoPE extrapolation > 16!)
            b_probs = []
            ctx_rows: list[torch.Tensor] = []
            for si in range(s):
                w0 = max(0, si - win_h + 1)
                bnd_step = self.stream_boundary(seg_embeds[:, w0 : si + 1], motion_stats[:, w0 : si + 1])
                b_probs.append(torch.sigmoid(bnd_step["boundary_logits"][0, -1].float()).cpu().tolist())
                ctx_rows.append(bnd_step["stream_ctx"][0, -1])
            stream_ctx = torch.stack(ctx_rows, dim=0)

        pred_boundaries: list[float] = []
        pred_chapters: list[dict[str, Any]] = []
        step_outputs: list[dict[str, Any]] = []

        min_segs = max(1, int(min_chapter_segs))
        sil_hyst = max(1, int(silence_hysteresis))
        open_start_idx: int | None = None
        inactive_streak = 0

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
                inactive_streak = 0
                if is_act or st_p >= boundary_thresh:
                    open_start_idx = si
                    if si > 0:
                        pred_boundaries.append(t0)
            else:
                dur_segs = si - open_start_idx
                inactive_streak = 0 if is_act else (inactive_streak + 1)
                should_close = False
                reopen_here = False
                if sh_p >= boundary_thresh and dur_segs >= min_segs:
                    should_close = True
                    reopen_here = is_act
                elif (en_p >= boundary_thresh or inactive_streak >= sil_hyst) and dur_segs >= min_segs:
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
                        slice_mems, stream_ctx[open_start_idx : ch_end_idx + 1], capacity=self.cfg.memory_capacity
                    ).unsqueeze(0)
                    cap = self.decoder.generate(pooled, vocab, mode_id=2, beam_size=beam_size, max_words=40)[0]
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
                    inactive_streak = 0

        if open_start_idx is not None:
            ch_t0 = float(segment_times[open_start_idx][0])
            ch_t1 = float(segment_times[s - 1][1])
            slice_mems = [mem_tokens[k] for k in range(open_start_idx, s)]
            pooled = self._pool_chapter_memory(
                slice_mems, stream_ctx[open_start_idx:s], capacity=self.cfg.memory_capacity
            ).unsqueeze(0)
            cap = self.decoder.generate(pooled, vocab, mode_id=2, beam_size=beam_size, max_words=40)[0]
            pred_chapters.append(
                {
                    "start": ch_t0,
                    "end": ch_t1,
                    "seg_start": open_start_idx,
                    "seg_end": s - 1,
                    "caption": cap,
                }
            )

        # Merge adjacent near-duplicate chapters to prevent over-segmentation
        if merge_dup_jaccard > 0.0 and len(pred_chapters) > 1:
            merged_chapters: list[dict[str, Any]] = [pred_chapters[0]]
            for ch in pred_chapters[1:]:
                prev = merged_chapters[-1]
                gap = float(ch["start"]) - float(prev["end"])
                tok_a = {w for w in str(prev["caption"]).lower().split() if len(w) > 1}
                tok_b = {w for w in str(ch["caption"]).lower().split() if len(w) > 1}
                jac = (len(tok_a & tok_b) / len(tok_a | tok_b)) if (tok_a and tok_b) else (1.0 if not tok_a and not tok_b else 0.0)
                if gap <= 4.0 and jac >= merge_dup_jaccard:
                    prev["end"] = ch["end"]
                    prev["seg_end"] = ch["seg_end"]
                    if len(str(ch["caption"])) > len(str(prev["caption"])):
                        prev["caption"] = ch["caption"]
                else:
                    merged_chapters.append(ch)
            pred_chapters = merged_chapters

        dedup_b: list[float] = []
        for b_t in sorted(pred_boundaries):
            if not dedup_b or (b_t - dedup_b[-1]) >= 1.5:
                dedup_b.append(round(b_t, 2))

        return {
            "boundaries": dedup_b,
            "chapters": pred_chapters,
            "steps": step_outputs,
        }


def build_v2_purescratch_model(
    cfg: OnlineLVCV2Config | None = None,
    vocab_size: int = 3072,
    dim: int = 384,
    seed: int = 17,
) -> OnlineLVCV2PureScratch:
    """Instantiate a 100% Pure-PyTorch random-init `OnlineLVCV2PureScratch` model."""
    torch.manual_seed(seed)
    c = cfg or OnlineLVCV2Config(vocab_size=vocab_size, dim=dim, seed=seed)
    return OnlineLVCV2PureScratch(c)
