"""E8 decoding-only controls for non-prefix C1: byte-level train-vocab constraint, no-repeat n-gram, beam search.

Reuses C1 model/data/inference primitives without modifying them. Strict causality is preserved because each
emission window still uses only frames with pts <= emit_time via `window_features`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch

from online_lvc_pt.c1_data import (
    DELTA_SEC,
    FeatureBank,
    lattice_elapsed,
    segment_windows,
    window_features,
)
from online_lvc_pt.c1_infer import DEFAULT_BATCH, pad_windows
from online_lvc_pt.c1_model import NEVER_GENERATE, PAD_ID, C1Captioner
from online_lvc_v2.bpe import _pretokenize_words


def build_train_vocab(ann: dict[str, dict], train_ids: Iterable[str]) -> set[bytes]:
    """Collect the set of `_pretokenize_words` byte pieces from train video captions only."""
    pieces: set[bytes] = set()
    for vid in train_ids:
        entry = ann.get(vid)
        if entry is None:
            continue
        for sent in entry.get("sentences", ()):
            pieces.update(_pretokenize_words(sent))
    return pieces


def vocab_sha256(pieces: Iterable[bytes]) -> str:
    """Deterministic SHA-256 hex digest of a piece vocabulary."""
    h = hashlib.sha256()
    for piece in sorted(set(pieces)):
        h.update(piece)
        h.update(b"\n")
    return h.hexdigest()


def save_train_vocab(pieces: set[bytes], path: Path) -> dict[str, object]:
    """Write train vocabulary pieces next to eval outputs with size and sha256."""
    ordered = sorted(pieces)
    digest = vocab_sha256(ordered)
    payload = {
        "size": len(ordered),
        "sha256": digest,
        "pieces": [p.decode("utf-8") for p in ordered],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"path": str(path), "size": len(ordered), "sha256": digest}


def load_train_vocab(path: Path) -> tuple[set[bytes], dict[str, object]]:
    """Load a saved train vocabulary JSON and verify its piece count and SHA-256."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    pieces = {str(p).encode("utf-8") for p in payload["pieces"]}
    digest = vocab_sha256(pieces)
    expected_sha = payload.get("sha256")
    if expected_sha and expected_sha != digest:
        raise ValueError(f"train_vocab sha256 mismatch for {path}: expected {expected_sha}, got {digest}")
    expected_size = payload.get("size")
    if expected_size is not None and int(expected_size) != len(pieces):
        raise ValueError(f"train_vocab size mismatch for {path}: expected {expected_size}, got {len(pieces)}")
    return pieces, {"path": str(path), "size": len(pieces), "sha256": digest}


class VocabConstraint:
    """Byte-level prefix constraint restricting BPE decoding to pieces present in the train vocabulary."""

    def __init__(self, bpe: object, train_pieces: Iterable[bytes]) -> None:
        self.vocab_size = len(bpe)  # type: ignore[arg-type]
        self.eos_id = int(bpe.eos_id)  # type: ignore[attr-defined]
        self.id_to_bytes: dict[int, bytes] = {
            int(k): bytes(v) for k, v in bpe.id_to_bytes.items()  # type: ignore[attr-defined]
        }
        self.complete: frozenset[bytes] = frozenset(p for p in train_pieces if p)
        self.prefixes: frozenset[bytes] = frozenset(
            p[:k] for p in self.complete for k in range(1, len(p) + 1)
        )
        self.strict_prefixes: frozenset[bytes] = frozenset(
            p[:k] for p in self.complete for k in range(1, len(p))
        )
        self.punct_prefixes: frozenset[bytes] = frozenset(
            p[:k] for p in self.complete if not p.startswith(b" ") for k in range(1, len(p) + 1)
        )
        self._has_space_pieces = any(p.startswith(b" ") for p in self.complete)
        self._next_bytes: dict[bytes, set[int]] = self._build_next_bytes()
        self._cont_by_byte: dict[int, list[tuple[int, bytes]]] = self._build_cont_index()
        self._empty_mask = self._build_empty_mask()
        self._complete_start_mask = self._build_complete_start_mask()
        self._mask_cache: dict[bytes, torch.Tensor] = {b"": self._empty_mask}

    def _valid_token_items(self) -> list[tuple[int, bytes]]:
        blocked = set(NEVER_GENERATE) | {self.eos_id}
        return [
            (tid, tb)
            for tid, tb in self.id_to_bytes.items()
            if 0 <= tid < self.vocab_size and tid not in blocked and tb
        ]

    def _build_next_bytes(self) -> dict[bytes, set[int]]:
        nxt: dict[bytes, set[int]] = defaultdict(set)
        for piece in self.complete:
            for k in range(1, len(piece)):
                nxt[piece[:k]].add(piece[k])
        return dict(nxt)

    def _build_cont_index(self) -> dict[int, list[tuple[int, bytes]]]:
        idx: dict[int, list[tuple[int, bytes]]] = defaultdict(list)
        for tid, tb in self._valid_token_items():
            if not tb.startswith(b" "):
                idx[tb[0]].append((tid, tb))
        return dict(idx)

    def _build_empty_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        for tid, tb in self._valid_token_items():
            if (not self._has_space_pieces or tb.startswith(b" ")) and tb in self.prefixes:
                mask[tid] = True
        mask[self.eos_id] = True
        return mask

    def _build_complete_start_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        for tid, tb in self._valid_token_items():
            if tb.startswith(b" "):
                if tb in self.prefixes:
                    mask[tid] = True
            elif tb in self.punct_prefixes:
                mask[tid] = True
        mask[self.eos_id] = True
        return mask

    def is_complete(self, state: bytes) -> bool:
        return state == b"" or state in self.complete

    def allowed_mask(self, state: bytes) -> torch.Tensor:
        """Return cached CPU bool mask [vocab_size] of allowed next tokens for `state`."""
        cached = self._mask_cache.get(state)
        if cached is not None:
            return cached
        is_comp = state in self.complete
        if is_comp and state not in self.strict_prefixes:
            self._mask_cache[state] = self._complete_start_mask
            return self._complete_start_mask
        mask = (
            self._complete_start_mask.clone()
            if is_comp
            else torch.zeros(self.vocab_size, dtype=torch.bool)
        )
        for byte_val in self._next_bytes.get(state, ()):
            for tid, tb in self._cont_by_byte.get(byte_val, ()):
                if (state + tb) in self.prefixes:
                    mask[tid] = True
        self._mask_cache[state] = mask
        return mask

    def batch_mask(self, states: list[bytes], device: torch.device | str) -> torch.Tensor:
        return torch.stack([self.allowed_mask(s) for s in states], dim=0).to(device)

    def advance(self, state: bytes, token_id: int) -> bytes:
        """Advance current unfinished piece bytes after emitting `token_id`."""
        if token_id == self.eos_id or token_id in NEVER_GENERATE:
            return b""
        tb = self.id_to_bytes.get(token_id, b"")
        if not tb or tb.startswith(b" "):
            return tb
        if state and (state + tb) in self.prefixes:
            return state + tb
        return tb


@dataclass(frozen=True)
class DecodingConfig:
    beam: int = 1
    length_penalty: float = 1.0
    no_repeat: int = 0
    constraint: VocabConstraint | None = None
    max_len: int | None = None


def banned_ngram_tokens(tokens: list[int], n: int) -> set[int]:
    """Token ids whose emission after `tokens` (excluding BOS) would repeat an existing n-gram."""
    if n <= 0:
        return set()
    if n == 1:
        return set(tokens)
    if len(tokens) < n:
        return set()
    prefix = tokens[-(n - 1):]
    banned: set[int] = set()
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n - 1] == prefix:
            banned.add(tokens[i + n - 1])
    return banned


def _apply_step_masks(
    scores: torch.Tensor,
    histories: list[list[int]],
    states: list[bytes],
    active_rows: list[int],
    eos: int,
    constraint: VocabConstraint | None,
    no_repeat: int,
    stats: dict[str, int] | None,
) -> torch.Tensor:
    """Apply NEVER_GENERATE, vocabulary constraint, and no-repeat n-gram masks with EOS fallback."""
    neg_inf = float("-inf")
    if constraint is None and no_repeat <= 0:
        masked = scores.clone()
        masked[:, list(NEVER_GENERATE)] = neg_inf
        return masked

    if constraint is not None:
        allowed = constraint.batch_mask(states, scores.device)
    else:
        allowed = torch.ones_like(scores, dtype=torch.bool)
        allowed[:, list(NEVER_GENERATE)] = False

    if no_repeat > 0:
        for idx in active_rows:
            banned = banned_ngram_tokens(histories[idx], no_repeat)
            if banned:
                allowed[idx, list(banned)] = False

    fallbacks = 0
    for idx in active_rows:
        if not bool(allowed[idx].any()):
            allowed[idx, eos] = True
            fallbacks += 1
    if stats is not None and fallbacks:
        stats["fallbacks"] = stats.get("fallbacks", 0) + fallbacks
    return scores.masked_fill(~allowed, neg_inf)


def _trim_incomplete_piece(tokens: list[int], eos: int, constraint: VocabConstraint) -> list[int]:
    """If a constrained sequence stopped at max_len mid-piece without EOS, trim the trailing incomplete piece."""
    if not tokens or eos in tokens[1:]:
        return tokens
    state = b""
    last_complete = 1
    for i, tid in enumerate(tokens[1:], start=1):
        if tid == PAD_ID:
            break
        state = constraint.advance(state, tid)
        if constraint.is_complete(state):
            last_complete = i + 1
    return tokens[:last_complete]


@torch.no_grad()
def decode_greedy(
    model: C1Captioner,
    memory: torch.Tensor,
    mem_mask: torch.Tensor,
    bos: int,
    eos: int,
    max_len: int | None = None,
    constraint: VocabConstraint | None = None,
    no_repeat: int = 0,
    stats: dict[str, int] | None = None,
) -> torch.Tensor:
    """Constrained greedy decoding -> [B, <= max_len] token ids starting with BOS."""
    limit = max_len or model.cfg.max_len
    bsz = memory.shape[0]
    out = torch.full((bsz, 1), bos, dtype=torch.long, device=memory.device)
    done = torch.zeros(bsz, dtype=torch.bool, device=memory.device)
    histories: list[list[int]] = [[] for _ in range(bsz)]
    states: list[bytes] = [b"" for _ in range(bsz)]
    for _ in range(limit - 1):
        step_logits = model.logits(out, memory, mem_mask)[:, -1].float()
        active_rows = [i for i in range(bsz) if not bool(done[i])]
        masked = _apply_step_masks(step_logits, histories, states, active_rows, eos, constraint, no_repeat, stats)
        nxt = masked.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
        out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
        nxt_cpu = nxt.tolist()
        for i in active_rows:
            tid = int(nxt_cpu[i])
            if tid == eos:
                done[i] = True
                states[i] = b""
            else:
                histories[i].append(tid)
                if constraint is not None:
                    states[i] = constraint.advance(states[i], tid)
        if bool(done.all()):
            break
    if constraint is not None and not bool(done.all()):
        out = _pad_trimmed_rows(out, done, eos, constraint)
    return out


def _pad_trimmed_rows(
    out: torch.Tensor, done: torch.Tensor, eos: int, constraint: VocabConstraint
) -> torch.Tensor:
    rows = out.tolist()
    for i, row in enumerate(rows):
        if not bool(done[i]):
            trimmed = _trim_incomplete_piece(row, eos, constraint)
            rows[i] = trimmed + [PAD_ID] * (len(row) - len(trimmed))
    return torch.tensor(rows, dtype=torch.long, device=out.device)


@dataclass
class _Beam:
    tokens: list[int]
    score: float
    state: bytes


def _norm_score(raw_score: float, gen_len: int, length_penalty: float) -> float:
    return raw_score / (max(1, gen_len) ** length_penalty)


def _expand_row_beams(
    beams: list[_Beam],
    top_vals: list[list[float]],
    top_ids: list[list[int]],
    finished: list[tuple[list[int], float]],
    beam_width: int,
    eos: int,
    length_penalty: float,
    constraint: VocabConstraint | None,
    max_gen: int,
) -> list[_Beam]:
    cands: list[tuple[float, int, int]] = []
    for bi, b in enumerate(beams):
        for lp, tid in zip(top_vals[bi], top_ids[bi]):
            if lp == float("-inf"):
                continue
            cands.append((b.score + lp, bi, tid))
    cands.sort(key=lambda x: x[0], reverse=True)
    if beam_width == 1:
        if not cands:
            return []
        score, bi, tid = cands[0]
        src = beams[bi]
        if tid == eos:
            finished.append((src.tokens + [eos], _norm_score(score, len(src.tokens), length_penalty)))
            return []
        nxt_state = constraint.advance(src.state, tid) if constraint is not None else b""
        return [_Beam(src.tokens + [tid], score, nxt_state)]

    next_active: list[_Beam] = []
    for score, bi, tid in cands[: 2 * beam_width]:
        src = beams[bi]
        if tid == eos:
            finished.append((src.tokens + [eos], _norm_score(score, len(src.tokens), length_penalty)))
        elif len(next_active) < beam_width:
            nxt_state = constraint.advance(src.state, tid) if constraint is not None else b""
            next_active.append(_Beam(src.tokens + [tid], score, nxt_state))
    if len(finished) >= beam_width and next_active:
        finished.sort(key=lambda x: x[1], reverse=True)
        worst_top = finished[beam_width - 1][1]
        best_len = max_gen if length_penalty >= 0 else len(next_active[0].tokens)
        if _norm_score(next_active[0].score, best_len, length_penalty) <= worst_top:
            return []
    return next_active


@torch.no_grad()
def decode_beam(
    model: C1Captioner,
    memory: torch.Tensor,
    mem_mask: torch.Tensor,
    bos: int,
    eos: int,
    max_len: int | None = None,
    beam: int = 3,
    length_penalty: float = 1.0,
    constraint: VocabConstraint | None = None,
    no_repeat: int = 0,
    stats: dict[str, int] | None = None,
) -> torch.Tensor:
    """Constrained beam search returning the best finished beam per row -> [B, <= max_len]."""
    if beam < 1:
        raise ValueError(f"beam must be >= 1, got {beam}")
    limit = max_len or model.cfg.max_len
    bsz, device = memory.shape[0], memory.device
    active: list[list[_Beam]] = [[_Beam([bos], 0.0, b"")] for _ in range(bsz)]
    finished: list[list[tuple[list[int], float]]] = [[] for _ in range(bsz)]

    for _ in range(limit - 1):
        row_ids = [r for r in range(bsz) for _ in active[r]]
        if not row_ids:
            break
        flat_beams = [b for r in range(bsz) for b in active[r]]
        tok_t = torch.tensor([b.tokens for b in flat_beams], dtype=torch.long, device=device)
        idx_t = torch.tensor(row_ids, dtype=torch.long, device=device)
        raw_logits = model.logits(tok_t, memory[idx_t], mem_mask[idx_t])[:, -1].float()
        log_probs = torch.log_softmax(raw_logits, dim=-1)
        histories = [b.tokens[1:] for b in flat_beams]
        states = [b.state for b in flat_beams]
        masked_lp = _apply_step_masks(
            log_probs, histories, states, list(range(len(flat_beams))), eos, constraint, no_repeat, stats
        )
        k = min(masked_lp.shape[-1], max(1, 2 * beam))
        vals, ids = torch.topk(masked_lp, k=k, dim=-1)
        vals_cpu, ids_cpu = vals.tolist(), ids.tolist()
        offset = 0
        for r in range(bsz):
            cnt = len(active[r])
            if not cnt:
                continue
            active[r] = _expand_row_beams(
                active[r], vals_cpu[offset:offset + cnt], ids_cpu[offset:offset + cnt],
                finished[r], beam, eos, length_penalty, constraint, limit - 1,
            )
            offset += cnt

    return _finalize_beams(active, finished, eos, length_penalty, constraint, device)


def _finalize_beams(
    active: list[list[_Beam]],
    finished: list[list[tuple[list[int], float]]],
    eos: int,
    length_penalty: float,
    constraint: VocabConstraint | None,
    device: torch.device,
) -> torch.Tensor:
    selected: list[list[int]] = []
    for fin, act in zip(finished, active):
        if fin:
            selected.append(max(fin, key=lambda x: x[1])[0])
        elif act:
            best = max(act, key=lambda b: _norm_score(b.score, len(b.tokens) - 1, length_penalty))
            toks = _trim_incomplete_piece(best.tokens, eos, constraint) if constraint is not None else best.tokens
            selected.append(toks)
        else:
            selected.append([PAD_ID])
    width = max(len(s) for s in selected)
    return torch.tensor([s + [PAD_ID] * (width - len(s)) for s in selected], dtype=torch.long, device=device)


@torch.no_grad()
def _caption_points_decoded(
    model: C1Captioner,
    bank: FeatureBank,
    points: list[tuple[str, float]],
    bpe: object,
    window_sec: float,
    device: str,
    decoding: DecodingConfig,
    batch: int,
    amp_dtype: torch.dtype | None,
    stats: dict[str, int] | None,
) -> list[str]:
    model.eval()
    eff_batch = max(1, batch // max(1, decoding.beam))
    out: list[str] = []
    bos_id, eos_id = int(bpe.bos_id), int(bpe.eos_id)  # type: ignore[attr-defined]
    for i in range(0, len(points), eff_batch):
        chunk = points[i:i + eff_batch]
        feats, ages, mask = pad_windows([window_features(bank, v, e, window_sec) for v, e in chunk], device)
        elapsed = torch.tensor([lattice_elapsed(e) for _, e in chunk], dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"):
            mem = model.encode(feats, ages, mask, elapsed)
            if decoding.beam > 1:
                toks = decode_beam(
                    model, mem, mask, bos_id, eos_id, max_len=decoding.max_len,
                    beam=decoding.beam, length_penalty=decoding.length_penalty,
                    constraint=decoding.constraint, no_repeat=decoding.no_repeat, stats=stats,
                )
            else:
                toks = decode_greedy(
                    model, mem, mask, bos_id, eos_id, max_len=decoding.max_len,
                    constraint=decoding.constraint, no_repeat=decoding.no_repeat, stats=stats,
                )
        out.extend(bpe.decode(t.tolist()) or "a person" for t in toks.cpu())  # type: ignore[attr-defined]
    return out


def live_predictions_decoded(
    model: C1Captioner,
    bank: FeatureBank,
    durations: dict[str, float],
    bpe: object,
    window_sec: float,
    device: str,
    decoding: DecodingConfig,
    amp_dtype: torch.dtype | None = None,
    vids: Iterable[str] | None = None,
    batch: int = DEFAULT_BATCH,
    stats: dict[str, float] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Mirror `c1_infer.live_predictions` for non-prefix C1 models using E8 decoding options."""
    if model.cfg.prefix_len > 0:
        raise ValueError("E8 decoding covers C1 without prefix only (got model.cfg.prefix_len > 0)")
    vid_list = [v for v in (vids or durations) if v in bank]
    grid = {v: segment_windows(durations[v], DELTA_SEC) for v in vid_list}
    points = [(v, e) for v in vid_list for _, e in grid[v]]
    dec_stats: dict[str, int] = {"fallbacks": 0}
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    caps = iter(_caption_points_decoded(
        model, bank, points, bpe, window_sec, device, decoding, batch, amp_dtype, dec_stats
    ))
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if stats is not None:
        stats["fallbacks"] = dec_stats["fallbacks"]
        stats["n_emissions"] = len(points)
        stats["elapsed_sec"] = elapsed
        stats["ms_per_emission"] = 1000.0 * elapsed / max(1, len(points))
    return {v: [{"timestamp": [s, e], "sentence": next(caps)} for s, e in grid[v]] for v in vid_list}
