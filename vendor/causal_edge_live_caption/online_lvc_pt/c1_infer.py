"""C1 live inference: one sentence per Δt segment from the features visible at the segment end.

Produces the official LVC / ActivityNet submission format, so the output is scored by
`scripts.lvc_live_score` (Live Score), `scripts.densevid_eval_py3` and SODA without conversion.

E5 prefix models decode the grid of every video in order: the prefix at segment k is the sentence emitted at k - 1
(re-encoded with the training tokenizer), so it only depends on frames <= the end of segment k - 1.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from online_lvc_pt.c1_data import (
    DELTA_SEC,
    FeatureBank,
    lattice_elapsed,
    segment_windows,
    window_features,
)
from online_lvc_pt.c1_model import PAD_ID, C1Captioner

DEFAULT_BATCH = 256


def pad_windows(windows: list[tuple[np.ndarray, np.ndarray]], device: str | torch.device
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """List of (feats [L_i, F], ages [L_i]) -> feats [B, L, F], ages [B, L], mask [B, L] (True = real)."""
    n, lmax, f = len(windows), max(w[0].shape[0] for w in windows), windows[0][0].shape[1]
    feats = np.zeros((n, lmax, f), np.float32)
    ages = np.zeros((n, lmax), np.float32)
    mask = np.zeros((n, lmax), bool)
    for i, (x, a) in enumerate(windows):
        feats[i, :len(x)], ages[i, :len(a)], mask[i, :len(x)] = x, a, True
    return (torch.from_numpy(feats).to(device), torch.from_numpy(ages).to(device),
            torch.from_numpy(mask).to(device))


def pad_prefixes(prefixes: list[list[int]], prefix_len: int, device: str | torch.device) -> torch.Tensor:
    """Token-id prefixes (empty = none) -> [B, P] LongTensor, truncated to `prefix_len`, PAD-filled, P >= 1."""
    cut = [p[:prefix_len] for p in prefixes]
    width = max(1, max((len(p) for p in cut), default=0))
    return torch.tensor([p + [PAD_ID] * (width - len(p)) for p in cut], dtype=torch.long, device=device)


@torch.no_grad()
def caption_points(model: C1Captioner, bank: FeatureBank, points: list[tuple[str, float]], bpe,
                   window_sec: float, device: str, batch: int = DEFAULT_BATCH,
                   amp_dtype: torch.dtype | None = None, prefixes: list[list[int]] | None = None) -> list[str]:
    """Greedy captions for (video id, emission time) points, optionally conditioned on per-point prefixes."""
    model.eval()
    out: list[str] = []
    for i in range(0, len(points), batch):
        chunk = points[i:i + batch]
        feats, ages, mask = pad_windows([window_features(bank, v, e, window_sec) for v, e in chunk], device)
        elapsed = torch.tensor([lattice_elapsed(e) for _, e in chunk], dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"):
            mem = model.encode(feats, ages, mask, elapsed)
            if prefixes is not None:
                mem, mask = model.attach_prefix(mem, mask, pad_prefixes(prefixes[i:i + batch],
                                                                        model.cfg.prefix_len, device))
            toks = model.generate(mem, mask, bpe.bos_id, bpe.eos_id)
        out += [bpe.decode(t.tolist()) or "a person" for t in toks.cpu()]
    return out


def _sequential_captions(model: C1Captioner, bank: FeatureBank, grid: dict[str, list[tuple[float, float]]], bpe,
                         window_sec: float, device: str, amp_dtype: torch.dtype | None) -> dict[str, list[str]]:
    """Step k decodes segment k of every video that has one, with the sentence emitted at k - 1 as prefix."""
    caps: dict[str, list[str]] = {v: [] for v in grid}
    prev: dict[str, list[int]] = {v: [] for v in grid}
    for k in range(max((len(g) for g in grid.values()), default=0)):
        active = [v for v in grid if k < len(grid[v])]
        sents = caption_points(model, bank, [(v, grid[v][k][1]) for v in active], bpe, window_sec, device,
                               amp_dtype=amp_dtype, prefixes=[prev[v] for v in active])
        for v, sent in zip(active, sents):
            caps[v].append(sent)
            prev[v] = bpe.encode(sent, max_len=model.cfg.max_len)
    return caps


def live_predictions(model: C1Captioner, bank: FeatureBank, durations: dict[str, float], bpe,
                     window_sec: float, device: str, vids: Iterable[str] | None = None,
                     amp_dtype: torch.dtype | None = None, use_prefix: bool = True) -> dict[str, list[dict]]:
    """{vid: [{"timestamp": [s, e], "sentence": str}, ...]} on the live grid, for videos with features.
    Prefix models decode sequentially unless `use_prefix` is False (then every prefix is empty)."""
    vids = [v for v in (vids or durations) if v in bank]
    grid = {v: segment_windows(durations[v], DELTA_SEC) for v in vids}
    if model.cfg.prefix_len > 0 and use_prefix:
        seq = _sequential_captions(model, bank, grid, bpe, window_sec, device, amp_dtype)
        return {v: [{"timestamp": [s, e], "sentence": c} for (s, e), c in zip(grid[v], seq[v])] for v in vids}
    points = [(v, e) for v in vids for _, e in grid[v]]
    caps = iter(caption_points(model, bank, points, bpe, window_sec, device, amp_dtype=amp_dtype))
    return {v: [{"timestamp": [s, e], "sentence": next(caps)} for s, e in grid[v]] for v in vids}
