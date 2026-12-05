"""C1 losses aimed at the one-caption collapse: grounding margin on decoder NLL with hard negatives, and word
dropout on decoder inputs (removes the pure language-model shortcut)."""

from __future__ import annotations

import torch

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2


def word_dropout(tokens: torch.Tensor, p: float, unk_id: int, generator: torch.Generator | None = None
                 ) -> torch.Tensor:
    """Replace a fraction `p` of real word tokens (not pad/bos/eos) by <unk>."""
    if p <= 0:
        return tokens
    real = (tokens != PAD_ID) & (tokens != BOS_ID) & (tokens != EOS_ID)
    drop = torch.rand(tokens.shape, generator=generator).to(tokens.device) < p
    return torch.where(real & drop, torch.full_like(tokens, unk_id), tokens)


def grounding_margin(nll_pos: torch.Tensor, nll_neg: torch.Tensor, margin: float) -> torch.Tensor:
    """mean(max(0, margin + NLL(caption | own video) - NLL(caption | other video)))."""
    return torch.relu(margin + nll_pos - nll_neg).mean()


def caption_jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / max(1, len(sa | sb))


def pick_negatives(clip: torch.Tensor, captions: list[str], vids: list[str], hard_fraction: float = 0.5,
                   jaccard_max: float = 0.3, generator: torch.Generator | None = None) -> torch.Tensor:
    """For each sample, an in-batch window whose caption differs (word Jaccard < `jaccard_max`): the most
    CLIP-similar one with probability `hard_fraction`, otherwise a random one. Same-video windows are allowed
    when their caption differs (another event of the same video is a valid, hard negative)."""
    n = len(captions)
    z = torch.nn.functional.normalize(clip.float(), dim=-1)
    sim = (z @ z.T).cpu()
    words = [set(c.lower().split()) for c in captions]
    neg = torch.empty(n, dtype=torch.long)
    coins = torch.rand(n, generator=generator)
    for i in range(n):
        ok = [j for j in range(n) if j != i
              and len(words[i] & words[j]) / max(1, len(words[i] | words[j])) < jaccard_max]
        if not ok:
            ok = [j for j in range(n) if j != i and vids[j] != vids[i]] or [j for j in range(n) if j != i]
        if coins[i] < hard_fraction:
            neg[i] = max(ok, key=lambda j: float(sim[i, j]))
        else:
            neg[i] = ok[int(torch.randint(len(ok), (1,), generator=generator))]
    return neg
