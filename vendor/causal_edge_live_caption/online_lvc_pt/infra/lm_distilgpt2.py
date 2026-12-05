"""Pinned pretrained `distilgpt2` (Apache-2.0, 82M) language decoder infrastructure (AGENTS.md §3b.1).

Strictly localized inside `online_lvc_pt/infra/` with pinned commit revision + SHA-256 verification.
Used as a lightweight, strictly causal English language backbone paired with self-trained causal
visual prefix adapters (`C1-Person-GPT2` and `C1-UCA-GPT2`) to eliminate scratch-BPE grammar defects
while remaining fast (`< 30 ms/person`, `~0.17 GB` FP16 VRAM) and `0` VLM on the live path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from online_lvc_pt.infra.provenance import ModelProvenance

DISTILGPT2_PROV = ModelProvenance(
    name="distilgpt2",
    source="https://huggingface.co/distilbert/distilgpt2",
    revision="2290a62682d06624634c1f46a6ad5be0f47f38aa",
    license="Apache-2.0 (https://huggingface.co/distilbert/distilgpt2)",
    weights_sha256="e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b",
    pretrain_data="OpenWebText / WebText English text corpus (text-only LM, zero video/image pretraining)",
)


def load_distilgpt2_backbone(
    device: str = "cuda",
    verify: bool = True,
    unfreeze_top_blocks: int = 2,
) -> tuple[Any, Any, ModelProvenance]:
    """Load pinned `distilgpt2` tokenizer & causal LM, freezing bottom blocks to preserve English grammar."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    weights_path = hf_hub_download(
        DISTILGPT2_PROV.name,
        "model.safetensors",
        revision=DISTILGPT2_PROV.revision,
    )
    if verify:
        DISTILGPT2_PROV.verify(Path(weights_path))

    tokenizer = AutoTokenizer.from_pretrained(DISTILGPT2_PROV.name, revision=DISTILGPT2_PROV.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(
        DISTILGPT2_PROV.name,
        revision=DISTILGPT2_PROV.revision,
    )
    # Freeze all LM params first, then unfreeze only top `unfreeze_top_blocks` transformer blocks + final LN
    for p in lm.parameters():
        p.requires_grad = False
    n_blocks = len(lm.transformer.h)
    if unfreeze_top_blocks > 0:
        for blk in lm.transformer.h[max(0, n_blocks - unfreeze_top_blocks) :]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in lm.transformer.ln_f.parameters():
            p.requires_grad = True

    lm = lm.to(device)
    return lm, tokenizer, DISTILGPT2_PROV
