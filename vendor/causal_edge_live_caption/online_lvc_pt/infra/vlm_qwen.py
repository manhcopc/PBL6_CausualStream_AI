"""Frozen Qwen3-VL-2B-Instruct loader and single-sentence video captioner (offline reference only).

Pretrained weights are loaded strictly inside `online_lvc_pt/infra/` (AGENTS.md §3b.1) from a
local snapshot with `local_files_only=True`. Never import this module from live-path code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.infra.provenance import ModelProvenance

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen--Qwen3-VL-2B-Instruct"

QWEN3_VL_2B = ModelProvenance(
    name="Qwen3-VL-2B-Instruct",
    source="Qwen/Qwen3-VL-2B-Instruct (Hugging Face, local copy)",
    revision="local",
    license="Apache-2.0",
    weights_sha256="7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0",
    pretrain_data="undisclosed web-scale image/video-text; may include ActivityNet (contamination risk)",
)

CAPTION_PROMPT = (
    "Write exactly one short English sentence (at most 20 words) in ActivityNet "
    "caption style describing what is happening at the most recent moment in this "
    "video clip. Output only the sentence with no preamble or quotes."
)
FALLBACK_CAPTION = "a person"
DEFAULT_MAX_NEW_TOKENS = 32
FRAME_MAX_SIDE = 448
FRAME_MAX_PIXELS = FRAME_MAX_SIDE * FRAME_MAX_SIDE
VIDEO_MIN_PIXELS = 4096
FRAME_TIMING_MODE = "real_frame_times"

_WRAPPER_RE = re.compile(
    r"^(?:"
    r"here(?:'s| is)\s+(?:the|a)\s+(?:short\s+|one[- ]sentence\s+)?(?:caption|sentence|description)\s*:\s*"
    r"|(?:caption|description|sentence|answer|output)\s*:\s*"
    r"|(?:the|this)\s+(?:video|clip|scene|frame|segment)\s+"
    r"(?:shows|depicts|features|captures|displays|presents)(?:\s+|[:.,!?]+|$)"
    r"|in\s+(?:the|this)\s+(?:video|clip|scene|segment)\s*,?\s*(?:we\s+(?:can\s+)?see(?:\s+|[:.,!?]+|$))?"
    r"|we\s+(?:can\s+)?see(?:\s+|[:.,!?]+|$)"
    r")",
    re.IGNORECASE,
)
_QUOTE_CHARS = " \t\r\n\"'`\u201c\u201d\u2018\u2019*"


def video_size_for_max_frames(max_frames: int) -> dict[str, int]:
    """Total clip pixel budget derived per frame: `longest_edge = max_frames * 448 * 448`."""
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    return {"shortest_edge": VIDEO_MIN_PIXELS, "longest_edge": max_frames * FRAME_MAX_PIXELS}


def compute_effective_fps(times: np.ndarray | Sequence[float] | None, n_frames: int) -> float:
    """Effective fps from real frame spacing: `(n - 1) / (times[-1] - times[0])` when positive, else 1.0."""
    if times is not None and n_frames > 1 and len(times) == n_frames:
        span = float(times[-1]) - float(times[0])
        if span > 0.0:
            return (n_frames - 1) / span
    return 1.0


def select_dtype(device: str = "cuda") -> torch.dtype:
    """Use bf16 on Ampere+ (SM >= 8), fp16 on older CUDA GPUs, and fp32 on CPU."""
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def _strip_wrappers(text: str) -> str:
    prev = None
    s = text.strip()
    while s and s != prev:
        prev = s
        s = s.strip(_QUOTE_CHARS)
        s = re.sub(r"^[-*\u2022]\s+", "", s)
        s = _WRAPPER_RE.sub("", s).strip()
    return s.strip(_QUOTE_CHARS)


def postprocess_caption(text: str) -> str:
    """Keep only the first sentence, strip wrappers/quotes, and fall back to 'a person' if empty."""
    if not text:
        return FALLBACK_CAPTION
    chosen = ""
    for line in text.splitlines():
        cleaned = _strip_wrappers(" ".join(line.strip().split()))
        if cleaned:
            chosen = cleaned
            break
    if not chosen:
        return FALLBACK_CAPTION
    match = re.match(r"^(.+?[.!?])(?:[\"'`\u201d\u2019]*)(?:\s+.*)?$", chosen)
    if match:
        chosen = match.group(1)
    chosen = _strip_wrappers(chosen)
    if not chosen or not any(ch.isalnum() for ch in chosen):
        return FALLBACK_CAPTION
    return chosen


class FrozenQwen3VLCaptioner:
    """Frozen Qwen3-VL-2B-Instruct single-sentence captioner (`(frames, times) -> str`)."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        prompt: str = CAPTION_PROMPT,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        video_size: dict[str, int] | None = None,
        provenance: ModelProvenance = QWEN3_VL_2B,
    ) -> None:
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.device = device
        self.dtype = dtype if dtype is not None else select_dtype(device)
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.video_size = dict(video_size) if video_size is not None else video_size_for_max_frames(8)
        self.provenance = provenance

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path = DEFAULT_MODEL_DIR,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        verify: bool = True,
        prompt: str = CAPTION_PROMPT,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        video_size: dict[str, int] | None = None,
        provenance: ModelProvenance = QWEN3_VL_2B,
    ) -> FrozenQwen3VLCaptioner:
        """Verify local safetensors sha256 once, then load strictly offline with SDPA."""
        model_path = Path(model_dir)
        if verify:
            provenance.verify(model_path / "model.safetensors")
        resolved_dtype = dtype if dtype is not None else select_dtype(device)
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=resolved_dtype,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        return cls(
            model=model,
            processor=processor,
            device=device,
            dtype=resolved_dtype,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            video_size=video_size,
            provenance=provenance,
        )

    def _prepare_inputs(
        self,
        frames: np.ndarray,
        times: np.ndarray | Sequence[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n_frames = len(frames)
        fps = compute_effective_fps(times, n_frames)
        meta = {"fps": fps, "total_num_frames": n_frames, "frames_indices": list(range(n_frames))}
        batch = self.processor(
            text=[text],
            videos=[frames],
            video_metadata=[meta],
            do_sample_frames=False,
            size=self.video_size,
            return_tensors="pt",
        )
        return {
            k: v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in batch.items()
        }

    def __call__(
        self,
        frames: np.ndarray,
        times: np.ndarray | Sequence[float] | None = None,
    ) -> str:
        """Caption temporal-order RGB uint8 frames `[T, H, W, 3]` with real frame times."""
        if len(frames) == 0:
            return FALLBACK_CAPTION
        batch = self._prepare_inputs(frames, times)
        with torch.inference_mode():
            out_ids = self.model.generate(**batch, do_sample=False, max_new_tokens=self.max_new_tokens)
        prompt_len = int(batch["input_ids"].shape[-1])
        raw = self.processor.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
        return postprocess_caption(raw)

    def generation_params(self) -> dict[str, Any]:
        return {
            "do_sample": False,
            "max_new_tokens": self.max_new_tokens,
            "dtype": str(self.dtype),
            "attn_implementation": "sdpa",
            "video_size": dict(self.video_size),
            "frame_timing": FRAME_TIMING_MODE,
        }
