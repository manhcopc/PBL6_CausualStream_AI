"""Runtime for the from-scratch 110k-video caption model.

Architecture and preprocessing follow TuanNguyenDUT/AI's run_scratch_gradio.py.
The Gradio UI and its HOG fallback are intentionally excluded: CausalStream owns
transport and person tracking, while this module only loads and runs the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

FRAME_COUNT = 16
CROP_SIZE = 112
MAX_CAPTION_TOKENS = 20
MAX_POSITION_TOKENS = 48


def _imports():
    try:
        import cv2
        import numpy as np
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Scratch110k requires the AI real dependencies: "
            "python -m pip install -e '.[real]'"
        ) from exc
    return cv2, np, torch, nn


def _build_model(vocab_size: int):
    _, _, torch, nn = _imports()
    token_count = (FRAME_COUNT // 2) * (CROP_SIZE // 16) * (CROP_SIZE // 16)

    class Patch3D(nn.Module):
        def __init__(self, dimension: int):
            super().__init__()
            self.proj = nn.Conv3d(3, dimension, (2, 16, 16), (2, 16, 16))

        def forward(self, value):
            return self.proj(value).flatten(2).transpose(1, 2)

    def encoder_blocks(dimension: int, heads: int, depth: int):
        layer = nn.TransformerEncoderLayer(
            dimension, heads, 4 * dimension, 0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)

    class Encoder(nn.Module):
        def __init__(self, dimension: int = 384, heads: int = 6, depth: int = 8):
            super().__init__()
            self.patch = Patch3D(dimension)
            self.pos = nn.Parameter(torch.zeros(1, token_count, dimension))
            self.blk = encoder_blocks(dimension, heads, depth)
            self.norm = nn.LayerNorm(dimension)

        def forward(self, value):
            return self.norm(self.blk(self.patch(value) + self.pos))

    class Captioner(nn.Module):
        def __init__(self, size: int, dimension: int = 384, heads: int = 6, depth: int = 4):
            super().__init__()
            self.enc = Encoder(dimension)
            self.emb = nn.Embedding(size, dimension)
            self.pos = nn.Parameter(torch.zeros(1, MAX_POSITION_TOKENS, dimension))
            layer = nn.TransformerDecoderLayer(
                dimension, heads, 4 * dimension, 0.1,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.dec = nn.TransformerDecoder(layer, depth)
            self.norm = nn.LayerNorm(dimension)
            self.out = nn.Linear(dimension, size)

        def decode(self, memory, ids):
            length = ids.shape[1]
            causal = torch.triu(
                torch.ones(length, length, device=ids.device, dtype=torch.bool), 1
            )
            hidden = self.emb(ids) + self.pos[:, :length]
            return self.out(self.norm(self.dec(hidden, memory, tgt_mask=causal)))

        @torch.no_grad()
        def generate(self, value, vocabulary, max_length=MAX_CAPTION_TOKENS, penalty=1.35):
            memory = self.enc(value)
            ids = torch.ones(value.shape[0], 1, dtype=torch.long, device=value.device)
            for _ in range(max_length - 1):
                logits = self.decode(memory, ids)[:, -1, :].float()
                logits[:, 0] = -1e9
                logits[:, 3] = -1e9
                for batch_index in range(value.shape[0]):
                    for token in set(ids[batch_index, 1:].tolist()):
                        logits[batch_index, token] = (
                            logits[batch_index, token] / penalty
                            if logits[batch_index, token] > 0
                            else logits[batch_index, token] * penalty
                        )
                    if ids.shape[1] >= 2:
                        previous = ids[batch_index, -1].item()
                        sequence = ids[batch_index, 1:].tolist()
                        for index in range(len(sequence) - 1):
                            if sequence[index] == previous:
                                logits[batch_index, sequence[index + 1]] = -1e9
                next_token = logits.softmax(dim=-1).argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, next_token], dim=1)
                if (ids == 2).any(1).all():
                    break
            words = []
            for token in ids[0, 1:].tolist():
                if token == 2:
                    break
                words.append(vocabulary[token])
            return " ".join(words).strip()

    return Captioner(vocab_size)


class Scratch110kRuntime:
    def __init__(self, checkpoint_path: Path, vocab_path: Path, device: str = "auto") -> None:
        self.checkpoint_path = checkpoint_path
        self.vocab_path = vocab_path
        self.requested_device = device
        self.device = "cpu"
        self.model = None
        self.vocabulary: list[str] = []

    def load(self) -> None:
        _, _, torch, _ = _imports()
        if not self.checkpoint_path.is_file():
            raise RuntimeError(f"Scratch110k checkpoint not found: {self.checkpoint_path}")
        if not self.vocab_path.is_file():
            raise RuntimeError(f"Scratch110k vocabulary not found: {self.vocab_path}")
        vocabulary = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        if not isinstance(vocabulary, list) or len(vocabulary) < 4 or vocabulary[:4] != [
            "<pad>", "<bos>", "<eos>", "<unk>",
        ]:
            raise RuntimeError("Scratch110k vocabulary has an invalid token layout.")
        self.device = self._choose_device(torch)
        model = _build_model(len(vocabulary)).to(self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        state = checkpoint.get("m", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state, strict=True)
        model.eval()
        self.model = model
        self.vocabulary = vocabulary

    def generate(self, frames: list[bytes], timestamps_ms: list[int]) -> tuple[str, float]:
        return self._generate(frames, timestamps_ms, boxes=None)

    def generate_person(
        self,
        frames: list[bytes],
        timestamps_ms: list[int],
        boxes: list[tuple[float, float, float, float]],
        _peers: list[list[tuple[float, float, float, float]]],
    ) -> tuple[str, float]:
        return self._generate(frames, timestamps_ms, boxes=boxes)

    def _generate(
        self,
        frames: list[bytes],
        timestamps_ms: list[int],
        boxes: list[tuple[float, float, float, float]] | None,
    ) -> tuple[str, float]:
        cv2, np, torch, _ = _imports()
        if self.model is None:
            raise RuntimeError("Scratch110k runtime is not loaded.")
        if len(frames) != FRAME_COUNT or len(timestamps_ms) != FRAME_COUNT:
            raise ValueError("Scratch110k requires 16 frames and 16 timestamps.")
        if boxes is not None and len(boxes) != FRAME_COUNT:
            raise ValueError("Scratch110k person inference requires one box per frame.")
        decoded = [cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR) for frame in frames]
        if any(image is None for image in decoded):
            raise ValueError("A Scratch110k input frame could not be decoded.")
        sampled = []
        for index, image in enumerate(decoded):
            if boxes is not None:
                image = self._crop_normalized(image, boxes[index])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            sampled.append(cv2.resize(image, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA))
        array = np.stack(sampled, axis=0)
        value = torch.from_numpy(array).permute(3, 0, 1, 2).float() / 255.0
        mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)
        value = ((value - mean) / std).unsqueeze(0).to(self.device)
        started = perf_counter()
        caption = self.model.generate(value, self.vocabulary)
        return caption, round((perf_counter() - started) * 1000, 3)

    @staticmethod
    def _crop_normalized(image, box: tuple[float, float, float, float]):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = (x2 - x1) * 0.1
        pad_y = (y2 - y1) * 0.1
        left = max(0, round((x1 - pad_x) * width))
        top = max(0, round((y1 - pad_y) * height))
        right = min(width, round((x2 + pad_x) * width))
        bottom = min(height, round((y2 + pad_y) * height))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            raise ValueError("Scratch110k received an empty person crop.")
        return crop

    def _choose_device(self, torch) -> str:
        requested = self.requested_device.lower()
        if requested != "auto":
            if requested == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Scratch110k CUDA was requested but is unavailable.")
            if requested == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("Scratch110k MPS was requested but is unavailable.")
            if requested not in {"cpu", "cuda", "mps"}:
                raise RuntimeError("SCRATCH110K_DEVICE must be auto, cpu, cuda, or mps.")
            return requested
        if torch.cuda.is_available():
            return "cuda"
        # The small autoregressive decoder measured faster on CPU than MPS on M4 Pro.
        # Explicit SCRATCH110K_DEVICE=mps remains available for other Apple hosts.
        return "cpu"
