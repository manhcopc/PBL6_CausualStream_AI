"""Minimal zero-dependency Vocabulary utility for PBL6 From-Scratch caption decoding."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .config import SPECIAL_TOKENS


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", str(text).lower(), flags=re.UNICODE)


class Vocabulary:
    pad, bos, eos, unk = range(4)

    def __init__(self, words: list[str]):
        if words[:4] != SPECIAL_TOKENS or len(words) != len(set(words)):
            raise ValueError("Invalid vocabulary word list")
        self.words = list(words)
        self.lookup = {word: i for i, word in enumerate(self.words)}

    @classmethod
    def from_json(cls, path: str | Path) -> "Vocabulary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["words"])

    def encode(self, caption: str, max_tokens: int = 16) -> list[int]:
        words = [self.lookup.get(w, self.unk) for w in tokenize(caption)[: max_tokens - 1]]
        return [self.bos] + words + [self.eos]

    def decode(self, tokens) -> str:
        words: list[str] = []
        for idx in tokens:
            i = int(idx)
            if i == self.eos:
                break
            if i not in (self.pad, self.bos) and 0 <= i < len(self.words):
                words.append(self.words[i])
        return " ".join(words)
