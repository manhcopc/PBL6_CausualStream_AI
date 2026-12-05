"""Provenance records for pretrained infrastructure models (AGENTS.md §3b.1)."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelProvenance:
    name: str
    source: str
    revision: str
    license: str
    weights_sha256: str
    pretrain_data: str

    def as_record(self) -> dict[str, str]:
        return asdict(self)

    def verify(self, weights_path: Path) -> None:
        """Raise if the weights file on disk is not the pinned one."""
        got = file_sha256(weights_path)
        if got != self.weights_sha256:
            raise ValueError(f"{self.name}: weights sha256 {got} != pinned {self.weights_sha256}")
