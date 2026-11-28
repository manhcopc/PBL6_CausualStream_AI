"""Configuration and label definitions for the PBL6 100% From-Scratch Online LVC AI package."""

from __future__ import annotations

from dataclasses import asdict, dataclass

LABELS: tuple[str, ...] = ("walking", "drinking", "sitting", "eating", "opening", "closing")
SPECIAL_TOKENS: list[str] = ["<pad>", "<bos>", "<eos>", "<unk>"]

VI_LABELS: dict[str, str] = {
    "walking": "Đang đi bộ / di chuyển",
    "drinking": "Đang uống nước",
    "sitting": "Đang ngồi",
    "eating": "Đang ăn",
    "opening": "Đang mở cửa / lấy đồ",
    "closing": "Đang đóng cửa / cất đồ",
    "silence": "Nền tĩnh (Không có hành động)",
}


@dataclass(frozen=True)
class LVCConfig:
    labels: tuple[str, ...] = LABELS
    frames_per_segment: int = 8
    segment_seconds: float = 4.0
    memory_segments: int = 3
    image_size: int = 224
    dim: int = 256
    heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.2
    levels: int = 3
    points: int = 4
    enc_layers: int = 2
    dec_layers: int = 2
    num_queries: int = 10
    memory_tokens: int = 32
    cluster_iterations: int = 2
    foreground_threshold: float = 0.35
    consolidation_iou: float = 0.3
    history_window: int = 5
    max_words: int = 16
    lambda_giou: float = 2.0
    lambda_l1: float = 1.0
    lambda_cls: float = 1.0
    lambda_count: float = 1.0
    lambda_cap: float = 1.5
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    seed: int = 17

    def validate(self) -> "LVCConfig":
        if self.dim % self.heads != 0 or self.dim < 32:
            raise ValueError("dim must be >= 32 and divisible by heads")
        if self.levels < 2 or self.points < 1 or self.num_queries < 1:
            raise ValueError("Invalid pyramid levels, deformable points, or query count")
        if self.frames_per_segment < 2 or self.memory_segments < 1:
            raise ValueError("frames_per_segment >= 2 and memory_segments >= 1 required")
        return self

    def to_dict(self) -> dict:
        return asdict(self)
