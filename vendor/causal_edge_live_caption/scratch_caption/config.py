from dataclasses import asdict, dataclass

from .common import digest, read_json

MODEL_NAMES = ('s2vt', 'temporal_attention')
SEEDS = (17, 42, 2026)


@dataclass(frozen=True)
class Config:
    frames: int = 16
    cache_size: int = 192
    crop_size: int = 160
    hidden_dim: int = 512
    embedding_dim: int = 256
    attention_dim: int = 256
    dropout: float = 0.3
    max_tokens: int = 40
    min_frequency: int = 3
    microbatch: int = 4
    effective_batch: int = 32
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    clip_gradient: float = 1.0
    warmup_fraction: float = 0.05
    max_epochs: int = 100
    checkpoint_seconds: int = 900
    validation_every: int = 200
    development: bool = False

    def validate(self):
        for field in ['frames', 'crop_size', 'cache_size', 'hidden_dim', 'embedding_dim',
                      'attention_dim', 'max_tokens', 'min_frequency', 'microbatch',
                      'effective_batch', 'max_epochs', 'checkpoint_seconds', 'validation_every']:
            if getattr(self, field) <= 0:
                raise ValueError(f'{field} must be positive')
        if self.effective_batch % self.microbatch or self.crop_size > self.cache_size:
            raise ValueError('Batch divisibility or crop/cache size invalid')
        if not 0 <= self.dropout < 1 or not 0 < self.warmup_fraction < 1:
            raise ValueError('Invalid dropout or warmup')
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.clip_gradient <= 0:
            raise ValueError('Invalid optimizer parameters')
        return self

    def to_dict(self):
        return asdict(self)

    @property
    def fingerprint(self):
        return digest(self.to_dict())

    @classmethod
    def load(cls, path=None):
        return cls(**read_json(path)).validate() if path else cls().validate()
