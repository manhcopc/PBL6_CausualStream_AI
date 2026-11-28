"""Chuẩn hóa nội dung VLM; không nhận metadata hoặc action từ model."""
from dataclasses import dataclass
import re


def clean_vlm_description(raw_text: str) -> str:
    if not isinstance(raw_text, str) or len(raw_text) > 8192:
        raise ValueError('Invalid VLM text')
    text = raw_text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^```(?:text|plaintext)?\s*\n', '', text, flags=re.I)
        text = text[:-3].strip()
    text = re.sub(r'^(?:\*\*(?:Caption|Description):?\*\*\s*:?|(?:Caption|Description):)\s*', '', text, flags=re.I)
    text = text.strip().strip('"').strip()
    # Structured output is a protocol error, never a caption to be emitted.
    if text.startswith(('{', '[', '```')) or any(ord(c) < 32 and c not in '\n\r\t' for c in text):
        raise ValueError('Expected plain text')
    text = re.split(r'(?<=[.!?])\s+|[\r\n]+', text, maxsplit=1)[0].strip()
    if not text:
        return ''
    if not any(c.isalpha() for c in text):
        raise ValueError('Description has no letters')
    if not text.endswith(('.', '!', '?')):
        text += '.'
    if len(text) > 500:
        raise ValueError('Description exceeds 500 characters')
    return text


@dataclass(frozen=True)
class PlainTextObservation:
    description: str

    def __post_init__(self):
        object.__setattr__(self, 'description', clean_vlm_description(self.description))

    @property
    def confidence(self):
        # No model confidence was requested or measured.
        return None
