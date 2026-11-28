"""100% Self-Coded Pure-Python Byte-Safe Word-Boundary BPE Tokenizer (0% OOV).

Zero external tokenizer libraries (`tiktoken`, `tokenizers`, `sentencepiece`).
Trained strictly on training captions only (zero validation/test leakage).

Token layout:
  - 0: <pad>
  - 1: <bos>
  - 2: <eos>
  - 3: <unk>
  - 4..259: 256 base byte tokens (byte value `b` -> id `4 + b`)
  - 260..vocab_size-1: learned BPE merges in exact deterministic merge order.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
BASE_VOCAB_SIZE = BYTE_OFFSET + 256  # 260

_WS_RE = re.compile(r"\s+")
_PRETOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s\w]")


def normalize_caption_text(text: str) -> str:
    """Deterministic lowercase whitespace cleanup matching project caption conventions."""
    cleaned = _WS_RE.sub(" ", str(text).strip().lower())
    return cleaned


def _pretokenize_words(text: str) -> list[bytes]:
    norm = normalize_caption_text(text)
    if not norm:
        return []
    pieces = _PRETOKEN_RE.findall(norm)
    out: list[bytes] = []
    for idx, piece in enumerate(pieces):
        # Prefix space marks word boundary for alphanumeric words (clean reversible spacing)
        if idx > 0 and piece[0].isalnum() or idx == 0:
            out.append((" " + piece).encode("utf-8"))
        else:
            out.append(piece.encode("utf-8"))
    return out


class PureBPETokenizer:
    """Fast, deterministic, pure-Python byte-level BPE tokenizer with Vocabulary-compatible API."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        train_corpus_sha256: str = "",
        min_pair_freq: int = 2,
    ):
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.unk_id = UNK_ID
        self.min_pair_freq = int(min_pair_freq)
        self.train_corpus_sha256 = str(train_corpus_sha256)

        self.merges: list[tuple[int, int]] = []
        self.merge_rank: dict[tuple[int, int], int] = {}
        self.merge_to_id: dict[tuple[int, int], int] = {}
        self.id_to_bytes: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        self._word_cache: dict[bytes, tuple[int, ...]] = {}

        if merges:
            for rank, pair in enumerate(merges):
                a, b = int(pair[0]), int(pair[1])
                new_id = BASE_VOCAB_SIZE + rank
                self.merges.append((a, b))
                self.merge_rank[(a, b)] = rank
                self.merge_to_id[(a, b)] = new_id
                self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]

    @property
    def size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    def __len__(self) -> int:
        return self.size

    @classmethod
    def fit(
        cls,
        train_texts: Iterable[str],
        vocab_size: int = 3072,
        min_pair_freq: int = 2,
    ) -> PureBPETokenizer:
        """Learn BPE merges strictly from `train_texts` using an incremental pair index."""
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be >= {BASE_VOCAB_SIZE}, got {vocab_size}")

        hasher = hashlib.sha256()
        word_freqs: Counter[bytes] = Counter()
        for raw in train_texts:
            norm = normalize_caption_text(raw)
            if not norm:
                continue
            hasher.update(norm.encode("utf-8"))
            hasher.update(b"\n")
            for wb in _pretokenize_words(norm):
                word_freqs[wb] += 1

        if not word_freqs:
            return cls(merges=[], train_corpus_sha256=hasher.hexdigest(), min_pair_freq=min_pair_freq)

        # Represent unique words as mutable token-id lists with their corpus counts
        words: list[list[int]] = []
        freqs: list[int] = []
        for wb, cnt in sorted(word_freqs.items()):
            words.append([BYTE_OFFSET + b for b in wb])
            freqs.append(int(cnt))

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wi, toks in enumerate(words):
            f = freqs[wi]
            for i in range(len(toks) - 1):
                pr = (toks[i], toks[i + 1])
                pair_counts[pr] += f
                pair_words[pr].add(wi)

        # Max-heap via (-count, pair) for deterministic tie-breaking on smallest pair
        heap: list[tuple[int, tuple[int, int]]] = [(-cnt, pr) for pr, cnt in pair_counts.items() if cnt >= min_pair_freq]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        target_merges = vocab_size - BASE_VOCAB_SIZE

        while len(merges) < target_merges and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            cur_cnt = pair_counts.get(best_pair, 0)
            if cur_cnt < min_pair_freq:
                continue
            if -neg_cnt != cur_cnt:
                # Stale heap entry; re-push current value
                heapq.heappush(heap, (-cur_cnt, best_pair))
                continue

            new_id = BASE_VOCAB_SIZE + len(merges)
            merges.append(best_pair)
            a, b = best_pair

            affected = list(pair_words.pop(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()
            pair_counts[best_pair] = 0

            for wi in affected:
                toks = words[wi]
                n = len(toks)
                if n < 2:
                    continue
                # Quick check if pair still occurs in this word
                has_pair = False
                for k in range(n - 1):
                    if toks[k] == a and toks[k + 1] == b:
                        has_pair = True
                        break
                if not has_pair:
                    continue

                f = freqs[wi]
                # Remove old pair contributions for this word
                for k in range(n - 1):
                    old_pr = (toks[k], toks[k + 1])
                    if old_pr != best_pair:
                        pair_counts[old_pr] -= f
                        touched_pairs.add(old_pr)

                # Merge non-overlapping left-to-right occurrences of (a, b) -> new_id
                new_toks: list[int] = []
                k = 0
                while k < n:
                    if k + 1 < n and toks[k] == a and toks[k + 1] == b:
                        new_toks.append(new_id)
                        k += 2
                    else:
                        new_toks.append(toks[k])
                        k += 1
                words[wi] = new_toks

                # Add new pair contributions for this word
                for k in range(len(new_toks) - 1):
                    new_pr = (new_toks[k], new_toks[k + 1])
                    pair_counts[new_pr] += f
                    pair_words[new_pr].add(wi)
                    touched_pairs.add(new_pr)

            for pr in touched_pairs:
                c = pair_counts.get(pr, 0)
                if c >= min_pair_freq:
                    heapq.heappush(heap, (-c, pr))

        return cls(
            merges=merges,
            train_corpus_sha256=hasher.hexdigest(),
            min_pair_freq=min_pair_freq,
        )

    def _encode_word(self, word_bytes: bytes) -> tuple[int, ...]:
        cached = self._word_cache.get(word_bytes)
        if cached is not None:
            return cached

        toks = [BYTE_OFFSET + b for b in word_bytes]
        merge_rank = self.merge_rank
        merge_to_id = self.merge_to_id

        while len(toks) >= 2:
            best_rank = 10**9
            best_pair: tuple[int, int] | None = None
            for i in range(len(toks) - 1):
                pr = (toks[i], toks[i + 1])
                r = merge_rank.get(pr)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pr
            if best_pair is None:
                break
            a, b = best_pair
            nid = merge_to_id[best_pair]
            merged: list[int] = []
            i = 0
            n = len(toks)
            while i < n:
                if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                    merged.append(nid)
                    i += 2
                else:
                    merged.append(toks[i])
                    i += 1
            toks = merged

        res = tuple(toks)
        if len(self._word_cache) < 65536:
            self._word_cache[word_bytes] = res
        return res

    def encode_raw(self, text: str) -> list[int]:
        """Encode text into BPE subword IDs without <bos>/<eos>/<pad>."""
        ids: list[int] = []
        for wb in _pretokenize_words(text):
            ids.extend(self._encode_word(wb))
        return ids

    def encode(
        self,
        text: str,
        max_len: int | None = None,
        add_special_tokens: bool = True,
        pad_to_max: bool = False,
    ) -> list[int]:
        """Encode text to token IDs (0% OOV). Supports BOS/EOS & fixed-length padding."""
        core = self.encode_raw(text)
        if add_special_tokens:
            if max_len is not None:
                core = core[: max(0, max_len - 2)]
            ids = [self.bos_id] + core + [self.eos_id]
        else:
            ids = core[:max_len] if max_len is not None else core
        if pad_to_max and max_len is not None and len(ids) < max_len:
            ids = ids + [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Decode subword IDs back into clean normalized caption string."""
        chunks: list[bytes] = []
        for tid in ids:
            i = int(tid)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id, self.unk_id):
                continue
            b = self.id_to_bytes.get(i)
            if b is not None:
                chunks.append(b)
        raw = b"".join(chunks).decode("utf-8", errors="ignore")
        return normalize_caption_text(raw)

    def to_dict(self) -> dict[str, object]:
        return {
            "tokenizer_type": "pure_bpe_v2",
            "vocab_size": self.size,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "special_tokens": list(SPECIAL_TOKENS),
            "min_pair_freq": self.min_pair_freq,
            "train_corpus_sha256": self.train_corpus_sha256,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PureBPETokenizer:
        merges_raw = data.get("merges", [])
        merges = [(int(p[0]), int(p[1])) for p in merges_raw]  # type: ignore[index]
        return cls(
            merges=merges,
            train_corpus_sha256=str(data.get("train_corpus_sha256", "")),
            min_pair_freq=int(data.get("min_pair_freq", 2)),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PureBPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
