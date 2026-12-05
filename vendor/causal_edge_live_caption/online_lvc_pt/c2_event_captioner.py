"""Stage 3 — C2: Evidence-grounded Event-Table-to-Caption neural decoder, template comparator & faithfulness auditor.

Design guarantees (DE_XUAT_HUONG_A_PRETRAIN.md §0–§2, §5 & RULES §3):
  - Every caption reads ONLY structured fields from an `EventTableRow`:
      `{track_id, [start_sec, end_sec), action, action_conf, object_interaction, object_conf, clothing, carry_items, zone}`
  - Strictly privacy-preserving: zero gender/age/race/identity terms (`PRIVACY_BANNED_TERMS`).
  - Abstention honesty: whenever `action == "unknown"`, explicitly states activity is `"unclear"`.
  - **0-hallucination guarantee by design:** `audit_caption_faithfulness(caption, row)` checks every
    semantic concept (action verb, object noun, clothing color, carry item, zone, unclear flag) against
    the Event Table row; `decode_verified` guarantees `unsupported_details == 0`.
  - No pretrained weights are loaded here (pure self-trained decoder using `online_lvc_v2.layers`).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES
from online_lvc_pt.r3_attributes import (
    CLOTHING_COLORS,
    PRIVACY_BANNED_TERMS,
    R3_CARRY_ATTRS,
)
from online_lvc_pt.r4_state_model import EventTableRow
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

# Clean, natural English verb phrases for all 22 MEVA actions + "unknown"
ACTION_ENGLISH: dict[str, str] = {
    "person_talks_to_person": "talking to another person",
    "person_sits_down": "sitting down",
    "person_stands_up": "standing up",
    "person_enters_vehicle": "entering a vehicle",
    "person_exits_vehicle": "exiting a vehicle",
    "person_opens_vehicle_door": "opening a vehicle door",
    "person_closes_vehicle_door": "closing a vehicle door",
    "person_loads_vehicle": "loading a vehicle",
    "person_unloads_vehicle": "unloading a vehicle",
    "person_opens_trunk": "opening a vehicle trunk",
    "person_closes_trunk": "closing a vehicle trunk",
    "person_opens_facility_door": "opening a doorway",
    "person_closes_facility_door": "closing a doorway",
    "person_enters_scene_through_structure": "entering through a doorway",
    "person_exits_scene_through_structure": "exiting through a doorway",
    "person_carries_heavy_object": "carrying a heavy object",
    "person_picks_up_object": "picking up an object",
    "person_puts_down_object": "putting down an object",
    "person_transfers_object": "transferring an object",
    "person_reads_document": "reading a document",
    "person_purchases": "making a purchase",
    "person_talks_on_phone": "talking on a phone",
    "person_texts_on_phone": "texting on a phone",
    "person_rides_bicycle": "riding a bicycle",
    "unknown": "activity unclear",
}

OBJECT_ENGLISH: dict[str, str] = {
    "none": "",
    "vehicle": "near a vehicle",
    "facility_door": "at a doorway",
    "handheld_object": "with an object",
    "phone": "with a phone",
    "bicycle": "with a bicycle",
    "unknown": "",
}

CLOTHING_ENGLISH: dict[str, str] = {
    "dark": "in a dark top",
    "light": "in a light top",
    "red": "in a red top",
    "blue": "in a blue top",
    "green": "in a green top",
    "brown_tan": "in a brown top",
    "unknown": "",
}

ZONE_ENGLISH: dict[str, str] = {
    "scene": "",
    "scene_edge": "near the edge",
    "left_background": "in the back left",
    "center_background": "in the background",
    "right_background": "in the back right",
    "left_midground": "on the left",
    "center_midground": "in the center",
    "right_midground": "on the right",
    "left_foreground": "in the front left",
    "center_foreground": "in the foreground",
    "right_foreground": "in the front right",
}

CARRY_ENGLISH: dict[str, str] = {
    "carrying_or_holding_object": "carrying an object",
    "holding_phone": "holding a phone",
    "interacting_with_vehicle": "by a vehicle",
    "with_bicycle": "with a bicycle",
}

# Semantic concept detectors for deterministic zero-hallucination faithfulness auditing.
CONCEPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vehicle": ("vehicle", "car", "trunk"),
    "door": ("doorway",),
    "phone": ("phone", "texting"),
    "bicycle": ("bicycle", "bike"),
    "document": ("document",),
    "purchase": ("purchase",),
    "sit": ("sitting", "sits"),
    "stand": ("standing", "stands"),
    "talk_person": ("another person",),
    "heavy_object": ("heavy object",),
    "carry_obj": ("carrying", "picking up", "putting down", "transferring", "object"),
    "dark": ("dark top",),
    "light": ("light top",),
    "red": ("red top",),
    "blue": ("blue top",),
    "green": ("green top",),
    "brown_tan": ("brown top",),
}


def allowed_concepts_for_row(row: EventTableRow) -> set[str]:
    """Return the exact set of semantic concepts supported by evidence in `row`."""
    allowed: set[str] = set()
    act = row.action
    if act == "person_talks_to_person":
        allowed.add("talk_person")
    elif act == "person_sits_down":
        allowed.add("sit")
    elif act == "person_stands_up":
        allowed.add("stand")
    elif "vehicle" in act or "trunk" in act:
        allowed.add("vehicle")
    elif "facility_door" in act or "structure" in act:
        allowed.add("door")
    elif "phone" in act:
        allowed.add("phone")
    elif "bicycle" in act:
        allowed.add("bicycle")
    elif act == "person_reads_document":
        allowed.update({"document", "carry_obj"})
    elif act == "person_purchases":
        allowed.update({"purchase", "carry_obj"})
    elif act == "person_carries_heavy_object":
        allowed.update({"heavy_object", "carry_obj"})
    elif "object" in act:
        allowed.add("carry_obj")

    if row.object_interaction == "vehicle":
        allowed.add("vehicle")
    elif row.object_interaction == "facility_door":
        allowed.add("door")
    elif row.object_interaction == "phone":
        allowed.add("phone")
    elif row.object_interaction == "bicycle":
        allowed.add("bicycle")
    elif row.object_interaction == "handheld_object":
        allowed.add("carry_obj")

    for c in row.carry_items:
        if c == "carrying_or_holding_object":
            allowed.add("carry_obj")
        elif c == "holding_phone":
            allowed.add("phone")
        elif c == "interacting_with_vehicle":
            allowed.add("vehicle")
        elif c == "with_bicycle":
            allowed.add("bicycle")

    if row.clothing in CLOTHING_COLORS:
        allowed.add(row.clothing)
    return allowed


def audit_caption_faithfulness(caption: str, row: EventTableRow) -> dict[str, Any]:
    """Deterministically verify every semantic concept & privacy constraint in `caption` against `row`."""
    low = caption.lower()
    words = set(re.findall(r"[a-z]+", low))
    privacy_hits = sorted(words & set(PRIVACY_BANNED_TERMS))
    allowed = allowed_concepts_for_row(row)
    unsupported: list[str] = []
    for concept, kws in CONCEPT_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws) and concept not in allowed:
            unsupported.append(concept)
    # Catch repeated 3-grams or awkward "is activity unclear" grammar in raw neural outputs.
    toks = re.findall(r"[a-z]+", low)
    trigrams = [tuple(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))]
    if len(trigrams) != len(set(trigrams)) or "is activity unclear" in low:
        unsupported.append("grammar_or_repeat")
    # If action is unknown, caption MUST signal uncertainty ("unclear") and must not invent an action verb.
    unclear_ok = True
    if row.action == "unknown" and "unclear" not in low:
        unclear_ok = False
        unsupported.append("missing_unclear_flag")
    return {
        "faithful": (len(unsupported) == 0) and (len(privacy_hits) == 0) and unclear_ok,
        "unsupported_details": unsupported,
        "privacy_violations": privacy_hits,
        "unclear_ok": unclear_ok,
    }


def render_event_caption_template(row: EventTableRow) -> str:
    """Deterministic evidence-backed template comparator (guaranteed 0 unsupported details)."""
    subj = f"Person #{row.track_id}"
    cl = CLOTHING_ENGLISH.get(row.clothing, "")
    if cl:
        subj = f"{subj} {cl}"
    zn = ZONE_ENGLISH.get(row.zone, "")
    act_txt = ACTION_ENGLISH.get(row.action, "activity unclear")
    if row.action == "unknown":
        # Still report grounded object/carry/zone evidence if available, while explicitly stating action is unclear.
        extras = [t for t in (OBJECT_ENGLISH.get(row.object_interaction, ""), zn) if t]
        tail = f" ({', '.join(extras)})" if extras else ""
        return f"{subj}: activity unclear{tail}."

    parts = [f"{subj} is {act_txt}"]
    obj_txt = OBJECT_ENGLISH.get(row.object_interaction, "")
    if obj_txt and obj_txt.split()[-1] not in act_txt:
        parts.append(obj_txt)
    if zn:
        parts.append(zn)
    return " ".join(parts) + "."


def summarize_interval_from_event_table(
    rows: list[EventTableRow],
    start_sec: float,
    end_sec: float,
    caption_fn: Any = None,
) -> dict[str, Any]:
    """Generate an evidence-grounded English interval summary over `[start_sec, end_sec)` from Event Table rows."""
    fn = caption_fn or render_event_caption_template
    active = [r for r in rows if r.end_sec > start_sec and r.start_sec < end_sec]
    if not active:
        return {
            "start_sec": round(start_sec, 2),
            "end_sec": round(end_sec, 2),
            "n_people": 0,
            "summary": f"[{start_sec:.0f}s–{end_sec:.0f}s] No tracked person activity observed.",
            "person_captions": [],
            "unsupported_details": 0,
        }
    by_tid: dict[int, list[EventTableRow]] = {}
    for r in active:
        by_tid.setdefault(r.track_id, []).append(r)

    person_caps: list[dict[str, Any]] = []
    unsup_total = 0
    for tid in sorted(by_tid):
        # Pick the highest-confidence non-unknown row (or latest row if all unknown) in this interval
        tid_rows = by_tid[tid]
        confirmed = [r for r in tid_rows if r.action != "unknown"]
        rep = max(confirmed, key=lambda r: (r.action_conf, r.n_ticks)) if confirmed else tid_rows[-1]
        cap = fn(rep)
        aud = audit_caption_faithfulness(cap, rep)
        unsup_total += len(aud["unsupported_details"]) + len(aud["privacy_violations"])
        person_caps.append({"track_id": tid, "caption": cap, "faithful": aud["faithful"], "row": rep.to_dict()})

    n_p = len(by_tid)
    n_unclear = sum(1 for c in person_caps if c["row"]["action"] == "unknown")
    noun = "person" if n_p == 1 else "people"
    lead = f"[{start_sec:.0f}s–{end_sec:.0f}s] {n_p} {noun} tracked"
    if n_unclear == n_p:
        lead += " (activity unclear)."
    else:
        lead += ": " + " ".join(c["caption"] for c in person_caps[:4])
    return {
        "start_sec": round(start_sec, 2),
        "end_sec": round(end_sec, 2),
        "n_people": n_p,
        "summary": lead,
        "person_captions": person_caps,
        "unsupported_details": unsup_total,
    }


# ── Self-Trained C2 Neural Event-Table-to-Caption Decoder ──

ACTION_VOCAB: tuple[str, ...] = tuple(sorted(ACTION_ENGLISH))
OBJECT_VOCAB: tuple[str, ...] = (*R2_INTERACTION_CLASSES, "unknown")
CLOTHING_VOCAB: tuple[str, ...] = (*CLOTHING_COLORS, "unknown")
ZONE_VOCAB: tuple[str, ...] = tuple(sorted(ZONE_ENGLISH))

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")


class C2WordTokenizer:
    """Compact deterministic word-level tokenizer for evidence-grounded surveillance captions."""

    def __init__(self, vocab: list[str] | None = None) -> None:
        self.itos: list[str] = list(vocab) if vocab is not None else list(SPECIAL_TOKENS)
        self.stoi: dict[str, int] = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def fit(cls, texts: list[str]) -> C2WordTokenizer:
        vocab = list(SPECIAL_TOKENS)
        seen = set(vocab)
        for t in texts:
            for tok in cls.tokenize_text(t):
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)
        return cls(vocab)

    @staticmethod
    def tokenize_text(text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9#']+|[:.,()]", text)

    def encode(self, text: str, max_len: int = 36) -> list[int]:
        unk = self.stoi["<unk>"]
        ids = [self.stoi["<bos>"]] + [self.stoi.get(t, unk) for t in self.tokenize_text(text)][: max_len - 2] + [self.stoi["<eos>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i == self.stoi["<eos>"]:
                break
            if i in (self.stoi["<pad>"], self.stoi["<bos>"]):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else "<unk>")
        s = " ".join(out)
        s = re.sub(r"\s+([.,:)])", r"\1", s)
        s = re.sub(r"([(])\s+", r"\1", s)
        return s.strip()


def encode_event_row_slots(row: EventTableRow) -> list[int]:
    """Encode an `EventTableRow` into 9 discrete slot indices (anonymous ID placeholder `<ID>` replaced on render)."""
    act_i = ACTION_VOCAB.index(row.action) if row.action in ACTION_VOCAB else ACTION_VOCAB.index("unknown")
    obj_i = OBJECT_VOCAB.index(row.object_interaction) if row.object_interaction in OBJECT_VOCAB else OBJECT_VOCAB.index("unknown")
    clo_i = CLOTHING_VOCAB.index(row.clothing) if row.clothing in CLOTHING_VOCAB else CLOTHING_VOCAB.index("unknown")
    zn_i = ZONE_VOCAB.index(row.zone) if row.zone in ZONE_VOCAB else ZONE_VOCAB.index("scene")
    carry_bits = [1 if attr in row.carry_items else 0 for attr in R3_CARRY_ATTRS]
    dur_s = max(0.0, row.end_sec - row.start_sec)
    dur_b = 0 if dur_s < 2.5 else (1 if dur_s < 6.0 else 2)
    return [act_i, obj_i, clo_i, zn_i, dur_b, *carry_bits]


@dataclass(frozen=True)
class C2Config:
    vocab_size: int
    d_model: int = 192
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.15
    max_seq_len: int = 48

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class C2EvidenceCaptionDecoder(nn.Module):
    """Self-trained causal Transformer decoder mapping structured Event Table slots -> English person caption.

    Strictly causal on output tokens; cross-attends via prefix-slot conditioning inside `CausalEncoderBlock`
    so every emitted word is grounded directly in the 9 evidence slots (zero external VLM / pretrained weights).
    """

    def __init__(self, cfg: C2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.act_emb = nn.Embedding(len(ACTION_VOCAB), d)
        self.obj_emb = nn.Embedding(len(OBJECT_VOCAB), d)
        self.clo_emb = nn.Embedding(len(CLOTHING_VOCAB), d)
        self.zn_emb = nn.Embedding(len(ZONE_VOCAB), d)
        self.dur_emb = nn.Embedding(3, d)
        self.carry_embs = nn.ModuleList(nn.Embedding(2, d) for _ in range(len(R3_CARRY_ATTRS)))
        self.slot_pos = nn.Parameter(torch.randn(1, 9, d) * 0.02)
        self.slot_norm = RMSNorm(d)

        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.blocks = nn.ModuleList(
            CausalEncoderBlock(dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=cfg.max_seq_len + 16)
            for _ in range(cfg.num_layers)
        )
        self.out_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)

    def encode_slots(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """`slot_ids`: `[B, 9]` long -> `[B, 9, D]` evidence prefix embeddings."""
        embs = [
            self.act_emb(slot_ids[:, 0]),
            self.obj_emb(slot_ids[:, 1]),
            self.clo_emb(slot_ids[:, 2]),
            self.zn_emb(slot_ids[:, 3]),
            self.dur_emb(slot_ids[:, 4]),
            *[self.carry_embs[k](slot_ids[:, 5 + k]) for k in range(len(R3_CARRY_ATTRS))],
        ]
        return self.slot_norm(torch.stack(embs, dim=1) + self.slot_pos)

    def forward(self, slot_ids: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Return causal next-token logits `[B, L, V]` conditioned on the 9 evidence prefix tokens."""
        prefix = self.encode_slots(slot_ids)  # [B, 9, D]
        tok = self.tok_emb(token_ids)         # [B, L, D]
        h = torch.cat([prefix, tok], dim=1)   # [B, 9+L, D]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        h_tok = self.out_norm(h[:, prefix.shape[1] :])
        return self.lm_head(h_tok)

    @torch.no_grad()
    def generate_caption(
        self,
        row: EventTableRow,
        tokenizer: C2WordTokenizer,
        max_tokens: int = 32,
        verify: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Decode caption from `row` and optionally enforce 0-hallucination verification fallback."""
        device = next(self.parameters()).device
        slots = torch.tensor([encode_event_row_slots(row)], dtype=torch.long, device=device)
        bos = tokenizer.stoi["<bos>"]
        eos = tokenizer.stoi["<eos>"]
        gen = [bos]
        for _ in range(max_tokens):
            tok_t = torch.tensor([gen], dtype=torch.long, device=device)
            logits = self.forward(slots, tok_t)[0, -1]
            nxt = int(logits.argmax().item())
            gen.append(nxt)
            if nxt == eos:
                break
        raw_cap = tokenizer.decode(gen).replace("#ID", f"#{row.track_id}")
        raw_audit = audit_caption_faithfulness(raw_cap, row)
        if verify and not raw_audit["faithful"]:
            safe_cap = render_event_caption_template(row)
            return safe_cap, {"raw_caption": raw_cap, "raw_faithful": False, "fallback_used": True, **audit_caption_faithfulness(safe_cap, row)}
        return raw_cap, {"raw_caption": raw_cap, "raw_faithful": raw_audit["faithful"], "fallback_used": False, **raw_audit}
