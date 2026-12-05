"""YouCook2 annotation conversion, deterministic stratified splitting, coverage, and centroid helper.

Pure Python and NumPy only. Converts official `youcookii_annotations_trainval.json` entries into the
`{vid: {"duration": float, "timestamps": [[s, e], ...], "sentences": [...]}}` format read by
`scripts.lvc_live_score.load_ground_truth` and `scripts.train_pt_c1`.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

SPLIT_SEED = 20261202
DEV_FRACTION = 0.1


def extract_database(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the per-video mapping from a parsed YouCook2 JSON object or bare database dict."""
    db = raw.get("database")
    return db if isinstance(db, dict) else raw


def convert_video(entry: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Convert one YouCook2 video entry, clipping segments to [0, duration] and dropping e <= s."""
    duration = max(0.0, float(entry["duration"]))
    timestamps: list[list[float]] = []
    sentences: list[str] = []
    dropped = 0
    for ann in entry.get("annotations", []):
        raw_s, raw_e = ann["segment"]
        s = max(0.0, min(duration, float(raw_s)))
        e = max(0.0, min(duration, float(raw_e)))
        if e <= s:
            dropped += 1
            continue
        timestamps.append([s, e])
        sentences.append(str(ann["sentence"]).strip())
    return {"duration": duration, "timestamps": timestamps, "sentences": sentences}, dropped


def convert_annotations(raw: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Convert all videos in a YouCook2 database and count kept/dropped segments."""
    db = extract_database(raw)
    converted: dict[str, dict[str, Any]] = {}
    total_segments = 0
    kept_segments = 0
    dropped_segments = 0
    empty_videos = 0
    for vid, entry in db.items():
        conv, dropped = convert_video(entry)
        converted[vid] = conv
        kept = len(conv["timestamps"])
        total_segments += kept + dropped
        kept_segments += kept
        dropped_segments += dropped
        if conv["duration"] <= 0.0 or kept == 0:
            empty_videos += 1
    stats = {
        "videos": len(db),
        "total_segments": total_segments,
        "kept_segments": kept_segments,
        "dropped_segments": dropped_segments,
        "empty_videos": empty_videos,
    }
    return converted, stats


def make_splits(
    raw: dict[str, Any],
    seed: int = SPLIT_SEED,
    dev_fraction: float = DEV_FRACTION,
) -> dict[str, list[str]]:
    """Split official validation -> test and official training -> deterministic stratified train/dev."""
    db = extract_database(raw)
    test_ids = sorted(vid for vid, entry in db.items() if entry.get("subset") == "validation")
    by_recipe: dict[str, list[str]] = {}
    for vid, entry in db.items():
        if entry.get("subset") == "training":
            recipe = str(entry.get("recipe_type", ""))
            by_recipe.setdefault(recipe, []).append(vid)

    rng = random.Random(seed)
    train_ids: list[str] = []
    dev_ids: list[str] = []
    for recipe in sorted(by_recipe):
        ids = sorted(by_recipe[recipe])
        n = len(ids)
        k = max(1, round(dev_fraction * n)) if n >= 2 else 0
        picked = set(rng.sample(ids, k)) if k else set()
        dev_ids.extend(v for v in ids if v in picked)
        train_ids.extend(v for v in ids if v not in picked)

    train_ids.sort()
    dev_ids.sort()
    if (set(train_ids) & set(dev_ids)) or (set(train_ids) & set(test_ids)) or (set(dev_ids) & set(test_ids)):
        raise ValueError("train, dev, and test splits must be disjoint")
    return {"train": train_ids, "dev": dev_ids, "test": test_ids}


def apply_coverage(
    splits: dict[str, list[str]],
    converted: dict[str, dict[str, Any]],
    available_vids: Iterable[str],
) -> tuple[dict[str, list[str]], dict[str, dict[str, int | float]]]:
    """Filter splits to videos present locally with usable annotations; raise if any split is empty."""
    avail = set(available_vids)
    filtered: dict[str, list[str]] = {}
    coverage: dict[str, dict[str, int | float]] = {}
    for name in ("train", "dev", "test"):
        ids = list(splits[name])
        with_video = [v for v in ids if v in avail]
        used = [
            v for v in with_video
            if v in converted and converted[v]["duration"] > 0.0 and converted[v]["timestamps"]
        ]
        if not used:
            raise ValueError(
                f"YouCook2 split {name!r} is empty after coverage filtering "
                f"(annotated={len(ids)}, with_video={len(with_video)})"
            )
        annotated = len(ids)
        filtered[name] = used
        coverage[name] = {
            "annotated": annotated,
            "with_video": len(with_video),
            "used": len(used),
            "share_used": len(used) / annotated if annotated else 0.0,
        }
    return filtered, coverage


def prepare_youcook2(
    raw: dict[str, Any],
    available_vids: Iterable[str],
    seed: int = SPLIT_SEED,
    dev_fraction: float = DEV_FRACTION,
) -> dict[str, Any]:
    """Run conversion, stratified splitting, and local-video coverage filtering."""
    converted, seg_stats = convert_annotations(raw)
    splits = make_splits(raw, seed=seed, dev_fraction=dev_fraction)
    filtered, split_cov = apply_coverage(splits, converted, available_vids)
    trainval_ids = filtered["train"] + filtered["dev"]
    return {
        "ann_trainval": {v: converted[v] for v in trainval_ids},
        "ann_test": {v: converted[v] for v in filtered["test"]},
        "splits": filtered,
        "all_ids": sorted(set(trainval_ids) | set(filtered["test"])),
        "coverage": {**split_cov, "segments": seg_stats},
    }


def _unigram_occurrence_matrix(unique_sents: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode unique sentences into binary multiset-occurrence indicators `(U, V)` and lengths `(U,)`."""
    tok_lists = [s.lower().split() for s in unique_sents]
    lengths = np.array([len(t) for t in tok_lists], dtype=np.float32)
    doc_freq: dict[tuple[str, int], int] = {}
    occ_lists: list[list[tuple[str, int]]] = []
    for toks in tok_lists:
        seen: dict[str, int] = {}
        occs: list[tuple[str, int]] = []
        for w in toks:
            idx = seen.get(w, 0)
            seen[w] = idx + 1
            key = (w, idx)
            occs.append(key)
            doc_freq[key] = doc_freq.get(key, 0) + 1
        occ_lists.append(occs)
    shared = [k for k, df in doc_freq.items() if df >= 2]
    vocab = {k: i for i, k in enumerate(shared)}
    mat = np.zeros((len(unique_sents), len(vocab)), dtype=np.float32)
    for row, occs in enumerate(occ_lists):
        for key in occs:
            col = vocab.get(key)
            if col is not None:
                mat[row, col] = 1.0
    return mat, lengths


def select_centroid_sentence(sentences: Sequence[str], chunk_size: int = 512) -> tuple[str, float]:
    """Return the sentence with highest mean unigram F1 (lowercase whitespace tokens) against all inputs."""
    if not sentences:
        raise ValueError("Cannot select centroid sentence from an empty sequence")
    counts: dict[str, int] = {}
    for sent in sentences:
        counts[sent] = counts.get(sent, 0) + 1
    unique_sents = sorted(counts)
    weights = np.array([counts[s] for s in unique_sents], dtype=np.float32)
    total = float(weights.sum())
    mat, lengths = _unigram_occurrence_matrix(unique_sents)

    u = len(unique_sents)
    mean_f1 = np.zeros(u, dtype=np.float64)
    for start in range(0, u, chunk_size):
        end = min(u, start + chunk_size)
        common = mat[start:end] @ mat.T
        rows = np.arange(end - start)
        common[rows, start + rows] = lengths[start:end]
        denom = np.maximum(lengths[start:end, None] + lengths[None, :], 1.0)
        f1 = (2.0 * common) / denom
        mean_f1[start:end] = (f1 @ weights) / total

    best_idx = int(np.argmax(mean_f1))
    return unique_sents[best_idx], float(mean_f1[best_idx])
