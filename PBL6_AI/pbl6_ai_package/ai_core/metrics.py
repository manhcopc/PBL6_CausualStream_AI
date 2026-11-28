"""Online Live Score (LS, wLS, hLS, hwLS) & Full-Sentence Captioning Metrics (BLEU, METEOR, ROUGE-L, CIDEr).

Grounded in Blanco-Fernandez et al. (arXiv:2406.14206v2).
"""

import math
import re
from collections import Counter

_TOK_RE = re.compile(r"[a-z0-9']+")


def tokenize_caption(text: str) -> list[str]:
    return _TOK_RE.findall(str(text).lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def _stem4(tok: str) -> str:
    if len(tok) <= 4:
        return tok
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def meteor_sentence_score(prediction: str, reference: str) -> float:
    """Pure-Python METEOR score (exact + light-stem alignment with chunk fragmentation penalty)."""
    p_toks = tokenize_caption(prediction)
    r_toks = tokenize_caption(reference)
    if not p_toks or not r_toks:
        return 0.0

    used_r: set[int] = set()
    matches: list[tuple[int, int]] = []
    # Stage 1: exact unigram matches
    for pi, pt in enumerate(p_toks):
        for ri, rt in enumerate(r_toks):
            if ri not in used_r and pt == rt:
                used_r.add(ri)
                matches.append((pi, ri))
                break
    # Stage 2: light stem matches for remaining tokens
    matched_p = {m[0] for m in matches}
    for pi, pt in enumerate(p_toks):
        if pi in matched_p:
            continue
        ps = _stem4(pt)
        for ri, rt in enumerate(r_toks):
            if ri not in used_r and ps == _stem4(rt):
                used_r.add(ri)
                matches.append((pi, ri))
                break

    m = len(matches)
    if m == 0:
        return 0.0
    prec = m / len(p_toks)
    rec = m / len(r_toks)
    # Standard METEOR harmonic mean weighting recall 9:1 over precision
    f_mean = (10.0 * prec * rec) / max(1e-8, rec + 9.0 * prec)

    matches.sort(key=lambda x: x[0])
    chunks = 1
    for i in range(1, m):
        if matches[i][1] != matches[i - 1][1] + 1:
            chunks += 1
    penalty = 0.5 * ((chunks / m) ** 3)
    return float(max(0.0, f_mean * (1.0 - penalty)))


def text_similarity_scores(prediction: str, reference: str) -> dict[str, float]:
    """Compute per-segment exact match, BLEU-1, ROUGE-L, METEOR, and token F1."""
    pred_toks = tokenize_caption(prediction)
    ref_toks = tokenize_caption(reference)
    if not pred_toks or not ref_toks:
        return {"exact": 0.0, "bleu1": 0.0, "rouge_l": 0.0, "meteor": 0.0, "token_f1": 0.0}

    exact = 1.0 if prediction.lower().strip() == reference.lower().strip() else 0.0

    # BLEU-1 with brevity penalty
    p_cnt = _ngrams(pred_toks, 1)
    r_cnt = _ngrams(ref_toks, 1)
    overlap = sum(min(c, r_cnt[g]) for g, c in p_cnt.items())
    prec = overlap / len(pred_toks)
    bp = 1.0 if len(pred_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(pred_toks))
    bleu1 = bp * prec

    # ROUGE-L via LCS
    m, n = len(pred_toks), len(ref_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_toks[i - 1] == ref_toks[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        rouge_l = 0.0
        token_f1 = 0.0
    else:
        r_prec = lcs / m
        r_rec = lcs / n
        rouge_l = 2.0 * r_prec * r_rec / (r_prec + r_rec)
        rec = overlap / len(ref_toks)
        token_f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    meteor = meteor_sentence_score(prediction, reference)
    return {
        "exact": exact,
        "bleu1": float(bleu1),
        "rouge_l": float(rouge_l),
        "meteor": float(meteor),
        "token_f1": float(token_f1),
    }


def compute_caption_corpus_metrics(
    predictions: list[str],
    references_list: list[list[str]],
) -> dict[str, float]:
    """Compute corpus BLEU-1..4, METEOR, ROUGE-L, and CIDEr (multi-reference)."""
    assert len(predictions) == len(references_list)
    n_items = len(predictions)
    if n_items == 0:
        return {
            "bleu1": 0.0,
            "bleu2": 0.0,
            "bleu3": 0.0,
            "bleu4": 0.0,
            "meteor": 0.0,
            "rouge_l": 0.0,
            "cider": 0.0,
            "avg_pred_words": 0.0,
        }

    pred_toks_all = [tokenize_caption(p) for p in predictions]
    refs_toks_all = [[tokenize_caption(r) for r in refs if r.strip()] or [[]] for refs in references_list]

    # 1. Corpus BLEU-1..4 with smooth floor (Chen & Cherry method 1 for zero higher-order counts)
    clipped = [0] * 4
    totals = [0] * 4
    cand_len = 0
    ref_len = 0
    for p_toks, r_list in zip(pred_toks_all, refs_toks_all):
        cand_len += len(p_toks)
        # Closest reference length per standard Papineni BLEU
        best_rlen = min((len(r) for r in r_list), key=lambda rl: (abs(rl - len(p_toks)), rl))
        ref_len += best_rlen
        for n in range(1, 5):
            p_ng = _ngrams(p_toks, n)
            max_r_ng: Counter = Counter()
            for r in r_list:
                r_ng = _ngrams(r, n)
                for g, c in r_ng.items():
                    if c > max_r_ng[g]:
                        max_r_ng[g] = c
            clipped[n - 1] += sum(min(c, max_r_ng[g]) for g, c in p_ng.items())
            totals[n - 1] += max(0, len(p_toks) - n + 1)

    bp = 1.0 if cand_len >= ref_len else math.exp(1.0 - ref_len / max(1, cand_len))
    precs = []
    for k in range(4):
        if totals[k] == 0:
            precs.append(0.0)
        elif clipped[k] > 0:
            precs.append(clipped[k] / totals[k])
        else:
            precs.append(1.0 / (2.0 * totals[k]))  # tiny smoothing only when zero

    bleus = {}
    for max_n in range(1, 5):
        if any(p <= 0.0 for p in precs[:max_n]):
            bleus[f"bleu{max_n}"] = 0.0
        else:
            log_avg = sum(math.log(p) for p in precs[:max_n]) / max_n
            bleus[f"bleu{max_n}"] = float(bp * math.exp(log_avg))

    # 2. Multi-reference ROUGE-L & METEOR (max over references per sample)
    rouge_vals = []
    meteor_vals = []
    for pred, refs in zip(predictions, references_list):
        valid_refs = [r for r in refs if r.strip()]
        if not valid_refs:
            rouge_vals.append(0.0)
            meteor_vals.append(0.0)
        else:
            rouge_vals.append(max(text_similarity_scores(pred, r)["rouge_l"] for r in valid_refs))
            meteor_vals.append(max(meteor_sentence_score(pred, r) for r in valid_refs))

    # 3. Standard CIDEr (TF-IDF weighted 1..4-gram cosine similarity * 10.0)
    df: list[Counter] = [Counter() for _ in range(4)]
    for r_list in refs_toks_all:
        for n in range(1, 5):
            seen_g = set()
            for r in r_list:
                seen_g.update(_ngrams(r, n).keys())
            for g in seen_g:
                df[n - 1][g] += 1

    log_n = math.log(max(2, n_items))

    def _tfidf_vec(toks: list[str], n: int) -> tuple[dict, float]:
        ng = _ngrams(toks, n)
        if not ng:
            return {}, 0.0
        vec = {}
        norm_sq = 0.0
        for g, c in ng.items():
            idf = max(0.0, log_n - math.log(max(1, df[n - 1].get(g, 1))))
            w = float(c) * idf
            vec[g] = w
            norm_sq += w * w
        return vec, math.sqrt(norm_sq)

    cider_scores = []
    for p_toks, r_list in zip(pred_toks_all, refs_toks_all):
        per_n = []
        for n in range(1, 5):
            pv, pn = _tfidf_vec(p_toks, n)
            if pn <= 1e-12:
                per_n.append(0.0)
                continue
            sims = []
            for r in r_list:
                rv, rn = _tfidf_vec(r, n)
                if rn <= 1e-12:
                    sims.append(0.0)
                else:
                    dot = sum(w * rv.get(g, 0.0) for g, w in pv.items())
                    # Gaussian length penalty (sigma=6) per CIDEr-D
                    delta = len(p_toks) - len(r)
                    len_pen = math.exp(-(delta * delta) / (2.0 * 36.0))
                    sims.append((dot / (pn * rn)) * len_pen)
            per_n.append(sum(sims) / max(1, len(sims)))
        cider_scores.append(10.0 * sum(per_n) / 4.0)

    return {
        "bleu1": bleus["bleu1"],
        "bleu2": bleus["bleu2"],
        "bleu3": bleus["bleu3"],
        "bleu4": bleus["bleu4"],
        "meteor": float(sum(meteor_vals) / n_items),
        "rouge_l": float(sum(rouge_vals) / n_items),
        "cider": float(sum(cider_scores) / n_items),
        "avg_pred_words": float(sum(len(t) for t in pred_toks_all) / n_items),
    }


def _tiou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(1e-8, (a[1] - a[0]) + (b[1] - b[0]) - inter)
    return inter / union


class LiveScoreEvaluator:
    """Implements LS, wLS, hLS, and hwLS (Eqs. 2-7 in Section 3.3.2 of arXiv:2406.14206v2).

    At each stream step t'_n = n * dt:
    - If ground truth is active (has events) and predicted caption overlaps (tIoU >= thresh):
      score gamma_n = similarity(pred, gt); fp_n = 0 if exact/matched else 1 (if caption emitted with 0 overlap).
    - If ground truth is silence (no active event):
      - If model stays silent (no emitted caption): gamma_n = 1.0 (correct abstention), fp_n = 0.
      - If model emits a false-positive caption: gamma_n = 0.0, fp_n = 1 (penalized via e^-beta).
    """

    def __init__(self, history_window: int = 5, tiou_threshold: float = 0.001):
        self.history_window = max(1, int(history_window))
        self.tiou_threshold = float(tiou_threshold)

    def evaluate_stream(self, steps: list[dict], scorer: str = "exact") -> dict:
        gammas: list[float] = []
        fps: list[int] = []
        timeline: list[dict] = []

        active_total = 0
        active_correct = 0
        silence_total = 0
        silence_correct = 0
        false_positives = 0

        for step_idx, item in enumerate(steps):
            gt_events = item.get("gt_events", [])  # list of {'start', 'end', 'caption'}
            preds = item.get("predictions", [])  # list of {'start', 'end', 'caption'}

            if not gt_events:
                silence_total += 1
                if not preds:
                    gamma = 1.0
                    fp = 0
                    silence_correct += 1
                else:
                    gamma = 0.0
                    fp = 1
                    false_positives += 1
            else:
                active_total += 1
                if not preds:
                    gamma = 0.0
                    fp = 0
                else:
                    matched_scores = []
                    any_overlap = False
                    for gt in gt_events:
                        gt_span = (float(gt["start"]), float(gt["end"]))
                        best_for_gt = 0.0
                        for pr in preds:
                            pr_span = (float(pr["start"]), float(pr["end"]))
                            if _tiou(pr_span, gt_span) >= self.tiou_threshold:
                                any_overlap = True
                                s = text_similarity_scores(pr["caption"], gt["caption"])[scorer]
                                best_for_gt = max(best_for_gt, s)
                        matched_scores.append(best_for_gt)
                    gamma = sum(matched_scores) / len(matched_scores)
                    fp = 0 if any_overlap else 1
                    if not any_overlap:
                        false_positives += 1
                    if gamma >= 0.999:
                        active_correct += 1

            gammas.append(float(gamma))
            fps.append(int(fp))

            k = len(gammas)
            ls_t = sum(gammas) / k
            beta_all = sum(fps) / k
            wls_t = ls_t * math.exp(-beta_all)

            win_g = gammas[-self.history_window :]
            win_fp = fps[-self.history_window :]
            hls_t = sum(win_g) / len(win_g)
            beta_w = sum(win_fp) / len(win_fp)
            hwls_t = hls_t * math.exp(-beta_w)

            timeline.append(
                {
                    "step": step_idx + 1,
                    "gamma": float(gamma),
                    "fp": int(fp),
                    "LS": float(ls_t),
                    "wLS": float(wls_t),
                    "hLS": float(hls_t),
                    "hwLS": float(hwls_t),
                }
            )

        final = timeline[-1] if timeline else {"LS": 0.0, "wLS": 0.0, "hLS": 0.0, "hwLS": 0.0}
        return {
            "scorer": scorer,
            "steps": len(steps),
            "active_total": active_total,
            "active_correct": active_correct,
            "active_accuracy": active_correct / max(1, active_total),
            "silence_total": silence_total,
            "silence_correct": silence_correct,
            "silence_specificity": silence_correct / max(1, silence_total),
            "false_positives": false_positives,
            "false_positive_rate": false_positives / max(1, len(steps)),
            "LS": final["LS"],
            "wLS": final["wLS"],
            "hLS": final["hLS"],
            "hwLS": final["hwLS"],
            "timeline": timeline,
        }


def compute_live_scores(
    steps: list[dict],
    history_window: int = 5,
    scorers: tuple[str, ...] = ("exact", "bleu1", "rouge_l"),
) -> dict:
    evaluator = LiveScoreEvaluator(history_window=history_window)
    return {s: evaluator.evaluate_stream(steps, scorer=s) for s in scorers}


def compute_boundary_f1(
    pred_boundaries_list: list[list[float]],
    gt_boundaries_list: list[list[float]],
    tolerances: tuple[float, ...] = (2.0, 4.0, 6.0),
) -> dict:
    """Compute Event Boundary Detection Precision, Recall, and F1 across temporal tolerances (seconds)."""
    assert len(pred_boundaries_list) == len(gt_boundaries_list)
    out: dict = {"num_streams": len(pred_boundaries_list), "by_tol": {}}

    all_errors: list[float] = []
    for preds, gts in zip(pred_boundaries_list, gt_boundaries_list):
        if preds and gts:
            for g in gts:
                all_errors.append(min(abs(float(p) - float(g)) for p in preds))
    out["mean_abs_error_sec"] = float(sum(all_errors) / len(all_errors)) if all_errors else 0.0

    f1_vals: list[float] = []
    for tol in tolerances:
        tp = fp = fn = 0
        for preds, gts in zip(pred_boundaries_list, gt_boundaries_list):
            p_sorted = [float(x) for x in preds]
            g_sorted = [float(x) for x in gts]
            pairs: list[tuple[float, int, int]] = []
            for pi, pv in enumerate(p_sorted):
                for gi, gv in enumerate(g_sorted):
                    d = abs(pv - gv)
                    if d <= float(tol) + 1e-6:
                        pairs.append((d, pi, gi))
            pairs.sort(key=lambda x: x[0])
            used_p: set[int] = set()
            used_g: set[int] = set()
            matched = 0
            for _d, pi, gi in pairs:
                if pi not in used_p and gi not in used_g:
                    used_p.add(pi)
                    used_g.add(gi)
                    matched += 1
            tp += matched
            fp += len(p_sorted) - matched
            fn += len(g_sorted) - matched

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        key = f"tol_{tol:g}s"
        out["by_tol"][key] = {
            "tolerance_sec": float(tol),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
        f1_vals.append(f1)

    out["avg_f1"] = float(sum(f1_vals) / max(1, len(f1_vals)))
    std_key = f"tol_{tolerances[len(tolerances) // 2]:g}s" if tolerances else ""
    out["f1_primary"] = float(out["by_tol"][std_key]["f1"]) if std_key in out["by_tol"] else out["avg_f1"]
    return out


def compute_chapter_localization_metrics(
    pred_chapters_list: list[list[dict]],
    gt_chapters_list: list[list[dict]],
    tiou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict:
    """Evaluate predicted multi-event chapters: Proposal F1 @ tIoU + Matched Chapter Captioning metrics."""
    assert len(pred_chapters_list) == len(gt_chapters_list)
    by_tiou: dict = {}
    matched_preds_03: list[str] = []
    matched_refs_03: list[list[str]] = []

    for thr in tiou_thresholds:
        tp = fp = fn = 0
        for preds, gts in zip(pred_chapters_list, gt_chapters_list):
            pairs: list[tuple[float, int, int]] = []
            for pi, pr in enumerate(preds):
                ps = (float(pr["start"]), float(pr["end"]))
                for gi, gt in enumerate(gts):
                    gs = (float(gt["start"]), float(gt["end"]))
                    ov = _tiou(ps, gs)
                    if ov >= thr:
                        pairs.append((ov, pi, gi))
            pairs.sort(key=lambda x: x[0], reverse=True)
            used_p: set[int] = set()
            used_g: set[int] = set()
            matched = 0
            for _ov, pi, gi in pairs:
                if pi not in used_p and gi not in used_g:
                    used_p.add(pi)
                    used_g.add(gi)
                    matched += 1
                    if abs(thr - tiou_thresholds[0]) < 1e-6:
                        matched_preds_03.append(str(preds[pi].get("caption", "")))
                        refs = gts[gi].get("references") or [str(gts[gi].get("caption", ""))]
                        matched_refs_03.append([str(r) for r in refs if str(r).strip()] or [""])
            tp += matched
            fp += len(preds) - matched
            fn += len(gts) - matched
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        by_tiou[f"tiou_{thr:.1f}"] = {
            "tiou": float(thr),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }

    cap_metrics = (
        compute_caption_corpus_metrics(matched_preds_03, matched_refs_03)
        if matched_preds_03
        else compute_caption_corpus_metrics([], [])
    )
    avg_seg_f1 = sum(v["f1"] for v in by_tiou.values()) / max(1, len(by_tiou))
    return {
        "by_tiou": by_tiou,
        "avg_segment_f1": float(avg_seg_f1),
        "matched_chapter_count": len(matched_preds_03),
        "matched_caption_metrics": cap_metrics,
    }
