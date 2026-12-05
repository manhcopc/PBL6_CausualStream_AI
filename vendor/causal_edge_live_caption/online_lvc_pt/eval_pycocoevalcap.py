"""Official CVPR 2024 `pycocoevalcap` + Java `meteor-1.5.jar` evaluator for Direction A.

Provides exact Stanford CoreNLP `PTBTokenizer`, `Bleu(4)`, Java `METEOR-1.5` (with
`-Duser.language=en -Duser.country=US -norm -a data/paraphrase-en.gz` so workspace paths
containing spaces like `D:\\New folder` never double-URL-encode in `meteor-1.5.jar`),
`Rouge`, `Cider`, and exact Fujita et al. (ECCV 2020) `SODA_c` with Java `METEOR-1.5`.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Self

import numpy as np


def _clean_meteor_text(text: str) -> str:
    """Sanitize caption for `meteor-1.5.jar -stdio` protocol (no newlines or `|||`)."""
    cleaned = " ".join(str(text).replace("|||", " ").replace("\r", " ").replace("\n", " ").split()).strip()
    return cleaned if cleaned else "."


def _ptb_tokenize_mapping(id_to_texts: dict[Any, list[str]]) -> dict[Any, list[str]]:
    """Run official Stanford CoreNLP `PTBTokenizer` on `{id: [text, ...]}`."""
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if not id_to_texts:
        return {}
    payload = {
        k: [{"caption": _clean_meteor_text(t)} for t in texts]
        for k, texts in id_to_texts.items()
    }
    tok = PTBTokenizer()
    tokenized = tok.tokenize(payload)
    # Guarantee every key survives even if a caption was punctuation-only.
    out: dict[Any, list[str]] = {}
    for k, texts in id_to_texts.items():
        toks = tokenized.get(k, [])
        if len(toks) != len(texts):
            toks = [_clean_meteor_text(t).lower() for t in texts]
        out[k] = [t if t.strip() else "." for t in toks]
    return out


class OfficialJavaMeteor:
    """Space-safe, persistent-JVM wrapper around `pycocoevalcap/meteor/meteor-1.5.jar`."""

    def __init__(self, meteor_dir: Path | None = None, heap_gb: int = 2) -> None:
        if meteor_dir is None:
            import pycocoevalcap.meteor.meteor as _m

            meteor_dir = Path(_m.__file__).resolve().parent
        self.meteor_dir = Path(meteor_dir)
        jar_path = self.meteor_dir / "meteor-1.5.jar"
        para_path = self.meteor_dir / "data" / "paraphrase-en.gz"
        if not jar_path.is_file():
            raise FileNotFoundError(f"meteor-1.5.jar not found at {jar_path}")
        if not para_path.is_file():
            raise FileNotFoundError(f"paraphrase-en.gz not found at {para_path}")

        self.cmd = [
            "java",
            "-Duser.language=en",
            "-Duser.country=US",
            f"-Xmx{int(heap_gb)}G",
            "-jar",
            "meteor-1.5.jar",
            "-",
            "-",
            "-stdio",
            "-l",
            "en",
            "-norm",
            "-a",
            "data/paraphrase-en.gz",
        ]
        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            self.cmd,
            cwd=str(self.meteor_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._lock = threading.Lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        with contextlib.suppress(OSError):
            if proc.stdin is not None:
                proc.stdin.close()
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.SubprocessError):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                proc.kill()
                proc.wait(timeout=2.0)

    def __del__(self) -> None:
        self.close()

    def _require_alive(self) -> subprocess.Popen[bytes]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("OfficialJavaMeteor process is closed.")
        if self._proc.poll() is not None:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"meteor-1.5.jar exited early (rc={self._proc.returncode}): {err}")
        return self._proc

    def _stat(self, hyp: str, refs: list[str]) -> str:
        proc = self._require_alive()
        assert proc.stdin is not None and proc.stdout is not None
        h = _clean_meteor_text(hyp)
        rs = [_clean_meteor_text(r) for r in refs]
        line = " ||| ".join(("SCORE", " ||| ".join(rs), h)) + "\n"
        proc.stdin.write(line.encode("utf-8"))
        proc.stdin.flush()
        out = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not out:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Empty METEOR stat output for line {line!r}. stderr={err}")
        return out

    def compute_score(
        self,
        gts: dict[Any, list[str]],
        res: dict[Any, list[str]],
    ) -> tuple[float, list[float]]:
        """Exact `pycocoevalcap` corpus METEOR-1.5 score + per-item scores."""
        keys = list(gts.keys())
        if not keys:
            return 0.0, []
        with self._lock:
            proc = self._require_alive()
            assert proc.stdin is not None and proc.stdout is not None
            stats: list[str] = []
            for k in keys:
                if len(res[k]) != 1:
                    raise ValueError(f"Expected 1 hypothesis for key {k}, got {len(res[k])}")
                stats.append(self._stat(res[k][0], gts[k]))
            eval_line = "EVAL ||| " + " ||| ".join(stats) + "\n"
            proc.stdin.write(eval_line.encode("utf-8"))
            proc.stdin.flush()
            per_item = [float(proc.stdout.readline().decode("utf-8").strip()) for _ in keys]
            corpus = float(proc.stdout.readline().decode("utf-8").strip())
        return corpus, per_item

    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 256) -> list[float]:
        """Batch sentence-level Java METEOR-1.5 scores for `(hyp, ref)` pairs."""
        if not pairs:
            return []
        scores: list[float] = []
        for s in range(0, len(pairs), batch_size):
            chunk = pairs[s : s + batch_size]
            gts = {i: [ref] for i, (_, ref) in enumerate(chunk)}
            res = {i: [hyp] for i, (hyp, _) in enumerate(chunk)}
            _, per_item = self.compute_score(gts, res)
            scores.extend(per_item)
        return scores


def compute_pycocoevalcap_metrics(
    preds: list[str],
    refs_list: list[list[str]],
    *,
    meteor: OfficialJavaMeteor | None = None,
    use_ptb: bool = True,
) -> dict[str, float]:
    """Compute exact CVPR 2024 `pycocoevalcap` metrics (x100 scale): B@1..4, METEOR-1.5, ROUGE-L, CIDEr."""
    if len(preds) != len(refs_list):
        raise ValueError(f"preds ({len(preds)}) != refs_list ({len(refs_list)})")
    if not preds:
        return {"b1": 0.0, "b2": 0.0, "b3": 0.0, "b4": 0.0, "meteor": 0.0, "rouge_l": 0.0, "cider": 0.0}

    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    raw_gts = {i: [str(r) for r in refs] for i, refs in enumerate(refs_list)}
    raw_res = {i: [str(p)] for i, p in enumerate(preds)}

    if use_ptb:
        gts = _ptb_tokenize_mapping(raw_gts)
        res = _ptb_tokenize_mapping(raw_res)
    else:
        gts = {k: [_clean_meteor_text(r).lower() for r in v] for k, v in raw_gts.items()}
        res = {k: [_clean_meteor_text(v[0]).lower()] for k, v in raw_res.items()}

    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    rouge_score, _ = Rouge().compute_score(gts, res)
    cider_score, _ = Cider().compute_score(gts, res)

    owns_meteor = meteor is None
    m_runner = OfficialJavaMeteor() if owns_meteor else meteor
    assert m_runner is not None
    try:
        meteor_score, _ = m_runner.compute_score(gts, res)
    finally:
        if owns_meteor:
            m_runner.close()

    return {
        "b1": round(100.0 * float(bleu_scores[0]), 2),
        "b2": round(100.0 * float(bleu_scores[1]), 2),
        "b3": round(100.0 * float(bleu_scores[2]), 2),
        "b4": round(100.0 * float(bleu_scores[3]), 2),
        "meteor": round(100.0 * float(meteor_score), 2),
        "rouge_l": round(100.0 * float(rouge_score), 2),
        "cider": round(100.0 * float(cider_score), 2),
    }


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    a0, a1 = min(a[0], a[1]), max(a[0], a[1])
    b0, b1 = min(b[0], b[1]), max(b[0], b[1])
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(1e-8, (a1 - a0) + (b1 - b0) - inter)
    return inter / union


def compute_soda_c_dataset_java(
    pred_by_vid: dict[str, list[dict[str, Any]]],
    gt_by_vid: dict[str, list[dict[str, Any]]],
    *,
    meteor: OfficialJavaMeteor | None = None,
    use_ptb: bool = True,
) -> dict[str, float]:
    """Compute exact Fujita et al. (ECCV 2020) `SODA_c` with official Java METEOR-1.5.

    Returns both:
      - `soda_c_fujita`: exact `fujiso/SODA` `SODA_c` (`DP` maximizes `sum(IoU * METEOR)` to pick
        monotone alignment `A*` with `IoU > 0`, then scores `P = sum_{A*} METEOR / |P|`,
        `R = sum_{A*} METEOR / |G|`, `F1 = 2PR/(P+R)`).
      - `soda_c_iou_weighted`: strict IoU-weighted variant (`P = sum_{A*} (IoU * METEOR) / |P|`,
        `R = sum_{A*} (IoU * METEOR) / |G|`, `F1 = 2PR/(P+R)`).
    """
    vids = sorted(set(pred_by_vid.keys()) & set(gt_by_vid.keys()))
    if not vids:
        return {"soda_c_fujita": 0.0, "soda_c_iou_weighted": 0.0}

    # 1. PTB-tokenize every unique caption string once
    all_caps: dict[int, list[str]] = {}
    cap_to_id: dict[str, int] = {}
    for vid in vids:
        for ev in pred_by_vid[vid]:
            c = str(ev.get("caption", ""))
            if c not in cap_to_id:
                cap_to_id[c] = len(cap_to_id)
                all_caps[cap_to_id[c]] = [c]
        for ev in gt_by_vid[vid]:
            c = str(ev.get("caption", ""))
            if c not in cap_to_id:
                cap_to_id[c] = len(cap_to_id)
                all_caps[cap_to_id[c]] = [c]
    tok_map = _ptb_tokenize_mapping(all_caps) if use_ptb else {k: [_clean_meteor_text(v[0]).lower()] for k, v in all_caps.items()}
    tok_cap = {raw: tok_map[cid][0] for raw, cid in cap_to_id.items()}

    # 2. Collect all unique (pred_tok, gt_tok) pairs that have tIoU > 0 across all videos
    unique_pairs: dict[tuple[str, str], int] = {}
    pair_list: list[tuple[str, str]] = []
    for vid in vids:
        preds = sorted(pred_by_vid[vid], key=lambda e: (float(e["start"]), float(e["end"])))
        gts = sorted(gt_by_vid[vid], key=lambda e: (float(e["start"]), float(e["end"])))
        for p in preds:
            ps = (float(p["start"]), float(p["end"]))
            pt = tok_cap[str(p.get("caption", ""))]
            for g in gts:
                gs = (float(g["start"]), float(g["end"]))
                if temporal_iou(ps, gs) > 0.0:
                    key = (pt, tok_cap[str(g.get("caption", ""))])
                    if key not in unique_pairs:
                        unique_pairs[key] = len(pair_list)
                        pair_list.append(key)

    owns_meteor = meteor is None
    m_runner = OfficialJavaMeteor() if owns_meteor else meteor
    assert m_runner is not None
    try:
        pair_scores = m_runner.score_pairs(pair_list)
    finally:
        if owns_meteor:
            m_runner.close()

    # 3. Monotone DP alignment per video
    fujita_f1s: list[float] = []
    weighted_f1s: list[float] = []
    for vid in vids:
        preds = sorted(pred_by_vid[vid], key=lambda e: (float(e["start"]), float(e["end"])))
        gts = sorted(gt_by_vid[vid], key=lambda e: (float(e["start"]), float(e["end"])))
        m, n = len(preds), len(gts)
        if m == 0 or n == 0:
            fujita_f1s.append(0.0)
            weighted_f1s.append(0.0)
            continue

        dp = [[0.0] * (n + 1) for _ in range(m + 1)]
        bt = [[0] * (n + 1) for _ in range(m + 1)]  # 1=up(i-1,j), 2=left(i,j-1), 3=diag(match)
        met_mat = [[0.0] * n for _ in range(m)]
        iou_mat = [[0.0] * n for _ in range(m)]

        for i in range(1, m + 1):
            ps = (float(preds[i - 1]["start"]), float(preds[i - 1]["end"]))
            pt = tok_cap[str(preds[i - 1].get("caption", ""))]
            for j in range(1, n + 1):
                gs = (float(gts[j - 1]["start"]), float(gts[j - 1]["end"]))
                iou = temporal_iou(ps, gs)
                iou_mat[i - 1][j - 1] = iou
                met = pair_scores[unique_pairs[(pt, tok_cap[str(gts[j - 1].get("caption", ""))])]] if iou > 0.0 else 0.0
                met_mat[i - 1][j - 1] = met
                w = iou * met

                best_v = dp[i - 1][j]
                best_op = 1
                if dp[i][j - 1] > best_v:
                    best_v = dp[i][j - 1]
                    best_op = 2
                if w > 0.0 and dp[i - 1][j - 1] + w > best_v:
                    best_v = dp[i - 1][j - 1] + w
                    best_op = 3
                dp[i][j] = best_v
                bt[i][j] = best_op

        # Backtrack optimal monotone alignment A*
        i, j = m, n
        sum_met = 0.0
        sum_w = 0.0
        while i > 0 and j > 0:
            op = bt[i][j]
            if op == 3:
                sum_met += met_mat[i - 1][j - 1]
                sum_w += iou_mat[i - 1][j - 1] * met_mat[i - 1][j - 1]
                i -= 1
                j -= 1
            elif op == 1:
                i -= 1
            else:
                j -= 1

        p_f, r_f = sum_met / float(m), sum_met / float(n)
        fujita_f1s.append((2.0 * p_f * r_f / (p_f + r_f)) if (p_f + r_f) > 0.0 else 0.0)
        p_w, r_w = sum_w / float(m), sum_w / float(n)
        weighted_f1s.append((2.0 * p_w * r_w / (p_w + r_w)) if (p_w + r_w) > 0.0 else 0.0)

    return {
        "soda_c_fujita": round(100.0 * float(np.mean(fujita_f1s)), 2),
        "soda_c_iou_weighted": round(100.0 * float(np.mean(weighted_f1s)), 2),
    }


def verify_java_meteor_environment() -> dict[str, Any]:
    """Verify Java runtime, `meteor-1.5.jar`, `paraphrase-en.gz`, and `PTBTokenizer` are operational."""
    ver = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True)
    java_line = (ver.stderr or ver.stdout).splitlines()[0].strip()
    scores = compute_pycocoevalcap_metrics(
        ["A white car passed by."],
        [["A white car with double flashes slowly appeared on the screen."]],
    )
    return {"java_version": java_line, "smoke_scores": scores, "cwd": os.getcwd()}
