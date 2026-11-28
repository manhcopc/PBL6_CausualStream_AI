"""Dynamic Online Event Boundary Detection & Flexible (~15s) Chapter Popup Summarizer (PBL6).

100% Zero-Pretrain & Strictly Causal:
  - Emits an immediate `scene_popup` JSON event when a new active or quiet scene begins.
  - Dynamically adjusts chapter duration around `target_sec` (default 15s, within `[min_sec=6s, max_sec=28s]`):
      * Closes EARLY (`< 15s`) when motion ceases (sustained silence) or action/region count shifts sharply.
      * Extends FLEXIBLY (`> 15s` up to `max_sec`) while the same activity stays coherent, closing cleanly
        at the first natural pause or hard cap.
  - Consolidates all micro-predictions inside the chapter via weighted consensus into a concise
    Vietnamese + English Chapter Title (`chapter_summary`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .metrics import tokenize_caption

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "of",
        "and", "with", "from", "into", "out", "it", "there", "this", "that", "they",
        "he", "she", "his", "her", "their", "by", "for", "up", "down", "around",
    }
)

_ACTION_VI = {
    "walking": "di chuyển / đi lại",
    "sitting": "ngồi / đứng tại chỗ",
    "drinking": "uống nước / cầm ly",
    "eating": "ăn uống",
    "opening": "mở cửa / lấy đồ",
    "closing": "đóng cửa / cất đồ",
    "silence": "nền tĩnh / chuyển động nhẹ",
}

_ACTION_EN = {
    "walking": "moving / walking in scene",
    "sitting": "sitting or stationary activity",
    "drinking": "drinking / raising cup",
    "eating": "eating activity",
    "opening": "opening door or handling object",
    "closing": "closing door or putting object away",
    "silence": "quiet background with minimal motion",
}


def _content_tokens(text: str) -> set[str]:
    return {w for w in tokenize_caption(text) if w not in _STOPWORDS and len(w) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def format_mmss(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    return f"{sec_i // 60:02d}:{sec_i % 60:02d}"


@dataclass
class ChapterConfig:
    min_sec: float = 6.0
    target_sec: float = 15.0
    max_sec: float = 28.0
    silence_close_sec: float = 4.2
    shift_sim_thresh: float = 0.25
    soft_sim_thresh: float = 0.45
    step_sec: float = 1.5
    neural_boundary_thresh: float = 0.52
    neural_soft_thresh: float = 0.35
    neural_boundary_confirm_steps: int = 2
    dedup_jaccard_thresh: float = 0.72
    dedup_max_gap_sec: float = 2.5


@dataclass
class _OpenChapter:
    chapter_id: int
    start_sec: float
    is_quiet_chapter: bool
    steps: list[dict[str, Any]] = field(default_factory=list)
    silence_streak_sec: float = 0.0
    shift_streak: int = 0
    neural_bnd_streak: int = 0
    best_step_offset: int = 0
    best_step_score: float = -1.0


def summarize_chapter_steps(
    chapter_id: int,
    start_sec: float,
    end_sec: float,
    steps: list[dict[str, Any]],
    close_reason: str,
    is_quiet_chapter: bool = False,
    neural_summary_en: str | None = None,
) -> dict[str, Any]:
    """Consolidate buffered causal micro-steps into a Vietnamese + English Chapter Summary Card."""
    start_sec = round(start_sec, 1)
    end_sec = max(start_sec, round(end_sec, 1))
    dur = round(end_sec - start_sec, 1)
    regions = [int(s.get("region_count", s.get("people", 0))) for s in steps]
    max_r = max(regions) if regions else 0
    min_r = min(regions) if regions else 0
    avg_r = sum(regions) / max(1, len(regions))

    # Confidence-weighted action tally across global & active clusters
    act_weights: Counter = Counter()
    act_counts: Counter = Counter()
    has_interaction = False
    for s in steps:
        ga = str(s.get("global_action", "")).strip().lower()
        conf = float(s.get("confidence", 0.5))
        if ga and ga != "silence":
            act_counts[ga] += 1
            act_weights[ga] += max(0.2, conf)
        for cd in s.get("cluster_details", []):
            if cd.get("is_interaction") or cd.get("int"):
                has_interaction = True
            ca = str(cd.get("action", cd.get("act", ""))).strip().lower()
            if ca and ca != "silence":
                act_counts[ca] += 1
                act_weights[ca] += 0.6

    ranked_actions = [a for a, _ in act_weights.most_common(3)]
    primary_action = ranked_actions[0] if ranked_actions else "silence"

    if is_quiet_chapter or (max_r == 0 and not ranked_actions):
        title_en = "Quiet scene (no notable foreground activity)"
        summary_en = "Quiet surveillance scene with no notable foreground motion."
        severity = "quiet"
    else:
        if max_r >= 4:
            subj_en = (
                f"Multiple active regions ({min_r}–{max_r} clusters)"
                if min_r != max_r
                else f"Multiple active regions ({max_r} clusters)"
            )
        elif max_r >= 2:
            subj_en = f"{min_r}–{max_r} moving subjects" if min_r != max_r else f"{max_r} moving subjects"
        elif max_r == 1:
            subj_en = "1 active subject"
        else:
            subj_en = "Foreground activity"

        act_en = ", ".join(_ACTION_EN.get(a, a) for a in ranked_actions[:2]) if ranked_actions else "ongoing activity"
        inter_tag = " with close interaction" if has_interaction else ""
        if neural_summary_en and neural_summary_en.strip() and neural_summary_en.strip().lower() != "silence":
            summary_en = neural_summary_en.strip()
            title_en = summary_en
        else:
            summary_en = f"{subj_en}{inter_tag}: {act_en}."
            title_en = summary_en
        severity = "crowd" if max_r >= 4 or has_interaction else "active"

    return {
        "event_type": "chapter_summary",
        "chapter_id": chapter_id,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": dur,
        "time_range": f"{format_mmss(start_sec)}–{format_mmss(end_sec)}",
        "title_en": title_en,
        "title_vi": title_en,
        "summary_en": summary_en,
        "primary_action": primary_action,
        "dominant_actions": ranked_actions,
        "active_regions_min": min_r,
        "active_regions_max": max_r,
        "active_regions_avg": round(avg_r, 1),
        "has_interaction": has_interaction,
        "is_quiet": severity == "quiet",
        "severity": severity,
        "close_reason": close_reason,
        "num_steps": len(steps),
    }


class OnlineEventChapterizer:
    """Strictly causal variable-length (~15s flexible) scene popup & chapter summarizer."""

    def __init__(self, cfg: ChapterConfig | None = None):
        self.cfg = cfg or ChapterConfig()
        self.next_id = 1
        self.current: _OpenChapter | None = None
        self.completed: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.next_id = 1
        self.current = None
        self.completed.clear()

    def _is_step_quiet(self, obs: dict[str, Any]) -> bool:
        reg = int(obs.get("region_count", obs.get("people", 0)))
        is_sil = bool(obs.get("is_silence", False))
        act_sil = str(obs.get("global_action", "")).strip().lower() == "silence"
        return (reg == 0 and (is_sil or act_sil)) or (is_sil and reg == 0)

    def _chapter_signature(self, ch: _OpenChapter) -> set[str]:
        cnt: Counter = Counter()
        for s in ch.steps:
            ga = str(s.get("global_action", "")).strip().lower()
            if ga and ga != "silence":
                cnt[ga] += 1
            cnt.update(_content_tokens(str(s.get("global_sentence", ""))))
        min_c = 1 if len(ch.steps) <= 2 else 2
        return {w for w, c in cnt.items() if c >= min_c} or set(cnt.keys())

    def _finalize_current(
        self,
        end_sec: float,
        reason: str,
        neural_summary_en: str | None = None,
    ) -> dict[str, Any]:
        assert self.current is not None
        ch = self.current
        summary = summarize_chapter_steps(
            chapter_id=ch.chapter_id,
            start_sec=ch.start_sec,
            end_sec=end_sec,
            steps=ch.steps,
            close_reason=reason,
            is_quiet_chapter=ch.is_quiet_chapter,
            neural_summary_en=neural_summary_en,
        )
        summary["best_step_offset"] = ch.best_step_offset
        summary["evidence_start_sec"] = ch.start_sec
        summary["evidence_end_sec"] = end_sec
        summary["merged_count"] = 1
        summary["merged_into_previous"] = False

        # Anti-fragmentation: merge adjacent near-duplicate chapters cleanly
        if self.completed:
            prev = self.completed[-1]
            gap_sec = float(summary["start_sec"]) - float(prev["end_sec"])
            same_quiet = bool(prev.get("is_quiet")) == bool(summary.get("is_quiet"))
            sim = _jaccard(
                _content_tokens(str(prev.get("summary_en", ""))),
                _content_tokens(str(summary.get("summary_en", ""))),
            )
            if same_quiet and gap_sec <= self.cfg.dedup_max_gap_sec and sim >= self.cfg.dedup_jaccard_thresh:
                prev["end_sec"] = summary["end_sec"]
                prev["duration_sec"] = round(float(prev["end_sec"]) - float(prev["start_sec"]), 1)
                prev["time_range"] = f"{format_mmss(prev['start_sec'])}–{format_mmss(prev['end_sec'])}"
                prev["evidence_end_sec"] = summary["evidence_end_sec"]
                prev["num_steps"] = int(prev.get("num_steps", 0)) + int(summary.get("num_steps", 0))
                prev["active_regions_max"] = max(int(prev.get("active_regions_max", 0)), int(summary.get("active_regions_max", 0)))
                prev["merged_count"] = int(prev.get("merged_count", 1)) + 1
                prev["close_reason"] = f"{summary['close_reason']} (merged duplicate)"
                if len(str(summary.get("summary_en", ""))) > len(str(prev.get("summary_en", ""))):
                    prev["summary_en"] = summary["summary_en"]
                    prev["title_en"] = summary.get("title_en", summary["summary_en"])
                    prev["title_vi"] = summary["title_vi"]
                merged_view = dict(prev)
                merged_view["merged_into_previous"] = True
                self.current = None
                return merged_view

        self.completed.append(summary)
        self.current = None
        return summary

    def _start_new(self, obs: dict[str, Any], is_quiet: bool, start_sec: float) -> dict[str, Any]:
        ch = _OpenChapter(
            chapter_id=self.next_id,
            start_sec=start_sec,
            is_quiet_chapter=is_quiet,
            steps=[obs],
        )
        self.next_id += 1
        self.current = ch
        reg = int(obs.get("region_count", obs.get("people", 0)))
        ga = str(obs.get("global_action", "silence")).lower()
        act_en = _ACTION_EN.get(ga, ga)
        headline = (
            f"Scene #{ch.chapter_id}: Quiet background"
            if is_quiet
            else f"New Scene #{ch.chapter_id}: {max(1, reg)} active region(s) ({act_en})"
        )
        return {
            "event_type": "scene_popup",
            "chapter_id": ch.chapter_id,
            "t_sec": round(start_sec, 1),
            "time_label": format_mmss(start_sec),
            "is_quiet": is_quiet,
            "active_regions": reg,
            "initial_action": ga,
            "headline_en": headline,
            "headline_vi": headline,
            "preview_en": str(obs.get("global_sentence", ga)),
        }

    def push(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Process one causal streaming window and emit `scene_popup` / `chapter_summary` when triggered."""
        t_sec = float(obs["t_sec"])
        is_quiet = self._is_step_quiet(obs)
        closed_chapter: dict[str, Any] | None = None
        scene_popup: dict[str, Any] | None = None

        if self.current is None:
            start_sec = float(obs.get("step_start_sec", max(0.0, t_sec - self.cfg.step_sec)))
            scene_popup = self._start_new(obs, is_quiet=is_quiet, start_sec=start_sec)
        else:
            ch = self.current
            prev_t = float(ch.steps[-1]["t_sec"])
            boundary_sec = float(obs.get("step_start_sec", t_sec))
            elapsed = max(0.0, boundary_sec - ch.start_sec)
            dt = max(0.5, min(4.0, t_sec - prev_t))

            avg_r = sum(int(s.get("region_count", s.get("people", 0))) for s in ch.steps) / float(len(ch.steps))
            cur_r = int(obs.get("region_count", obs.get("people", 0)))
            major_crowd_shift = abs(cur_r - avg_r) >= max(2.0, 0.55 * max(1.0, avg_r))

            ch_sig = self._chapter_signature(ch)
            cur_sig = _content_tokens(str(obs.get("global_sentence", "")))
            cur_ga = str(obs.get("global_action", "")).strip().lower()
            if cur_ga and cur_ga != "silence":
                cur_sig.add(cur_ga)
            sem_sim = _jaccard(ch_sig, cur_sig)

            should_close = False
            close_reason = ""
            neural_bnd = obs.get("boundary_prob")
            has_neural_bnd = neural_bnd is not None

            if ch.is_quiet_chapter and not is_quiet:
                should_close = True
                close_reason = "New foreground motion detected"
            elif not ch.is_quiet_chapter:
                if is_quiet:
                    ch.silence_streak_sec += dt
                else:
                    ch.silence_streak_sec = 0.0

                if elapsed >= self.cfg.min_sec and ch.silence_streak_sec >= self.cfg.silence_close_sec:
                    should_close = True
                    close_reason = f"Closed early ({elapsed:.0f}s) — motion ceased"
                elif elapsed >= self.cfg.max_sec:
                    should_close = True
                    close_reason = f"Max duration reached ({elapsed:.0f}s) — split chapter"
                elif has_neural_bnd and elapsed >= self.cfg.min_sec:
                    bnd_val = float(neural_bnd)
                    if bnd_val >= self.cfg.neural_boundary_thresh:
                        ch.neural_bnd_streak += 1
                    else:
                        ch.neural_bnd_streak = 0
                    if bnd_val >= 0.80 or ch.neural_bnd_streak >= max(1, int(self.cfg.neural_boundary_confirm_steps)):
                        should_close = True
                        close_reason = (
                            f"Boundary head detected scene shift ({elapsed:.0f}s, p={bnd_val:.2f})"
                        )
                    elif elapsed >= self.cfg.target_sec:
                        neural_soft = bnd_val >= self.cfg.neural_soft_thresh
                        if neural_soft or major_crowd_shift or sem_sim < self.cfg.soft_sim_thresh or is_quiet:
                            should_close = True
                            close_reason = (
                                f"Flexible summary ({elapsed:.0f}s) — activity transition"
                                if elapsed > self.cfg.target_sec + 1.5
                                else f"Target window reached (~{self.cfg.target_sec:.0f}s)"
                            )
                    else:
                        if major_crowd_shift or sem_sim < self.cfg.shift_sim_thresh:
                            ch.shift_streak += 1
                        else:
                            ch.shift_streak = 0
                        if ch.shift_streak >= 2:
                            should_close = True
                            close_reason = f"Early transition ({elapsed:.0f}s) — action/subject shift"
                elif elapsed >= self.cfg.target_sec:
                    if major_crowd_shift or sem_sim < self.cfg.soft_sim_thresh or is_quiet:
                        should_close = True
                        close_reason = (
                            f"Flexible summary ({elapsed:.0f}s) — activity transition"
                            if elapsed > self.cfg.target_sec + 1.5
                            else f"Target window reached (~{self.cfg.target_sec:.0f}s)"
                        )
                elif elapsed >= self.cfg.min_sec:
                    if major_crowd_shift or sem_sim < self.cfg.shift_sim_thresh:
                        ch.shift_streak += 1
                    else:
                        ch.shift_streak = 0
                    if ch.shift_streak >= 2:
                        should_close = True
                        close_reason = f"Early transition ({elapsed:.0f}s) — action/subject shift"
            else:
                if elapsed >= self.cfg.target_sec:
                    should_close = True
                    close_reason = f"Quiet interval ({elapsed:.0f}s)"

            if should_close:
                neural_sum = obs.get("neural_chapter_summary")
                if callable(obs.get("decode_chapter_fn")):
                    neural_sum = obs["decode_chapter_fn"]()
                closed_chapter = self._finalize_current(
                    end_sec=boundary_sec, reason=close_reason, neural_summary_en=neural_sum
                )
                scene_popup = self._start_new(obs, is_quiet=is_quiet, start_sec=boundary_sec)
            else:
                ch.steps.append(obs)
                sc = cur_r * 5.0 + float(obs.get("confidence", 0.0)) * 3.0 + (0.0 if is_quiet else 4.0)
                if sc > ch.best_step_score:
                    ch.best_step_score = sc
                    ch.best_step_offset = len(ch.steps) - 1

        assert self.current is not None
        active_info = {
            "chapter_id": self.current.chapter_id,
            "start_sec": round(self.current.start_sec, 1),
            "elapsed_sec": round(max(0.0, t_sec - self.current.start_sec), 1),
            "target_sec": self.cfg.target_sec,
            "max_sec": self.cfg.max_sec,
            "is_quiet": self.current.is_quiet_chapter,
        }
        return {
            "scene_popup": scene_popup,
            "chapter_summary": closed_chapter,
            "active_chapter": active_info,
        }

    def flush(self, neural_summary_en: str | None = None, *, end_sec: float | None = None) -> dict[str, Any] | None:
        """Finalize and summarize the currently open chapter at stream end."""
        if self.current is None or not self.current.steps:
            return None
        end_t = float(self.current.steps[-1]["t_sec"])
        if end_sec is not None:
            end_t = max(end_t, end_sec)
        dur = end_t - self.current.start_sec
        return self._finalize_current(
            end_sec=end_t,
            reason=f"End of video stream ({dur:.0f}s)",
            neural_summary_en=neural_summary_en,
        )
