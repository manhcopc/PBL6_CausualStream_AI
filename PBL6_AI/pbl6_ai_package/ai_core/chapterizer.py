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
    neural_boundary_thresh: float = 0.48
    neural_soft_thresh: float = 0.32


@dataclass
class _OpenChapter:
    chapter_id: int
    start_sec: float
    is_quiet_chapter: bool
    steps: list[dict[str, Any]] = field(default_factory=list)
    silence_streak_sec: float = 0.0
    shift_streak: int = 0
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
        title_vi = "Không gian yên tĩnh (không phát hiện chuyển động đáng chú ý)"
        summary_en = "quiet surveillance scene with no notable foreground motion"
        severity = "quiet"
    else:
        if max_r >= 4:
            subj_vi = f"Nhiều vùng hoạt động ({min_r}–{max_r} cụm)" if min_r != max_r else f"Nhiều vùng hoạt động ({max_r} cụm)"
            subj_en = f"{max_r} active moving regions"
        elif max_r >= 2:
            subj_vi = f"{min_r}–{max_r} đối tượng chuyển động" if min_r != max_r else f"{max_r} đối tượng chuyển động"
            subj_en = f"{max_r} moving subjects"
        elif max_r == 1:
            subj_vi = "1 đối tượng chuyển động"
            subj_en = "1 moving subject"
        else:
            subj_vi = "Chuyển động khung hình"
            subj_en = "foreground motion"

        verbs_vi: list[str] = []
        if has_interaction:
            verbs_vi.append("tương tác gần")
        for act in ranked_actions[:2]:
            phrase = _ACTION_VI.get(act)
            if phrase and phrase not in verbs_vi:
                verbs_vi.append(phrase)
        if not verbs_vi:
            verbs_vi.append("hoạt động liên tục")

        title_vi = f"{subj_vi}: {', '.join(verbs_vi[:2])}"
        act_en = ", ".join(_ACTION_EN.get(a, a) for a in ranked_actions[:2]) if ranked_actions else "ongoing activity"
        inter_tag = " with close interaction" if has_interaction else ""
        summary_en = (
            neural_summary_en.strip()
            if (neural_summary_en and neural_summary_en.strip() and neural_summary_en.strip().lower() != "silence")
            else f"{subj_en}{inter_tag}: {act_en}"
        )
        if neural_summary_en and neural_summary_en.strip() and neural_summary_en.strip().lower() != "silence":
            title_vi = f"{subj_vi}: {neural_summary_en.strip()}"
        severity = "crowd" if max_r >= 4 or has_interaction else "active"

    return {
        "event_type": "chapter_summary",
        "chapter_id": chapter_id,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": dur,
        "time_range": f"{format_mmss(start_sec)}–{format_mmss(end_sec)}",
        "title_vi": title_vi,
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
        act_vi = _ACTION_VI.get(ga, ga)
        headline = (
            f"Cảnh #{ch.chapter_id}: Không gian yên tĩnh"
            if is_quiet
            else f"Cảnh mới #{ch.chapter_id}: Phát hiện {max(1, reg)} vùng chuyển động ({act_vi})"
        )
        return {
            "event_type": "scene_popup",
            "chapter_id": ch.chapter_id,
            "t_sec": round(start_sec, 1),
            "time_label": format_mmss(start_sec),
            "is_quiet": is_quiet,
            "active_regions": reg,
            "initial_action": ga,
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
                close_reason = "Phát hiện chuyển động mới xuất hiện"
            elif not ch.is_quiet_chapter:
                if is_quiet:
                    ch.silence_streak_sec += dt
                else:
                    ch.silence_streak_sec = 0.0

                if elapsed >= self.cfg.min_sec and ch.silence_streak_sec >= self.cfg.silence_close_sec:
                    should_close = True
                    close_reason = f"Kết thúc sớm ({elapsed:.0f}s) — hết chuyển động"
                elif elapsed >= self.cfg.max_sec:
                    should_close = True
                    close_reason = f"Đạt ngưỡng tối đa ({elapsed:.0f}s) — tách cảnh mới"
                elif (has_neural_bnd and elapsed >= self.cfg.min_sec
                      and float(neural_bnd) >= self.cfg.neural_boundary_thresh
                      and (float(neural_bnd) >= .8
                           or float(ch.steps[-1].get("boundary_prob") or 0) < self.cfg.neural_boundary_thresh)):
                    should_close = True
                    close_reason = f"Learned Boundary Head (Run 020) phát hiện biên cảnh ({elapsed:.0f}s, p={float(neural_bnd):.2f})"
                elif elapsed >= self.cfg.target_sec:
                    neural_soft = has_neural_bnd and float(neural_bnd) >= self.cfg.neural_soft_thresh
                    if neural_soft or major_crowd_shift or sem_sim < self.cfg.soft_sim_thresh or is_quiet:
                        should_close = True
                        close_reason = (
                            f"Tóm tắt linh động ({elapsed:.0f}s) — đổi nhịp hành động"
                            if elapsed > self.cfg.target_sec + 1.5
                            else f"Đủ khung chuẩn ~{self.cfg.target_sec:.0f}s"
                        )
                elif elapsed >= self.cfg.min_sec:
                    if major_crowd_shift or sem_sim < self.cfg.shift_sim_thresh:
                        ch.shift_streak += 1
                    else:
                        ch.shift_streak = 0
                    if ch.shift_streak >= 2:
                        should_close = True
                        close_reason = f"Chuyển cảnh sớm ({elapsed:.0f}s) — thay đổi hành động/đối tượng"
            else:
                if elapsed >= self.cfg.target_sec:
                    should_close = True
                    close_reason = f"Đoạn nền tĩnh ({elapsed:.0f}s)"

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
            reason=f"Kết thúc luồng video ({dur:.0f}s)",
            neural_summary_en=neural_summary_en,
        )
