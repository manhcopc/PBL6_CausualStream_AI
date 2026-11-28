"""Independent pilot contracts, actor events and a fair serial caption queue.

No model, reference labels or tracker identity decisions live in this module.
Times are observed source PTS. Event boundaries remain evidence bounds, not
claims about the true start/end of an action.
"""

import math
import re
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field


def _time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _box(box):
    return (
        len(box) == 4
        and all(_time(x) for x in box)
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    )


@dataclass(frozen=True)
class ActorKey:
    source_id: str
    session_epoch: int
    track_id: int
    generation: int

    def __post_init__(self):
        if not self.source_id or any(
            type(x) is not int or x < 0
            for x in (self.session_epoch, self.track_id, self.generation)
        ):
            raise ValueError(
                "Nonempty source and nonnegative integer identity fields required"
            )


@dataclass(frozen=True)
class WindowJob:
    actor: ActorKey
    cutoff: float
    frame_pts: tuple
    frame_hashes: tuple
    boxes: tuple
    crop_bounds: tuple | None = None

    def __post_init__(self):
        if (
            not isinstance(self.actor, ActorKey)
            or not _time(self.cutoff)
            or len(self.frame_pts) != 4
            or any(not _time(t) for t in self.frame_pts)
            or any(a >= b for a, b in zip(self.frame_pts, self.frame_pts[1:]))
            or self.frame_pts[-1] > self.cutoff
            or len(self.frame_hashes) != 4
            or any(
                not isinstance(h, str) or re.fullmatch("[0-9a-f]{64}", h) is None
                for h in self.frame_hashes
            )
            or len(self.boxes) != 4
            or any(not _box(b) for b in self.boxes)
            or self.crop_bounds is not None
            and not _box(self.crop_bounds)
        ):
            raise ValueError(
                "Four ordered causal frames with hashes and normalized boxes required"
            )
        # Freeze nested input too: a caller cannot mutate a submitted job.
        object.__setattr__(self, "frame_pts", tuple(self.frame_pts))
        object.__setattr__(self, "frame_hashes", tuple(self.frame_hashes))
        object.__setattr__(self, "boxes", tuple(tuple(b) for b in self.boxes))
        if self.crop_bounds is not None:
            object.__setattr__(self, "crop_bounds", tuple(self.crop_bounds))


@dataclass(frozen=True)
class Observation:
    window: WindowJob
    caption: str
    action_key: str | None
    ambiguous: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.window, WindowJob)
            or not isinstance(self.caption, str)
            or self.action_key is not None
            and (not isinstance(self.action_key, str) or not self.action_key.strip())
            or type(self.ambiguous) is not bool
        ):
            raise ValueError("Explicit observation and nullable action key required")
        if self.action_key is not None and not self.caption.strip():
            raise ValueError("Empty captions cannot support physical action events")


def union_roi(boxes, *, margin=0.25):
    if (
        len(boxes) != 4
        or any(not _box(b) for b in boxes)
        or not _time(margin)
        or margin > 1
    ):
        raise ValueError("Four source boxes and margin in [0,1] required")
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    dx = (x1 - x0) * margin
    dy = (y1 - y0) * margin
    return max(0, x0 - dx), max(0, y0 - dy), min(1, x1 + dx), min(1, y1 + dy)


class FairCaptionQueue:
    """One running job; replacing pending work never changes an actor's turn."""

    def __init__(self, source_id, *, session_epoch=0, capacity=16):
        if not source_id or type(capacity) is not int or capacity < 1:
            raise ValueError("Source and positive queue capacity required")
        self.source_id = source_id
        self.session_epoch = session_epoch
        self.capacity = capacity
        self._pending = OrderedDict()
        self._running = None
        self._retired = set()

    @property
    def pending_count(self):
        return len(self._pending)

    def _current(self, actor):
        return (
            actor.source_id == self.source_id
            and actor.session_epoch == self.session_epoch
            and actor not in self._retired
        )

    def offer(self, job):
        if not isinstance(job, WindowJob) or not self._current(job.actor):
            raise ValueError("Job belongs to stale or retired actor/session")
        previous = self._pending.get(job.actor)
        if (
            self._running is not None
            and self._running.actor == job.actor
            and job.cutoff <= self._running.cutoff
        ):
            raise ValueError("New evidence must advance past the running window")
        if previous is not None and job.cutoff <= previous.cutoff:
            raise ValueError("Pending evidence must advance")
        if job.actor not in self._pending and len(self._pending) >= self.capacity:
            raise OverflowError("Caption queue capacity exceeded")
        self._pending[job.actor] = job

    def start(self):
        if self._running is not None or not self._pending:
            return None
        _actor, self._running = self._pending.popitem(last=False)
        return self._running

    def finish(self, job):
        if self._running is None or job != self._running:
            raise ValueError("Completion must match the running job")
        self._running = None
        return self._current(job.actor)

    def retire(self, actor):
        self._retired.add(actor)
        self._pending.pop(actor, None)

    def suspend(self, actor):
        """Drop queued pixels while preserving a temporarily missing identity."""
        self._pending.pop(actor, None)

    def reset(self, session_epoch):
        if type(session_epoch) is not int or session_epoch <= self.session_epoch:
            raise ValueError("Session epoch must advance")
        self.session_epoch = session_epoch
        self._pending.clear()
        self._retired.clear()
        # Keep _running occupied until its actual completion arrives.


@dataclass
class ActorEvent:
    event_id: str
    actor: ActorKey
    action_key: str
    first_supported_pts: float
    last_supported_pts: float
    status: str = "confirmed"
    close_reason: str | None = None
    evidence_refs: list = field(default_factory=list)


@dataclass
class _ActorState:
    last_cutoff: float = -1
    active: ActorEvent | None = None
    pending_key: str | None = None
    pending: list = field(default_factory=list)


class ActorEvents:
    def __init__(self, source_id, *, session_epoch=0, timeout=12):
        if not source_id or not _time(timeout) or timeout == 0:
            raise ValueError("Source and positive timeout required")
        self.source_id = source_id
        self.session_epoch = session_epoch
        self.timeout = timeout
        self._actors = {}
        self._events = []

    def snapshot(self):
        return deepcopy(self._events)

    def _current(self, actor):
        if (
            actor.source_id != self.source_id
            or actor.session_epoch != self.session_epoch
        ):
            raise ValueError("Observation belongs to another session")

    @staticmethod
    def _close(event, reason):
        if event is not None:
            event.status = "closed"
            event.close_reason = reason

    def observe(self, observation):
        if not isinstance(observation, Observation):
            raise TypeError("Bound observation required")
        job = observation.window
        self._current(job.actor)
        state = self._actors.setdefault(job.actor, _ActorState())
        if job.cutoff < state.last_cutoff:
            raise ValueError("Out-of-order actor observation")
        if job.cutoff == state.last_cutoff:
            return
        state.last_cutoff = job.cutoff
        key = None if observation.ambiguous else observation.action_key
        if key is None:
            state.pending_key = None
            state.pending.clear()
            if state.active is not None:
                state.active.status = "stale"
            return
        if (
            state.active is not None
            and state.active.status == "confirmed"
            and state.active.action_key == key
        ):
            if job.frame_hashes not in state.active.evidence_refs:
                state.active.last_supported_pts = job.cutoff
                state.active.evidence_refs.append(job.frame_hashes)
            return
        if state.active is not None:
            state.active.status = "stale"
        if state.pending_key != key:
            state.pending_key = key
            state.pending.clear()
        if state.active is not None and job.frame_hashes in state.active.evidence_refs:
            return
        if all(p.frame_hashes != job.frame_hashes for p in state.pending):
            state.pending.append(job)
        if len(state.pending) < 2:
            return
        if state.active is not None and state.active.action_key == key:
            event = state.active
            event.status = "confirmed"
            event.last_supported_pts = job.cutoff
            event.evidence_refs.extend(
                p.frame_hashes
                for p in state.pending
                if p.frame_hashes not in event.evidence_refs
            )
        else:
            self._close(state.active, "observed_change")
            event = ActorEvent(
                f"event-{len(self._events) + 1:06d}",
                job.actor,
                key,
                state.pending[0].cutoff,
                job.cutoff,
                evidence_refs=[p.frame_hashes for p in state.pending],
            )
            self._events.append(event)
            state.active = event
        state.pending_key = None
        state.pending.clear()

    def mark_lost(self, actor, cutoff):
        self._current(actor)
        if not _time(cutoff):
            raise ValueError("Finite loss PTS required")
        state = self._actors.get(actor)
        if state is not None:
            if cutoff < state.last_cutoff:
                raise ValueError("Out-of-order track loss")
            state.last_cutoff = cutoff
            state.pending_key = None
            state.pending.clear()
            if state.active is not None:
                state.active.status = "stale"

    def expire(self, cutoff):
        if not _time(cutoff):
            raise ValueError("Finite expiry PTS required")
        for state in self._actors.values():
            event = state.active
            if event is not None and cutoff - event.last_supported_pts >= self.timeout:
                self._close(event, "timeout")
                state.active = None
                state.pending_key = None
                state.pending.clear()

    def reset(self, session_epoch):
        if type(session_epoch) is not int or session_epoch <= self.session_epoch:
            raise ValueError("Session epoch must advance")
        for state in self._actors.values():
            self._close(state.active, "session_reset")
        self._actors.clear()
        self.session_epoch = session_epoch

    def close_source(self):
        """Administrative EOF; supported PTS bounds are never extended."""
        for state in self._actors.values():
            self._close(state.active, "source_end")
            state.active = None
            state.pending_key = None
            state.pending.clear()
