"""Contract types. Invalid input is classified by the engine, not constructors."""
from dataclasses import dataclass, asdict
import json
import math
import re
from typing import Any


@dataclass(frozen=True)
class FrameInput:
    image: Any
    timestamp: float


@dataclass(frozen=True)
class VLMOutput:
    confidence: int
    description: str

    @classmethod
    def parse(cls, value):
        def reject_constant(value):
            raise ValueError("Non-finite JSON constant")
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate JSON field")
                result[key] = value
            return result
        if isinstance(value, str):
            value = json.loads(value, parse_constant=reject_constant, object_pairs_hook=unique)
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("Expected exactly two VLM fields")
        confidence, caption = value["confidence"], value["description"]
        if type(confidence) is not int or not 1 <= confidence <= 5:
            raise ValueError("Invalid confidence")
        if not isinstance(caption, str) or len(caption) > 500:
            raise ValueError("Invalid description")
        caption = caption.strip()
        return cls(confidence, caption)


@dataclass
class EventRecord:
    event_id: str
    time_range: list[float]
    status: str
    caption: str
    evidence_count: int = 1


@dataclass(frozen=True)
class StepResult:
    step_timestamp: float
    latency_ms: float
    action: str
    reason: str
    target_event_id: str | None
    current_caption: str | None
    active_memory: list[dict]

    def to_json(self):
        value = asdict(self)
        validate_step_output(value)
        return json.dumps(value, ensure_ascii=False, allow_nan=False)


def validate_step_output(value):
    """Kiểm tra cấu trúc contract 3 trước serialize hoặc trong pipeline-check."""
    def measure(v):
        return type(v) in (int, float) and math.isfinite(v) and v >= 0

    def caption(v):
        return isinstance(v, str) and bool(v.strip()) and len(v) <= 500

    if not isinstance(value, dict) or set(value) != set(StepResult.__dataclass_fields__):
        raise ValueError('Invalid StepResult fields')
    if not measure(value['step_timestamp']) or not measure(value['latency_ms']):
        raise ValueError('Invalid StepResult measurement')
    reasons = {
        'WAIT': {'warmup', 'static_scene', 'invalid_frame', 'invalid_timestamp',
                 'inference_timeout', 'inference_unavailable', 'invalid_vlm_output',
                 'no_description', 'low_confidence', 'pending_noise', 'pending_unconfirmed',
                 'pending_created', 'pending_replaced', 'same_event',
                 'end_of_stream', 'user_stop', 'source_error'},
        'EMIT': {'pending_confirmed'}}
    if value['action'] not in reasons or value['reason'] not in reasons[value['action']]:
        raise ValueError('Invalid action/reason')
    if value['current_caption'] is not None and not caption(value['current_caption']):
        raise ValueError('Invalid current caption')
    if not isinstance(value['active_memory'], list):
        raise ValueError('Invalid memory')
    ids = set()
    for event in value['active_memory']:
        if not isinstance(event, dict) or set(event) != set(EventRecord.__dataclass_fields__):
            raise ValueError('Invalid event fields')
        eid, interval = event['event_id'], event['time_range']
        if not isinstance(eid, str) or not re.fullmatch(r'evt_\d{3,}', eid) or eid in ids:
            raise ValueError('Invalid event ID')
        ids.add(eid)
        if (not isinstance(interval, list) or len(interval) != 2
                or not all(measure(v) for v in interval) or interval[1] < interval[0]):
            raise ValueError('Invalid event interval')
        if (event['status'] not in {'PENDING', 'ONGOING', 'COMPLETED'}
                or not caption(event['caption']) or type(event['evidence_count']) is not int
                or event['evidence_count'] < 1):
            raise ValueError('Invalid event data')
    if value['target_event_id'] is not None and value['target_event_id'] not in ids:
        raise ValueError('Target missing from memory')
    memory = value['active_memory']
    ongoing = [event for event in memory if event['status'] == 'ONGOING']
    if len(ongoing) > 1 or sum(e['status'] == 'PENDING' for e in memory) > 1:
        raise ValueError('Multiple active events')
    expected_caption = ongoing[0]['caption'] if ongoing else None
    if value['current_caption'] != expected_caption:
        raise ValueError('Current caption does not match ongoing event')
    target_status = {'pending_created': 'PENDING', 'pending_replaced': 'PENDING',
                     'same_event': 'ONGOING', 'pending_confirmed': 'ONGOING'}.get(value['reason'])
    if target_status:
        if not any(e['event_id'] == value['target_event_id'] and e['status'] == target_status for e in memory):
            raise ValueError('Invalid target status')
    elif value['target_event_id'] is not None:
        raise ValueError('Unexpected target')
