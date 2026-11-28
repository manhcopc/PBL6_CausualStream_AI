from .memory import EventMemory


def conservative_caption_match(left: str, right: str) -> bool:
    """Compare text only; this is not a semantic similarity metric."""
    return ' '.join(left.casefold().split()) == ' '.join(right.casefold().split())


class StateMachine:
    def __init__(self, caption_comparator=None):
        self.memory = EventMemory()
        self.caption_comparator = caption_comparator or conservative_caption_match

    def transition(self, observation, timestamp):
        m = self.memory
        p, o = m.find('PENDING'), m.find('ONGOING')
        caption = observation.description
        if not caption or (observation.confidence is not None and observation.confidence < 3):
            if p:
                m.events.remove(p)
            reason = ('pending_noise' if p else 'no_description') if not caption else (
                'pending_unconfirmed' if p else 'low_confidence')
            return 'WAIT', reason, None
        # Resolve comparisons before mutations. Current event takes precedence.
        same_current = o is not None and self.caption_comparator(o.caption, caption)
        same_pending = not same_current and p is not None and self.caption_comparator(p.caption, caption)
        if same_current:
            if p:
                m.events.remove(p)
            o.time_range[1] = timestamp
            o.evidence_count += 1
            return 'WAIT', 'same_event', o.event_id
        if same_pending:
            if o:
                o.time_range[1], o.status = p.time_range[0], 'COMPLETED'
            p.status = 'ONGOING'
            p.time_range[1] = timestamp
            p.evidence_count += 1
            m.evict()
            return 'EMIT', 'pending_confirmed', p.event_id
        if p:
            m.events.remove(p)
        candidate = m.create(timestamp, caption)
        return 'WAIT', 'pending_replaced' if p else 'pending_created', candidate.event_id

    def static(self, timestamp):
        o = self.memory.find('ONGOING')
        if o:
            o.time_range[1] = timestamp
        return 'WAIT', 'static_scene', None

    def finish(self, reason, timestamp):
        m = self.memory
        p, o = m.find('PENDING'), m.find('ONGOING')
        if p:
            m.events.remove(p)
        if o:
            o.status = 'COMPLETED'
            if reason != 'source_error':
                o.time_range[1] = max(timestamp, o.time_range[1])
        m.evict()
        return 'WAIT', reason, None
