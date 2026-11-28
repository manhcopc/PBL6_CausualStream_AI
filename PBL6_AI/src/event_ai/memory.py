from dataclasses import asdict
import json
from .models import EventRecord


MAX_EVENTS = 16
MAX_MEMORY_BYTES = 16 * 1024


def snapshot_bytes(snapshot):
    return len(json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode('utf-8'))


class EventMemory:
    def __init__(self):
        self.events = []
        self.next_id = 1

    def find(self, status):
        return next((e for e in self.events if e.status == status), None)

    @property
    def reference(self):
        return self.find("PENDING") or self.find("ONGOING")

    def create(self, timestamp, caption):
        event = EventRecord(f"evt_{self.next_id:03d}", [timestamp, timestamp], "PENDING", caption)
        self.next_id += 1
        self.events.append(event)
        self.evict()
        return event

    def snapshot(self):
        return [asdict(e) for e in self.events]

    def evict(self):
        while len(self.events) > MAX_EVENTS or snapshot_bytes(self.snapshot()) > MAX_MEMORY_BYTES:
            oldest = self.find('COMPLETED')
            if oldest is None:
                raise RuntimeError('Active events exceed memory budget')
            self.events.remove(oldest)

    def context(self):
        reference = self.reference
        remaining = sorted((e for e in self.events if e is not reference),
                           key=lambda e: e.time_range[1], reverse=True)
        return {"reference": asdict(reference) if reference else None,
                "history": [asdict(e) for e in remaining[:2 if reference else 3]]}
