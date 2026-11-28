"""Điều phối một phiên; output consumer chỉ chứa EMIT, replay giữ mọi snapshot."""
import json
from pathlib import Path
import threading
import uuid


class Session:
    def __init__(self, engine, directory):
        self.engine = engine
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.session_id = str(uuid.uuid4())
        self.status = 'CREATED'
        self.step_index = 0
        self._lock = threading.Lock()
        self._append('telemetry.jsonl', dict(session_id=self.session_id,
            contract_version=3, type='session', status=self.status))

    def _append(self, name, value):
        line = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
        with (self.directory/name).open('a', encoding='utf-8', newline='\n') as handle:
            handle.write(line+'\n')

    def _change(self, expected, status):
        if self.status not in expected:
            raise RuntimeError(f'Cannot transition {self.status} to {status}')
        self._append('telemetry.jsonl', dict(session_id=self.session_id,
                     type='control', status=status))
        self.status = status

    def start(self):
        with self._lock:
            self._change({'CREATED'}, 'RUNNING')

    def pause(self):
        with self._lock:
            self._change({'RUNNING'}, 'PAUSED')

    def resume(self):
        with self._lock:
            self._change({'PAUSED'}, 'RUNNING')

    def _record(self, result, finish=False):
        self._append('snapshots.jsonl', result.to_json())
        if finish:
            self._append('telemetry.jsonl', dict(session_id=self.session_id,
                finish_reason=result.reason, type='finish'))
        else:
            self._append('telemetry.jsonl', dict(self.engine.telemetry,
                session_id=self.session_id, step_index=self.step_index,
                step_timestamp=result.step_timestamp, reason=result.reason, step_ms=result.latency_ms))
            self.step_index += 1
        if result.action == 'EMIT':
            self._append('output.jsonl', result.to_json())

    def process(self, frame):
        with self._lock:
            if self.status == 'PAUSED':
                return None
            if self.status != 'RUNNING':
                raise RuntimeError(f'Cannot process in {self.status}')
            try:
                result = self.engine.process(frame)
                self._record(result)
                return result
            except Exception:
                self.status = 'FAILED'
                raise

    def stop(self, reason='user_stop'):
        with self._lock:
            if self.status == 'STOPPED':
                return None
            try:
                result = self.engine.finish(reason)
                if result is not None:
                    self._record(result, finish=True)
                self._change({'CREATED','RUNNING','PAUSED','FAILED'}, 'STOPPED')
                return result
            except Exception:
                self.status = 'FAILED'
                raise
