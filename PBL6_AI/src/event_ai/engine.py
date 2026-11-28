from dataclasses import dataclass
import math
import time
import numpy as np
from .models import StepResult, VLMOutput
from .state_machine import StateMachine
from .preprocessor import Preprocessor
from .inference import SerialInference
from .memory import snapshot_bytes
from .text_output import PlainTextObservation


@dataclass(frozen=True)
class Config:
    theta_static: float | None = None
    probe_interval: float = 5.0
    inference_timeout: float = 10.0

    def __post_init__(self):
        for value in (self.probe_interval,self.inference_timeout):
            if not math.isfinite(value) or value<=0: raise ValueError("Invalid duration")
        if self.theta_static is not None and (not math.isfinite(self.theta_static) or not 0<=self.theta_static<=2):
            raise ValueError("Invalid threshold")


class EventEngine:
    def __init__(self, config, inference_client, caption_comparator=None):
        self.config=config
        self.inference=SerialInference(inference_client,config.inference_timeout)
        self.state=StateMachine(caption_comparator)
        self.preprocessor=Preprocessor()
        self.last_timestamp=None
        self.last_valid_frame_timestamp=0.0
        self.finished=False
        self.telemetry={}

    def _result(self, started, action="WAIT", reason="warmup", target=None):
        self.state.memory.evict()
        o=self.state.memory.find("ONGOING")
        memory=self.state.memory.snapshot()
        self.telemetry.update(memory_events=len(memory), memory_bytes=snapshot_bytes(memory))
        return StepResult(self.last_timestamp if self.last_timestamp is not None else 0.0,
                          (time.perf_counter()-started)*1000,action,reason,target,
                          o.caption if o else None,memory)

    def process(self, frame):
        started=time.perf_counter()
        if self.finished: raise RuntimeError("process after finish")
        t=frame.timestamp
        self.telemetry={"inference_ms":None,"confidence":None,"contract_version":3}
        if (isinstance(t,(bool,str)) or not isinstance(t,(int,float,np.integer,np.floating))
                or not math.isfinite(t) or t<0 or (self.last_timestamp is not None and t<=self.last_timestamp)):
            self.telemetry["invalid_timestamp"]=repr(t)
            return self._result(started,reason="invalid_timestamp")
        self.last_timestamp=float(t)
        image=frame.image
        if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<=0:
            return self._result(started,reason="invalid_frame")
        self.last_valid_frame_timestamp=float(t)
        p=self.preprocessor
        p.append(frame)
        self.telemetry["tile_timestamps"]=p.timestamps
        grid=p.grid()
        if grid is None: return self._result(started)
        if p.should_gate(frame,self.config.theta_static,self.state.memory.find("PENDING") is not None,self.config.probe_interval):
            return self._result(started,*self.state.static(float(t)))
        context={"tile_timestamps": list(p.timestamps)}
        inference_started=time.perf_counter()
        try:
            raw=self.inference.infer(grid,context)
        except TimeoutError:
            return self._result(started,reason="inference_timeout")
        except (ConnectionError,OSError):
            return self._result(started,reason="inference_unavailable")
        except ValueError:
            return self._result(started,reason="invalid_vlm_output")
        finally:
            self.telemetry["inference_ms"]=(time.perf_counter()-inference_started)*1000
        try: observation=raw if isinstance(raw, PlainTextObservation) else VLMOutput.parse(raw)
        except (ValueError,TypeError): return self._result(started,reason="invalid_vlm_output")
        self.telemetry.update(confidence=observation.confidence,
                              observation_format='plain_text' if isinstance(raw, PlainTextObservation) else 'legacy_json')
        transition=self.state.transition(observation,float(t))
        p.anchor_valid(frame)
        return self._result(started,*transition)

    def finish(self, reason="end_of_stream"):
        started=time.perf_counter()
        if reason not in ("end_of_stream","user_stop","source_error"): raise ValueError("Invalid finish reason")
        if self.finished: return None
        self.finished=True
        return self._result(started,*self.state.finish(reason,self.last_valid_frame_timestamp))
