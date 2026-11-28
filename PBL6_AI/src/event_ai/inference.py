"""Backend-neutral interface; timed-out results cannot reach engine state."""
from typing import Protocol
import threading
import queue
from copy import deepcopy


class InferenceClient(Protocol):
    def infer(self, grid, context): ...


class MockInferenceClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def infer(self, grid, context):
        self.requests.append(deepcopy(context))
        try: response = next(self.responses)
        except StopIteration as exc: raise ConnectionError("Mock exhausted") from exc
        if isinstance(response, Exception): raise response
        return response


class SerialInference:
    def __init__(self, client, timeout):
        self.client,self.timeout = client,timeout
        self.worker = None

    def infer(self, grid, context):
        if self.worker is not None and self.worker.is_alive():
            raise ConnectionError("Expired request still in flight")
        result=queue.Queue(maxsize=1)
        def invoke():
            try: result.put((True,self.client.infer(grid,context)))
            except Exception as exc: result.put((False,exc))
        self.worker=threading.Thread(target=invoke,daemon=True)
        self.worker.start()
        try: success,value=result.get(timeout=self.timeout)
        except queue.Empty as exc: raise TimeoutError("Inference deadline exceeded") from exc
        if not success: raise value
        return value


class LlamaServerClient:
    """Reserved adapter. Real integration requires the M0 capability smoke test."""
    def infer(self, grid, context):
        raise ConnectionError("llama-server/model version not yet verified; use mock")
