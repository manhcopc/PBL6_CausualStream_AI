"""OpenCV source adapter and serial JSONL runner with explicit backend selection."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from queue import Empty
import sys
import threading
import time
import uuid
import cv2
from .engine import Config, EventEngine
from .inference import MockInferenceClient
from .models import FrameInput
from .preprocessor import DropOldestQueue, Sampler


def log(value):
    print(json.dumps(value,ensure_ascii=False,allow_nan=False),file=sys.stderr,flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--video')
    source.add_argument('--camera',type=int)
    backend=parser.add_mutually_exclusive_group(required=True)
    backend.add_argument('--mock',help='JSON array of VLM observations; no model is called')
    backend.add_argument('--model-path',help='Local SmolVLM2-500M model directory')
    parser.add_argument('--adapter-path',help='Local LoRA adapter directory')
    parser.add_argument('--mode',choices=['realtime','offline'],default='realtime')
    args=parser.parse_args(argv)
    if args.adapter_path and not args.model_path:
        parser.error('--adapter-path requires --model-path')
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'): sys.stderr.reconfigure(encoding='utf-8')
    mock_bytes=Path(args.mock).read_bytes() if args.mock else None
    config=Config()
    model_name='mock'
    if args.model_path:
        from .smolvlm import SmolVLMClient, MODEL_ID
        client=SmolVLMClient(args.model_path, adapter_path=args.adapter_path)
        model_name=MODEL_ID
    else:
        client=MockInferenceClient(json.loads(mock_bytes))
    engine=EventEngine(config,client)
    session=str(uuid.uuid4())
    log(dict(contract_version=3,caption_comparator='conservative_text_v1',session_id=session,mode=args.mode,model=model_name,server_version=None,
             model_path=args.model_path,adapter_path=args.adapter_path,
             python=sys.version.split()[0],opencv=cv2.__version__,config=asdict(config),
             config_hash=hashlib.sha256(json.dumps(asdict(config),sort_keys=True).encode()).hexdigest(),
             prompt_hash=None,mock_hash=hashlib.sha256(mock_bytes).hexdigest() if mock_bytes is not None else None))
    queue=DropOldestQueue(4)
    done,stop=threading.Event(),threading.Event()
    outcome={'reason':'end_of_stream'}

    def produce():
        cap=cv2.VideoCapture(args.video if args.video is not None else args.camera)
        try:
            if not cap.isOpened(): raise OSError('Cannot open source')
            sampler=Sampler()
            fps=cap.get(cv2.CAP_PROP_FPS)
            count=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            index=0
            previous=-1.0
            origin=time.monotonic()
            while not stop.is_set():
                ok,image=cap.read()
                if not ok:
                    if args.camera is not None or not math.isfinite(count) or count<=0 or index < count:
                        raise OSError('Decode failure or EOF cannot be established from metadata')
                    break
                if args.camera is not None:
                    timestamp=time.monotonic()-origin
                else:
                    timestamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                    if not math.isfinite(timestamp) or timestamp<0 or timestamp<=previous:
                        if not math.isfinite(fps) or fps<=0: raise OSError('No usable timestamps/FPS')
                        timestamp=index/fps
                        log(dict(timestamp_fallback='frame_index/container_fps',frame_index=index,fps=fps))
                        if timestamp<=previous: raise OSError('Timestamp fallback is not monotonic')
                previous=timestamp
                index+=1
                if args.video is not None and args.mode=='realtime':
                    if stop.wait(max(0,timestamp-(time.monotonic()-origin))): break
                if sampler.accept(timestamp):
                    queue.put((FrameInput(image,timestamp),time.perf_counter()))
                    if args.mode=='offline':
                        # Diagnostic backpressure avoids intentional overload drops.
                        with queue.all_tasks_done:
                            while queue.unfinished_tasks and not stop.is_set(): queue.all_tasks_done.wait(.05)
        except (OSError,cv2.error) as exc:
            outcome['reason']='source_error'
            log(dict(source_error=str(exc)))
        finally:
            cap.release()
            done.set()

    producer=threading.Thread(target=produce,daemon=True)
    producer.start()
    step=0
    try:
        while not done.is_set() or not queue.empty():
            if outcome['reason']=='source_error': break
            try: frame,enqueued=queue.get(timeout=.05)
            except Empty: continue
            wait_ms=(time.perf_counter()-enqueued)*1000
            try:
                result=engine.process(frame)
                print(result.to_json(),flush=True)
                log(dict(session_id=session,step_index=step,step_timestamp=result.step_timestamp,
                         reason=result.reason,step_ms=result.latency_ms,queue_wait_ms=wait_ms,
                         dropped_samples=queue.dropped,**engine.telemetry))
                step+=1
            finally: queue.task_done()
    except KeyboardInterrupt:
        outcome['reason']='user_stop'
    except (BrokenPipeError,OSError):
        stop.set()
        log({'output_error':'JSONL delivery failed'})
        return 2
    finally:
        stop.set()
    discarded=0
    while True:
        try: queue.get_nowait(); queue.task_done(); discarded+=1
        except Empty: break
    producer.join(timeout=1)
    try:
        print(engine.finish(outcome['reason']).to_json(),flush=True)
    except (BrokenPipeError, OSError):
        log({'output_error':'JSONL delivery failed'})
        return 2
    log(dict(session_id=session,finish_reason=outcome['reason'],dropped_samples=queue.dropped,
             discarded_on_shutdown=discarded,producer_stopped=not producer.is_alive()))
    return 1 if outcome['reason']=='source_error' else 0


if __name__=='__main__':
    raise SystemExit(main())
