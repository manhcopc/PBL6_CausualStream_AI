"""Replay video có điều khiển phiên; một worker và backpressure, không benchmark queue."""
import math
import threading
import time
import cv2
from .models import FrameInput
from .preprocessor import Sampler


class VideoSession:
    def __init__(self, session, video_path, capture_factory=None):
        self.session = session
        self.video_path = str(video_path)
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.done = threading.Event()
        self.error = None
        self._condition = threading.Condition()
        self._paused = False
        self._stopping = False
        self._thread = None
        self._origin = 0
        self._pause_started = None

    def start(self, paused=False):
        with self._condition:
            if self._thread is not None:
                raise RuntimeError('Video session already started')
            self.session.start()
            self._origin = time.monotonic()
            if paused:
                self.session.pause()
                self._paused = True
                self._pause_started = self._origin
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def pause(self):
        with self._condition:
            self.session.pause()
            self._paused = True
            self._pause_started = time.monotonic()
            self._condition.notify_all()

    def resume(self):
        with self._condition:
            self.session.resume()
            self._origin += time.monotonic()-self._pause_started
            self._paused = False
            self._pause_started = None
            self._condition.notify_all()

    def stop(self):
        with self._condition:
            if self._thread is None:
                raise RuntimeError('Video session not started')
            self._stopping = True
            self._condition.notify_all()

    def _ready(self, timestamp=None):
        # Called with condition held; wait releases it so controls remain responsive.
        while not self._stopping:
            if self._paused:
                self._condition.wait()
                continue
            delay = 0 if timestamp is None else timestamp-(time.monotonic()-self._origin)
            if delay <= 0:
                return True
            self._condition.wait(delay)
        return False

    def _run(self):
        capture = None
        reason = 'end_of_stream'
        try:
            capture = self.capture_factory(self.video_path)
            if not capture.isOpened():
                raise OSError('Cannot open video')
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            index, previous = 0, -1.0
            sampler = Sampler()
            while True:
                with self._condition:
                    if not self._ready():
                        reason = 'user_stop'
                        break
                    ok, image = capture.read()
                    if not ok:
                        if not math.isfinite(count) or count <= 0 or index < count:
                            raise OSError('Premature decode or unknown EOF')
                        break
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)/1000
                    if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous:
                        if not math.isfinite(fps) or fps <= 0:
                            raise OSError('No usable video timestamps')
                        timestamp = index/fps
                        self.session._append('telemetry.jsonl', dict(
                            timestamp_fallback='frame_index/container_fps', frame_index=index, fps=fps))
                        if timestamp <= previous:
                            raise OSError('Non-monotonic timestamp fallback')
                    previous = timestamp
                    index += 1
                    if not sampler.accept(timestamp):
                        continue
                    if not self._ready(timestamp):
                        reason = 'user_stop'
                        break
                    self.session.process(FrameInput(image,timestamp))
        except Exception as exc:
            self.error = repr(exc)
            reason = 'source_error'
        finally:
            try:
                if capture is not None:
                    capture.release()
                with self._condition:
                    self.session.stop(reason)
            except Exception as exc:
                self.error = repr(exc)
            finally:
                self.done.set()
