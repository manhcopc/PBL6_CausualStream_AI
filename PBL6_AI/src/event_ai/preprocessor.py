from collections import deque
from queue import Queue, Full, Empty
import math
import cv2
import numpy as np
from .models import FrameInput


class Sampler:
    def __init__(self, interval=.5):
        if not math.isfinite(interval) or interval <= 0: raise ValueError("Invalid sampling interval")
        self.interval, self.next_mark = interval, None

    def accept(self, timestamp):
        if not math.isfinite(timestamp) or timestamp < 0: return False
        if self.next_mark is None:
            self.next_mark = timestamp + self.interval
            return True
        if timestamp < self.next_mark: return False
        self.next_mark += (math.floor((timestamp-self.next_mark)/self.interval)+1)*self.interval
        return True


class DropOldestQueue(Queue):
    def __init__(self, capacity=4):
        if capacity < 1: raise ValueError("Invalid queue capacity")
        super().__init__(capacity)
        self.dropped = 0

    def put(self, item, block=True, timeout=None):
        # Atomic eviction with Queue's consumer mutex.
        with self.not_full:
            if self._qsize() == self.maxsize:
                self._get()
                self.unfinished_tasks -= 1
                self.dropped += 1
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()


def gray(image):
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160,90), interpolation=cv2.INTER_AREA).astype(np.float64)


def motion_score(a, b):
    # Wang SSIM: 11x11 Gaussian, sigma=1.5, population covariance,
    # L=255, K1=.01, K2=.03; mean over valid interior pixels.
    a,b = gray(a),gray(b)
    blur = lambda x: cv2.GaussianBlur(x,(11,11),1.5)
    ma,mb = blur(a),blur(b)
    va,vb,cov = blur(a*a)-ma*ma,blur(b*b)-mb*mb,blur(a*b)-ma*mb
    s = ((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))
    return float(1-s[5:-5,5:-5].mean())


class Preprocessor:
    def __init__(self):
        self.frames = deque(maxlen=4)
        self.anchor = None
        self.anchor_timestamp = None

    def append(self, frame):
        self.frames.append(FrameInput(frame.image.copy(), frame.timestamp))

    @property
    def timestamps(self):
        return [f.timestamp for f in self.frames]

    def grid(self):
        if len(self.frames)<4: return None
        tiles=[]
        for i,frame in enumerate(self.frames):
            h,w=frame.image.shape[:2]
            scale=min(336/w,336/h)
            nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
            tile=np.zeros((336,336,3),np.uint8)
            x,y=(336-nw)//2,(336-nh)//2
            tile[y:y+nh,x:x+nw]=cv2.resize(frame.image,(nw,nh),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,f"[{i+1}]",(10,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            tiles.append(tile)
        return np.concatenate([np.concatenate(tiles[:2],axis=1),np.concatenate(tiles[2:],axis=1)],axis=0)

    def should_gate(self, frame, threshold, pending, probe_interval):
        return (threshold is not None and self.anchor is not None and not pending
                and frame.timestamp-self.anchor_timestamp < probe_interval
                and motion_score(self.anchor,frame.image) < threshold)

    def anchor_valid(self, frame):
        self.anchor,self.anchor_timestamp=frame.image.copy(),frame.timestamp
