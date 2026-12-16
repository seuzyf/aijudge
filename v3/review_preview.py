"""Only the latest preview is shared. Never block production on a viewer."""
import logging
import os

WIDTH, HEIGHT = 960, 720
_channel = None


class PreviewBuffer:
    def __init__(self, ctx):
        self.pixels = ctx.RawArray('B', WIDTH * HEIGHT * 3)
        self.info = ctx.RawArray('I', 3)
        self.caption = ctx.RawArray('c', 256)
        self.guard = ctx.Lock()
        self.last_seen = 0

    def put(self, rgb, caption):
        h, w = rgb.shape[:2]
        if not self.guard.acquire(False):
            return
        try:
            memoryview(self.pixels).cast('B')[:rgb.nbytes] = memoryview(rgb).cast('B')
            self.caption.value = caption.encode('utf-8')[:255]
            self.info[1], self.info[2] = w, h
            self.info[0] += 1
        finally:
            self.guard.release()

    def take(self):
        if self.last_seen == self.info[0] or not self.guard.acquire(False):
            return None
        try:
            self.last_seen, w, h = self.info
            data = bytes(memoryview(self.pixels).cast('B')[:w*h*3])
            return data, w, h, self.caption.value.decode('utf-8', 'ignore')
        finally:
            self.guard.release()


def connect(buffer):
    global _channel
    _channel = buffer


def publish(path, result, image=None):
    """复用推理用的 BGR 数组或 RGB PIL 图片。没有解码图时才读取源文件。"""
    if _channel is None:
        return
    try:
        import cv2
        import numpy as np
        if image is None:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return
        is_rgb = not isinstance(image, np.ndarray)
        frame = np.asarray(image)
        h, w = frame.shape[:2]
        scale = min(WIDTH / w, HEIGHT / h)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(w*scale)), max(1, int(h*scale))),
                               interpolation=cv2.INTER_AREA)
        if not is_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            return
        _channel.put(np.ascontiguousarray(frame), f'{result}   /   {os.path.basename(path)}')
    except Exception as exc:
        logging.warning('预览图片失败 %s %s', path, exc)
