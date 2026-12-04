"""Robust webcam opening and reading.

On Windows the default Media Foundation (MSMF) backend sometimes opens a
camera but then fails every read (e.g. "can't grab frame. Error: -1072875772"),
especially after another app or an earlier run used the camera. We try
DirectShow first on Windows, fall back to MSMF, and only accept a backend
that actually delivers a frame. During tracking, a short run of failed reads
is retried, and the camera is reopened, instead of ending the session.
"""

import os
import sys
import time

# Must be set before cv2 is imported: avoids MSMF hardware-transform start failures.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402

BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
    "avfoundation": cv2.CAP_AVFOUNDATION,
}


def backend_order(name="auto"):
    if name != "auto":
        return [name]
    if sys.platform.startswith("win"):
        return ["dshow", "msmf", "any"]
    return ["any"]


def _try_open(index, backend, width=0, height=0, warmup_s=3.0):
    cap = cv2.VideoCapture(index, BACKENDS[backend])
    if not cap.isOpened():
        cap.release()
        return None
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Some cameras need a moment before the first frame arrives.
    deadline = time.monotonic() + warmup_s
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def open_camera(index=0, backend="auto", width=0, height=0):
    """Open camera ``index`` with the first backend that delivers frames.

    Returns (cap, backend_name). Raises RuntimeError with advice if none works.
    """
    tried = []
    for name in backend_order(backend):
        cap = _try_open(index, name, width, height)
        if cap is not None:
            return cap, name
        tried.append(name)
        print(f"[Camera] Camera {index} gave no frames with backend '{name}'.")
    raise RuntimeError(
        f"Camera {index} did not deliver frames (tried: {', '.join(tried)}). "
        "Another app probably has the webcam: OBS, Teams, Zoom, the Camera app, or an earlier tracker run. "
        "Close it, or if you're recording with OBS, click 'Start Virtual Camera' in OBS and pass its index "
        "with --camera N (find it with --list-cameras)."
    )


def list_cameras(max_index=8, backend="auto"):
    """Probe camera indices and return [(index, backend, width, height)] for those that give frames."""
    found = []
    for i in range(max_index):
        for name in backend_order(backend):
            cap = _try_open(i, name, warmup_s=1.5)
            if cap is not None:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                found.append((i, name, w, h))
                break
    return found


class RobustReader:
    """Wraps a camera so that brief read failures don't end the session.

    After ``max_failures`` consecutive failed reads, the camera is reopened
    once per ``reopen_every`` failures. ``read()`` returns (False, None) only
    when ``give_up_s`` seconds pass with no frame at all.
    """

    def __init__(self, cap, index, backend, requested_backend="auto", width=0, height=0,
                 max_failures=10, give_up_s=15.0):
        self.cap = cap
        self.index = index
        self.backend = backend
        self.requested_backend = requested_backend
        self.width = width
        self.height = height
        self.max_failures = max_failures
        self.give_up_s = give_up_s
        self.failures = 0
        self._first_fail = None

    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        if self.cap is not None:
            self.cap.release()

    def read(self):
        while True:
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if ok and frame is not None:
                if self.failures:
                    print(f"[Camera] Recovered after {self.failures} failed reads.")
                self.failures = 0
                self._first_fail = None
                return True, frame

            self.failures += 1
            now = time.monotonic()
            if self._first_fail is None:
                self._first_fail = now
            if now - self._first_fail > self.give_up_s:
                print(f"[Camera] No frames for {self.give_up_s:.0f}s; stopping.")
                return False, None
            if self.failures % self.max_failures == 0:
                print(f"[Camera] {self.failures} failed reads; reopening camera {self.index}. "
                      "If OBS or another app is using the webcam, close it or use OBS Virtual Camera "
                      "(see --list-cameras).")
                self.release()
                try:
                    self.cap, self.backend = open_camera(self.index, self.requested_backend,
                                                         self.width, self.height)
                except RuntimeError as e:
                    print(f"[Camera] {e}")
                    self.cap = None
                    time.sleep(0.5)
            else:
                time.sleep(0.03)
