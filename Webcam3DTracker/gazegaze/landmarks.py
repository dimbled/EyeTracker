"""Face + iris landmarks from MediaPipe, across MediaPipe versions.

The original tracker used ``mp.solutions.face_mesh``. That legacy API is not
shipped in MediaPipe 0.10.30 and later, which are the only versions published
for Python 3.13+. This module uses the legacy API when it is present and
otherwise falls back to the Tasks ``FaceLandmarker``. Both return the same
478-point topology, including iris centres at 468 (left) and 473 (right).
"""

import os
import time
import urllib.request

import cv2

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "face_landmarker.task")


def ensure_model(path=DEFAULT_MODEL_PATH, url=MODEL_URL):
    """Download the FaceLandmarker model on first use."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[Landmarks] Downloading face landmarker model to {path} ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


class FaceLandmarks:
    """``process(frame_bgr)`` returns a list of landmarks (``.x .y .z``) or None."""

    def __init__(self, backend="auto", model_path=None,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        import mediapipe as mp

        self.version = getattr(mp, "__version__", "unknown")
        use_legacy = backend == "solutions" or (backend == "auto" and hasattr(mp, "solutions"))
        if backend == "solutions" and not hasattr(mp, "solutions"):
            raise RuntimeError(f"mediapipe {self.version} has no 'solutions' API; use backend='tasks'")

        if use_legacy:
            self.backend = "solutions"
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision

            self.backend = "tasks"
            self._mp = mp
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model(model_path or DEFAULT_MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(opts)
            self._t0 = time.monotonic()
            self._last_ts = -1

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.backend == "solutions":
            res = self._mesh.process(rgb)
            return res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None

        # Tasks VIDEO mode needs strictly increasing millisecond timestamps.
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(image, ts)
        return res.face_landmarks[0] if res.face_landmarks else None

    def close(self):
        if self.backend == "solutions":
            self._mesh.close()
        else:
            self._landmarker.close()
