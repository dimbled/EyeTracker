"""Session recording for the webcam eye tracker.

Each run of the tracker creates one session folder::

    sessions/2026-12-03_16-45-02/
        metadata.json   screen size, camera, settings, start/end time
        gaze.csv        one row per camera frame (see FRAME_FIELDS)
        events.csv      calibrations, markers, canvas resets, toggles

A row is written for *every* frame, including frames with no face, so dropouts
and blinks remain visible in the data. Gaze columns are empty when there is no
valid gaze for that frame.
"""

import csv
import json
import os
import platform
import time
from datetime import datetime

FRAME_FIELDS = [
    "t",            # seconds since session start (monotonic clock)
    "frame",        # frame index from 0
    "face",         # 1 if a face was detected
    "tracking",     # 1 if eye spheres are locked and gaze is valid
    "yaw",          # calibrated gaze yaw, degrees (+ = right of screen)
    "pitch",        # calibrated gaze pitch, degrees (+ = up)
    "dir_x", "dir_y", "dir_z",        # smoothed combined 3D gaze direction
    "head_x", "head_y", "head_z",     # head centre, camera/image units
    "screen_x", "screen_y",           # mapped screen pixel
    "canvas_left", "canvas_right", "canvas_bottom", "canvas_top",  # degrees
    "mouse",        # 1 if mouse control was on
]

EVENT_FIELDS = ["t", "frame", "event", "detail"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    try:  # numpy scalars
        import numpy as np

        if isinstance(v, np.generic):
            return _fmt(v.item())
    except ImportError:  # pragma: no cover
        pass
    return v


class SessionLogger:
    def __init__(self, root_dir, metadata=None, name=None, flush_every=30, clock=time.monotonic):
        name = name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = os.path.join(root_dir, name)
        suffix = 1
        while os.path.exists(self.dir):
            self.dir = os.path.join(root_dir, f"{name}_{suffix}")
            suffix += 1
        os.makedirs(self.dir)

        self._clock = clock
        self._t0 = clock()
        self._flush_every = max(1, int(flush_every))
        self.frames = 0
        self.tracked_frames = 0
        self.closed = False

        self.metadata = {
            "format_version": 1,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        self.metadata.update(metadata or {})
        self._write_metadata()

        self._gaze_f = open(os.path.join(self.dir, "gaze.csv"), "w", newline="")
        self._gaze = csv.DictWriter(self._gaze_f, fieldnames=FRAME_FIELDS)
        self._gaze.writeheader()
        self._events_f = open(os.path.join(self.dir, "events.csv"), "w", newline="")
        self._events = csv.writer(self._events_f)
        self._events.writerow(EVENT_FIELDS)

    def now(self):
        return self._clock() - self._t0

    def log_frame(self, **values):
        """Write one frame. Unknown keys raise; missing keys are left empty."""
        unknown = set(values) - set(FRAME_FIELDS)
        if unknown:
            raise KeyError(f"unknown frame fields: {sorted(unknown)}")
        row = {k: _fmt(values.get(k)) for k in FRAME_FIELDS}
        if row["t"] == "":
            row["t"] = _fmt(self.now())
        if row["frame"] == "":
            row["frame"] = self.frames
        self._gaze.writerow(row)
        self.frames += 1
        if values.get("tracking"):
            self.tracked_frames += 1
        if self.frames % self._flush_every == 0:
            self._gaze_f.flush()

    def log_event(self, event, detail="", frame=None):
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail)
        self._events.writerow([_fmt(self.now()), self.frames if frame is None else frame, event, detail])
        self._events_f.flush()

    def update_metadata(self, **values):
        self.metadata.update(values)
        self._write_metadata()

    def _write_metadata(self):
        path = os.path.join(self.dir, "metadata.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
        os.replace(tmp, path)

    def close(self):
        if self.closed:
            return
        self.closed = True
        duration = self.now()
        self._gaze_f.close()
        self._events_f.close()
        self.update_metadata(
            ended_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            duration_s=round(duration, 3),
            frames=self.frames,
            tracked_frames=self.tracked_frames,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_latest_position(path, x, y):
    """Overwrite ``path`` with "x,y" (the original tracker's live-position file).

    Returns False instead of raising if the file is locked by a reader (common
    on Windows), so a slow consumer never crashes the tracker.
    """
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(f"{x},{y}\n")
        os.replace(tmp, path)
        return True
    except OSError:
        return False
