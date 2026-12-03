"""Progressive, self-calibrating screen canvas (proposal Objective 4).

Usual webcam trackers calibrate by having the user fixate a grid of targets.
Here the mapping from gaze angle to screen space starts as a small box around
the centre calibration point and *grows* whenever the user's gaze settles
beyond its current bounds. The user only needs to look around the screen,
for example at its edges and corners, and the canvas converges on the angular
extent of their monitor.

All angles are in degrees, after the centre-calibration offset is applied, so
(0, 0) is the point the user looked at when calibrating. Yaw grows to the
right of the screen and pitch grows upward. Each of the four edges expands
independently, because the camera is rarely centred on the monitor.

Robustness:
- Samples whose magnitude exceeds ``max_half_*`` times ``reject_factor`` are
  treated as looking away from the screen and are ignored.
- An edge only moves to the *median* of the last ``window`` samples, so blinks,
  single-frame landmark glitches and quick glances do not stretch the canvas.
- Edges never grow past ``max_half_*``.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class CanvasBounds:
    left: float    # yaw at the left screen edge (negative)
    right: float   # yaw at the right screen edge (positive)
    bottom: float  # pitch at the bottom screen edge (negative)
    top: float     # pitch at the top screen edge (positive)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.top - self.bottom

    def as_tuple(self):
        return (self.left, self.right, self.bottom, self.top)


class ProgressiveCanvas:
    def __init__(
        self,
        screen_width,
        screen_height,
        min_half_yaw=4.0,
        min_half_pitch=2.5,
        max_half_yaw=35.0,
        max_half_pitch=25.0,
        window=9,
        reject_factor=1.5,
        margin_px=10,
    ):
        if window < 1:
            raise ValueError("window must be >= 1")
        if not (0 < min_half_yaw <= max_half_yaw and 0 < min_half_pitch <= max_half_pitch):
            raise ValueError("need 0 < min_half <= max_half for yaw and pitch")
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.min_half_yaw = float(min_half_yaw)
        self.min_half_pitch = float(min_half_pitch)
        self.max_half_yaw = float(max_half_yaw)
        self.max_half_pitch = float(max_half_pitch)
        self.window = int(window)
        self.reject_factor = float(reject_factor)
        self.margin_px = int(margin_px)
        self.frozen = False
        self._recent = deque(maxlen=self.window)
        self.expansions = 0
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        """Return to the initial small box around the calibration centre."""
        self.bounds = CanvasBounds(
            left=-self.min_half_yaw,
            right=self.min_half_yaw,
            bottom=-self.min_half_pitch,
            top=self.min_half_pitch,
        )
        self._recent.clear()
        self.expansions = 0

    def is_outlier(self, yaw, pitch):
        return (
            not np.isfinite(yaw)
            or not np.isfinite(pitch)
            or abs(yaw) > self.max_half_yaw * self.reject_factor
            or abs(pitch) > self.max_half_pitch * self.reject_factor
        )

    def update(self, yaw, pitch):
        """Feed one calibrated gaze sample. Returns True if the canvas grew."""
        if self.is_outlier(yaw, pitch):
            return False
        self._recent.append((float(yaw), float(pitch)))
        if self.frozen or len(self._recent) < self.window:
            return False

        med_yaw, med_pitch = np.median(np.asarray(self._recent), axis=0)
        b = self.bounds
        grew = False
        if med_yaw > b.right:
            b.right = min(med_yaw, self.max_half_yaw)
            grew = True
        elif med_yaw < b.left:
            b.left = max(med_yaw, -self.max_half_yaw)
            grew = True
        if med_pitch > b.top:
            b.top = min(med_pitch, self.max_half_pitch)
            grew = True
        elif med_pitch < b.bottom:
            b.bottom = max(med_pitch, -self.max_half_pitch)
            grew = True
        if grew:
            self.expansions += 1
        return grew

    # ---------------------------------------------------------------- mapping
    def normalize(self, yaw, pitch):
        """Map angles to (u, v) in [0, 1]; u = left->right, v = top->bottom."""
        b = self.bounds
        u = (yaw - b.left) / b.width
        v = (b.top - pitch) / b.height
        return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))

    def to_screen(self, yaw, pitch):
        """Map angles to integer screen pixels, kept ``margin_px`` from the edges."""
        u, v = self.normalize(yaw, pitch)
        m = self.margin_px
        x = int(round(m + u * (self.screen_width - 1 - 2 * m)))
        y = int(round(m + v * (self.screen_height - 1 - 2 * m)))
        return x, y

    def params(self):
        """Settings, for session metadata."""
        return {
            "min_half_yaw": self.min_half_yaw,
            "min_half_pitch": self.min_half_pitch,
            "max_half_yaw": self.max_half_yaw,
            "max_half_pitch": self.max_half_pitch,
            "window": self.window,
            "reject_factor": self.reject_factor,
        }


class FixedCanvas:
    """The original fixed mapping: +/-15 deg yaw and +/-5 deg pitch fill the screen."""

    frozen = True
    expansions = 0

    def __init__(self, screen_width, screen_height, half_yaw=15.0, half_pitch=5.0, margin_px=10):
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.bounds = CanvasBounds(-half_yaw, half_yaw, -half_pitch, half_pitch)
        self.margin_px = margin_px

    def reset(self):
        pass

    def update(self, yaw, pitch):
        return False

    normalize = ProgressiveCanvas.normalize
    to_screen = ProgressiveCanvas.to_screen

    def params(self):
        return {"fixed": True, "half_yaw": self.bounds.right, "half_pitch": self.bounds.top}
