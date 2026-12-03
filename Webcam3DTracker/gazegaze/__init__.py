"""Gaze Gaze: support modules for the webcam eye tracker.

- ``landmarks``: MediaPipe face/iris landmarks, working on both the legacy
  ``mp.solutions`` API and the newer Tasks API.
- ``geometry``: gaze-direction -> yaw/pitch angles.
- ``canvas``: the self-calibrating, progressively expanding screen canvas.
- ``datalog``: per-frame session recording (CSV + metadata).
- ``analysis``: offline tools (summary, fixations, heatmap, scanpath, AOIs).
"""

__version__ = "0.1.0"
