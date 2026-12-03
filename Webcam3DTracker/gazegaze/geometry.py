"""Gaze-direction geometry shared by the tracker and the canvas."""

import math

import numpy as np


def gaze_angles(direction):
    """Convert a 3D gaze direction into (yaw_deg, pitch_deg).

    Uses the tracker's camera-space convention, where the camera looks along
    -Z and image y grows downward. The result is:

    - yaw: positive maps toward the right edge of the screen
    - pitch: positive = looking up, negative = looking down

    Same maths as the original ``convert_gaze_to_screen_coordinates``.
    """
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        raise ValueError("gaze direction has zero length")
    d = d / n
    forward = np.array([0.0, 0.0, -1.0])

    xz = np.array([d[0], 0.0, d[2]])
    xz_n = np.linalg.norm(xz)
    yaw = math.acos(np.clip(np.dot(forward, xz / xz_n), -1.0, 1.0)) if xz_n > 1e-12 else 0.0
    if d[0] < 0:
        yaw = -yaw

    yz = np.array([0.0, d[1], d[2]])
    yz_n = np.linalg.norm(yz)
    pitch = math.acos(np.clip(np.dot(forward, yz / yz_n), -1.0, 1.0)) if yz_n > 1e-12 else 0.0
    if d[1] > 0:
        pitch = -pitch

    # The original script flips yaw so that +yaw maps to the right of the screen.
    return -math.degrees(yaw), math.degrees(pitch)
