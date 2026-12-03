"""Animated replay of a recorded session: the gaze point moving over the screen.

Renders frames at a fixed rate from ``gaze.csv``. Each frame shows the
current gaze point, a fading trail, the active fixation, the time, and
recent events such as calibrations and markers. Frames can be written to a
video file, shown in a window, or both.
"""

import numpy as np

from .analysis import detect_fixations, load_session, screen_size, valid_gaze, _canvas


def _fit_scale(w, h, max_width):
    return min(1.0, float(max_width) / float(w)) if max_width else 1.0


class Replay:
    def __init__(self, session_dir, background=None, max_width=1280, fps=30.0,
                 trail_s=0.6, max_dispersion=None, min_fixation=0.1):
        import cv2

        self.cv2 = cv2
        s = load_session(session_dir)
        self.session = s
        fr = s["frames"]
        sw, sh = screen_size(s)
        self.scale = _fit_scale(sw, sh, max_width)
        self.size = (max(1, int(round(sw * self.scale))), max(1, int(round(sh * self.scale))))
        self.fps = float(fps)
        self.trail_s = float(trail_s)

        ok = valid_gaze(fr)
        self.t_all = fr["t"]
        self.t = fr["t"][ok]
        self.x = fr["screen_x"][ok] * self.scale
        self.y = fr["screen_y"][ok] * self.scale
        self.duration = float(np.nanmax(self.t_all)) if len(self.t_all) else 0.0

        if max_dispersion is None:
            max_dispersion = 0.03 * float(np.hypot(sw, sh))
        self.fixations = detect_fixations(fr["t"][ok], fr["screen_x"][ok], fr["screen_y"][ok],
                                          max_dispersion=max_dispersion, min_duration=min_fixation)
        self.events = s["events"]

        bg = _canvas(self.size[0], self.size[1], background)
        # Faint grid so movement is readable on a blank background.
        if background is None:
            for k in range(1, 4):
                cv2.line(bg, (self.size[0] * k // 4, 0), (self.size[0] * k // 4, self.size[1]), (60, 60, 60), 1)
                cv2.line(bg, (0, self.size[1] * k // 4), (self.size[0], self.size[1] * k // 4), (60, 60, 60), 1)
        self.background = bg

    def render(self, t):
        """Render the replay frame at session time ``t`` (seconds)."""
        cv2 = self.cv2
        img = self.background.copy()
        W, H = self.size
        r = max(6, int(min(W, H) / 60))

        # Trail: samples in (t - trail_s, t], older = fainter and thinner.
        lo = np.searchsorted(self.t, t - self.trail_s, side="right")
        hi = np.searchsorted(self.t, t, side="right")
        pts = [(int(px), int(py)) for px, py in zip(self.x[lo:hi], self.y[lo:hi])]
        n = len(pts)
        for i in range(1, n):
            a = i / float(n)
            color = (int(80 * a), int(200 * a), int(255 * a))
            cv2.line(img, pts[i - 1], pts[i], color, max(1, int(r * 0.5 * a)), cv2.LINE_AA)

        # Active fixation ring.
        for f in self.fixations:
            if f["start"] <= t <= f["end"]:
                c = (int(f["x"] * self.scale), int(f["y"] * self.scale))
                grow = min(1.0, (t - f["start"]) / 0.5)
                cv2.circle(img, c, int(r * (1.5 + 1.5 * grow)), (0, 140, 255), 2, cv2.LINE_AA)
                break

        # Current gaze point: shown if the latest sample is recent.
        tracking = n > 0 and (t - self.t[hi - 1]) <= 0.2
        if tracking:
            cv2.circle(img, pts[-1], r, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pts[-1], r, (0, 0, 0), 2, cv2.LINE_AA)

        # HUD.
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = max(0.45, W / 2000.0)
        status = "tracking" if tracking else "no gaze"
        cv2.putText(img, f"{t:6.2f}s / {self.duration:.2f}s  {status}", (10, int(30 * fs / 0.6)),
                    font, fs, (255, 255, 255), 2, cv2.LINE_AA)
        recent = [e for e in self.events if 0 <= t - e["t"] <= 1.5]
        for k, e in enumerate(recent[-3:]):
            cv2.putText(img, e["event"], (10, int((60 + 28 * k) * fs / 0.6)), font, fs,
                        (120, 255, 120), 2, cv2.LINE_AA)
        # Progress bar.
        if self.duration > 0:
            cv2.rectangle(img, (0, H - 6), (int(W * min(1.0, t / self.duration)), H), (0, 200, 255), -1)
        return img

    def frames(self, speed=1.0):
        """Yield (t, image) at ``fps`` output frames per second of video, ``speed`` x real time."""
        step = speed / self.fps
        n = int(np.floor(self.duration / step)) + 1 if self.duration > 0 else 1
        for i in range(n):
            t = i * step
            yield t, self.render(t)

    def write_video(self, path, speed=1.0):
        cv2 = self.cv2
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not writer.isOpened():
            raise RuntimeError(f"could not open video writer for {path}")
        count = 0
        for _, img in self.frames(speed):
            writer.write(img)
            count += 1
        writer.release()
        return count

    def play(self, speed=1.0, window="Gaze Replay"):
        """Play in a window. Space = pause, Left/Right (or A/D) = seek 5 s, Q/Esc = quit."""
        import time

        cv2 = self.cv2
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, *self.size)
        t, paused = 0.0, False
        last = time.monotonic()
        while True:
            now = time.monotonic()
            if not paused:
                t += (now - last) * speed
            last = now
            if t > self.duration:
                t, paused = self.duration, True
            img = self.render(t)
            if paused:
                cv2.putText(img, "PAUSED (space)", (10, self.size[1] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, img)
            key = cv2.waitKeyEx(int(1000 / self.fps))
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                if t >= self.duration:
                    t = 0.0
            elif key in (ord("a"), 2424832, 65361):   # Left arrow (Windows / Linux codes)
                t = max(0.0, t - 5.0)
            elif key in (ord("d"), 2555904, 65363):   # Right arrow
                t = min(self.duration, t + 5.0)
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
        cv2.destroyWindow(window)
