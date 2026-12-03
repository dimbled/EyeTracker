"""Live gaze overlay: a ring that floats over everything on screen at the tracked gaze point.

The tracker writes the latest screen position to a small text file; this
script follows it. The easiest way to use it is through the tracker:

    python MonitorTracking.py --overlay

or run it yourself next to the tracker:

    python MonitorTracking.py --position-file gaze_position.txt
    python gaze_overlay.py gaze_position.txt

The ring hides itself when the position stops updating (no face or no
calibration). Press Ctrl+C in the terminal, or close the tracker, to stop it.

Uses only tkinter (Python standard library). The area around the ring is fully
transparent on Windows and macOS. On Linux the ring sits on a small dark
square, which is semi-transparent if a compositor is running.
"""

import argparse
import os
import sys
import threading
import time
import tkinter as tk

KEY = "#ff00fe"  # colour that is made transparent where the platform supports it


def read_position(path):
    try:
        with open(path) as f:
            x, y = f.read().strip().split(",")[:2]
        return int(float(x)), int(float(y))
    except (OSError, ValueError):
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description="Floating on-screen gaze marker.")
    p.add_argument("position_file", help="file the tracker writes 'x,y' into")
    p.add_argument("--radius", type=int, default=40, help="ring radius in pixels (default 40)")
    p.add_argument("--color", default="#00ff66", help="ring colour (default green)")
    p.add_argument("--width", type=int, default=6, help="ring thickness (default 6)")
    p.add_argument("--stale", type=float, default=0.5,
                   help="hide the ring if the position is older than this many seconds (default 0.5)")
    p.add_argument("--smooth", type=float, default=0.5,
                   help="0..1, how much to smooth movement (0 = none, default 0.5)")
    # Used by MonitorTracking.py --overlay: quit when the tracker's pipe to our stdin closes.
    p.add_argument("--exit-with-stdin", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    r = a.radius
    size = 2 * r + 2 * a.width
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry(f"{size}x{size}+0+0")
    canvas = tk.Canvas(root, width=size, height=size, highlightthickness=0, bd=0, bg=KEY)
    canvas.pack()

    if sys.platform.startswith("win"):
        root.attributes("-transparentcolor", KEY)
    elif sys.platform == "darwin":
        root.attributes("-transparent", True)
        root.config(bg="systemTransparent")
        canvas.config(bg="systemTransparent")
    else:
        # X11 has no per-colour transparency: use a dark square, semi-transparent with a compositor.
        canvas.config(bg="#202020")
        try:
            root.attributes("-alpha", 0.6)
        except tk.TclError:
            pass

    c = size / 2.0
    canvas.create_oval(c - r, c - r, c + r, c + r, outline=a.color, width=a.width)
    canvas.create_oval(c - 3, c - 3, c + 3, c + 3, fill=a.color, outline=a.color)

    state = {"x": None, "y": None, "shown": True, "parent_gone": False}

    if a.exit_with_stdin:
        def watch_stdin():
            try:
                sys.stdin.read()  # returns at EOF, i.e. when the tracker exits
            except Exception:
                pass
            state["parent_gone"] = True

        threading.Thread(target=watch_stdin, daemon=True).start()

    def tick():
        if state["parent_gone"]:
            root.destroy()
            return
        pos = read_position(a.position_file)
        try:
            age = time.time() - os.path.getmtime(a.position_file)
        except OSError:
            age = float("inf")
        if pos is None or age > a.stale:
            if state["shown"]:
                root.withdraw()
                state["shown"] = False
        else:
            x, y = pos
            if state["x"] is None:
                state["x"], state["y"] = x, y
            k = min(max(a.smooth, 0.0), 0.95)
            state["x"] = k * state["x"] + (1 - k) * x
            state["y"] = k * state["y"] + (1 - k) * y
            root.geometry(f"+{int(state['x'] - size / 2)}+{int(state['y'] - size / 2)}")
            if not state["shown"]:
                root.deiconify()
                root.attributes("-topmost", True)
                state["shown"] = True
        root.after(15, tick)

    root.after(15, tick)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
