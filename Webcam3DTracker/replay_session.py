"""Animate a recorded session: the tracked gaze point moving over the screen.

Usage:
    python replay_session.py --latest                  # play in a window
    python replay_session.py SESSION --video replay.mp4 # save a video instead
    python replay_session.py SESSION --show --video out.mp4 --background screenshot.png --speed 2

Window controls: Space = pause/resume, Left/Right or A/D = seek 5 s, Q/Esc = quit.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_session import DEFAULT_SESSIONS, latest_session  # noqa: E402
from gazegaze.replay import Replay  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", help="session folder (contains gaze.csv)")
    p.add_argument("--latest", action="store_true", help="use the most recent session in --sessions-dir")
    p.add_argument("--sessions-dir", default=DEFAULT_SESSIONS)
    p.add_argument("--video", default=None, help="write an .mp4 replay to this path")
    p.add_argument("--show", action="store_true", help="play in a window (default when --video is not given)")
    p.add_argument("--background", default=None, help="screenshot to draw the gaze over")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 2 = twice real time")
    p.add_argument("--trail", type=float, default=0.6, help="trail length in seconds (default 0.6)")
    p.add_argument("--max-width", type=int, default=1280, help="scale the screen down to this width (default 1280)")
    p.add_argument("--fps", type=float, default=30.0, help="replay frame rate (default 30)")
    a = p.parse_args(argv)

    if a.latest:
        session = latest_session(a.sessions_dir)
    elif a.session:
        session = a.session
    else:
        p.error("give a session folder or --latest")
    if a.speed <= 0:
        p.error("--speed must be positive")

    r = Replay(session, background=a.background, max_width=a.max_width, fps=a.fps, trail_s=a.trail)
    print(f"Session {session}: {r.duration:.1f}s, {len(r.t)} gaze samples, {len(r.fixations)} fixations")
    if a.video:
        n = r.write_video(a.video, speed=a.speed)
        print(f"Wrote {n} frames to {a.video}")
    if a.show or not a.video:
        r.play(speed=a.speed)


if __name__ == "__main__":
    main()
