"""Analyze a recorded eye-tracking session.

Usage:
    python analyze_session.py sessions/2026-12-03_16-45-02
    python analyze_session.py --latest
    python analyze_session.py SESSION --background screenshot.png --aois aois.json

Writes into SESSION/analysis/:
    summary.json    duration, fps, tracking rate, screen coverage, fixation stats
    fixations.csv   detected fixations (start, end, duration, x, y)
    heatmap.png           seconds of gaze over the screen, with a colour bar
    heatmap_timeline.png  one heatmap per 30 s of the session, on a shared scale
    heatmap.npz           raw heatmap grid for notebooks
    scanpath.png    fixations in order, circle size ~ duration
    aois.csv        per-AOI fixations, dwell time, time to first fixation (with --aois)
    replay.mp4      animated gaze replay (with --replay; see also replay_session.py)

An AOI file is a JSON list of screen-pixel rectangles:
    [{"name": "header", "x": 0, "y": 0, "w": 1920, "h": 120}, ...]
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gazegaze.analysis import analyze  # noqa: E402
from gazegaze.heatmap import HeatmapConfig  # noqa: E402

DEFAULT_SESSIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions")


def latest_session(root):
    dirs = [d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "gaze.csv"))]
    if not dirs:
        sys.exit(f"No sessions found in {root}")
    return max(dirs, key=os.path.getmtime)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", help="session folder (contains gaze.csv)")
    p.add_argument("--latest", action="store_true", help="analyze the most recent session in --sessions-dir")
    p.add_argument("--sessions-dir", default=DEFAULT_SESSIONS)
    p.add_argument("--out", default=None, help="output folder (default SESSION/analysis)")
    p.add_argument("--background", default=None, help="screenshot to draw the heatmap/scanpath over")
    p.add_argument("--aois", default=None, help="JSON file of areas of interest")
    p.add_argument("--dispersion", type=float, default=None,
                   help="fixation dispersion threshold in px (default 3%% of screen diagonal)")
    p.add_argument("--min-fixation", type=float, default=0.1, help="minimum fixation duration in s (default 0.1)")
    p.add_argument("--replay", action="store_true", help="also render an animated replay.mp4")
    g = p.add_argument_group("heatmap")
    g.add_argument("--heatmap-weight", choices=("time", "samples", "fixations"), default="time",
                   help="what each gaze point counts for (default: seconds of dwell)")
    g.add_argument("--heatmap-source", choices=("screen", "reprojected"), default="screen",
                   help="logged screen pixels, or yaw/pitch re-mapped with the final canvas")
    g.add_argument("--heatmap-sigma", type=float, default=None,
                   help="blur radius in px (default 2%% of screen diagonal)")
    g.add_argument("--heatmap-chunk", type=float, default=30.0,
                   help="seconds per timeline panel, counted from session start (default 30; 0 disables)")
    g.add_argument("--include-uncalibrated", action="store_true",
                   help="keep frames from before the first calibration (C)")
    a = p.parse_args(argv)

    if a.latest:
        session = latest_session(a.sessions_dir)
    elif a.session:
        session = a.session
    else:
        p.error("give a session folder or --latest")

    cfg = HeatmapConfig(weighting=a.heatmap_weight, source=a.heatmap_source, sigma_px=a.heatmap_sigma,
                        chunk_s=a.heatmap_chunk, skip_uncalibrated=not a.include_uncalibrated)
    summary = analyze(session, out_dir=a.out, background=a.background, aoi_path=a.aois,
                      max_dispersion=a.dispersion, min_duration=a.min_fixation, heatmap_cfg=cfg)
    out_dir = a.out or os.path.join(session, "analysis")
    if a.replay:
        from gazegaze.replay import Replay

        Replay(session, background=a.background, max_width=1280,
               max_dispersion=a.dispersion, min_fixation=a.min_fixation).write_video(
            os.path.join(out_dir, "replay.mp4"))
    print(json.dumps(summary, indent=2))
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
