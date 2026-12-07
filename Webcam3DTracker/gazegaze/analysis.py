"""Offline analysis of recorded sessions.

Everything works on plain numpy arrays loaded from ``gaze.csv``, so these
functions can also be used from a notebook.
"""

import csv
import json
import os

import numpy as np

from .datalog import FRAME_FIELDS


# --------------------------------------------------------------------- loading
def load_session(session_dir):
    """Load a session folder into ``{"meta", "events", "frames"}``.

    ``frames`` maps each column name to a float array; empty cells become NaN.
    """
    with open(os.path.join(session_dir, "metadata.json")) as f:
        meta = json.load(f)

    cols = {k: [] for k in FRAME_FIELDS}
    with open(os.path.join(session_dir, "gaze.csv"), newline="") as f:
        for row in csv.DictReader(f):
            for k in FRAME_FIELDS:
                v = row.get(k, "")
                cols[k].append(float(v) if v not in ("", None) else np.nan)
    frames = {k: np.asarray(v, dtype=float) for k, v in cols.items()}

    events = []
    ev_path = os.path.join(session_dir, "events.csv")
    if os.path.exists(ev_path):
        with open(ev_path, newline="") as f:
            for row in csv.DictReader(f):
                row["t"] = float(row["t"])
                row["frame"] = int(row["frame"])
                events.append(row)
    return {"meta": meta, "frames": frames, "events": events, "dir": session_dir}


def screen_size(session):
    meta = session["meta"]
    return int(meta["screen_width"]), int(meta["screen_height"])


def valid_gaze(frames):
    """Boolean mask of frames with a tracked, on-screen gaze sample."""
    return (
        (frames["tracking"] == 1)
        & np.isfinite(frames["screen_x"])
        & np.isfinite(frames["screen_y"])
    )


# ------------------------------------------------------------------ fixations
def detect_fixations(t, x, y, max_dispersion=60.0, min_duration=0.1, max_gap=0.075):
    """Dispersion-threshold fixation detection (I-DT, Salvucci & Goldberg 2000).

    ``t`` in seconds, ``x``/``y`` in screen pixels. NaN samples are dropped.
    Dispersion is ``(max x - min x) + (max y - min y)``. A gap in the samples
    longer than ``max_gap`` seconds, such as a blink or lost face, ends the
    current fixation.

    Returns a list of dicts with start, end, duration, x, y (centroid) and n.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    t, x, y = t[ok], x[ok], y[ok]
    n = len(t)
    fixations = []

    def disp(a, b):
        return (x[a:b].max() - x[a:b].min()) + (y[a:b].max() - y[a:b].min())

    def contiguous(a, b):
        return b - a < 2 or np.all(np.diff(t[a:b]) <= max_gap)

    i = 0
    while i < n:
        # Smallest window starting at i that spans min_duration.
        j = i + 1
        while j < n and t[j - 1] - t[i] < min_duration:
            j += 1
        if t[j - 1] - t[i] < min_duration:
            break
        if disp(i, j) <= max_dispersion and contiguous(i, j):
            while j < n and t[j] - t[j - 1] <= max_gap and disp(i, j + 1) <= max_dispersion:
                j += 1
            fixations.append({
                "start": float(t[i]),
                "end": float(t[j - 1]),
                "duration": float(t[j - 1] - t[i]),
                "x": float(x[i:j].mean()),
                "y": float(y[i:j].mean()),
                "n": int(j - i),
            })
            i = j
        else:
            i += 1
    return fixations


# ------------------------------------------------------------------------ AOIs
def load_aois(path):
    """Load areas of interest from JSON: ``[{"name", "x", "y", "w", "h"}, ...]``
    (or ``{"aois": [...]}``), in screen pixels."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("aois", [])
    for a in data:
        for k in ("name", "x", "y", "w", "h"):
            if k not in a:
                raise ValueError(f"AOI missing '{k}': {a}")
    return data


def aoi_stats(fixations, aois):
    """Per-AOI fixation count, total dwell time and time to first fixation."""
    out = []
    for a in aois:
        hits = [
            f for f in fixations
            if a["x"] <= f["x"] < a["x"] + a["w"] and a["y"] <= f["y"] < a["y"] + a["h"]
        ]
        out.append({
            "name": a["name"],
            "fixations": len(hits),
            "dwell_s": round(sum(f["duration"] for f in hits), 4),
            "first_fixation_s": round(hits[0]["start"], 4) if hits else None,
        })
    return out


# --------------------------------------------------------------------- summary
def summarize(session, fixations=None, grid=(16, 9)):
    fr = session["frames"]
    w, h = screen_size(session)
    n = len(fr["t"])
    duration = float(np.nanmax(fr["t"]) - np.nanmin(fr["t"])) if n > 1 else 0.0
    valid = valid_gaze(fr)

    coverage = 0.0
    if valid.any():
        gx = np.clip((fr["screen_x"][valid] / w * grid[0]).astype(int), 0, grid[0] - 1)
        gy = np.clip((fr["screen_y"][valid] / h * grid[1]).astype(int), 0, grid[1] - 1)
        coverage = len(set(zip(gx.tolist(), gy.tolist()))) / float(grid[0] * grid[1])

    s = {
        "session": os.path.basename(os.path.normpath(session["dir"])),
        "duration_s": round(duration, 3),
        "frames": n,
        "fps": round((n - 1) / duration, 2) if duration > 0 else None,
        "face_detected_pct": round(100 * float(np.nanmean(fr["face"] == 1)), 2) if n else 0.0,
        "tracking_pct": round(100 * float(np.mean(valid)), 2) if n else 0.0,
        "screen": [w, h],
        "screen_coverage_pct": round(100 * coverage, 2),
        "events": len(session["events"]),
    }
    last = np.flatnonzero(np.isfinite(fr["canvas_left"]))
    if len(last):
        i = last[-1]
        s["final_canvas_deg"] = {
            k: round(float(fr[f"canvas_{k}"][i]), 3) for k in ("left", "right", "bottom", "top")
        }
    if fixations is not None:
        d = [f["duration"] for f in fixations]
        s["fixations"] = len(fixations)
        s["mean_fixation_s"] = round(float(np.mean(d)), 4) if d else None
        s["fixation_time_pct"] = round(100 * sum(d) / duration, 2) if duration > 0 else None
    return s


# --------------------------------------------------------------------- drawing
def _canvas(w, h, background=None):
    import cv2

    if background is not None:
        img = cv2.imread(background)
        if img is None:
            raise FileNotFoundError(background)
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return np.full((h, w, 3), 40, np.uint8)


def heatmap_image(x, y, width, height, sigma_px=None, background=None, alpha=0.6, weights=None):
    """Gaussian-smoothed gaze density over the screen, as a BGR image.

    Simple version for notebooks. ``analyze()`` uses ``gazegaze.heatmap``,
    which weights by time, adds a colour bar and a 30 s timeline.
    """
    import cv2

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    # Accumulate at reduced resolution for speed; then upsample.
    scale = max(1, int(max(width, height) // 480))
    sw, sh = max(1, width // scale), max(1, height // scale)
    acc = np.zeros((sh, sw), np.float32)
    if ok.any():
        xi = np.clip((x[ok] / scale).astype(int), 0, sw - 1)
        yi = np.clip((y[ok] / scale).astype(int), 0, sh - 1)
        wts = None if weights is None else np.asarray(weights, float)[ok]
        np.add.at(acc, (yi, xi), 1.0 if wts is None else wts)
    sigma = (sigma_px or max(width, height) / 40.0) / scale
    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if acc.max() > 0:
        acc /= acc.max()
    acc = cv2.resize(acc, (width, height), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_JET)

    base = _canvas(width, height, background)
    a = (np.clip(acc * 1.5, 0, 1) * alpha)[..., None]
    return (base * (1 - a) + color * a).astype(np.uint8)


def scanpath_image(fixations, width, height, background=None, max_radius=None):
    """Fixations as numbered circles (area ~ duration) joined in order."""
    import cv2

    img = _canvas(width, height, background)
    if not fixations:
        return img
    max_radius = max_radius or max(width, height) / 30.0
    dmax = max(f["duration"] for f in fixations) or 1.0
    pts = [(int(round(f["x"])), int(round(f["y"]))) for f in fixations]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, a, b, (255, 200, 0), 2, cv2.LINE_AA)
    font_scale = max(0.4, max(width, height) / 2400.0)
    for k, (f, p) in enumerate(zip(fixations, pts), 1):
        r = int(max(4, max_radius * np.sqrt(f["duration"] / dmax)))
        overlay = img.copy()
        cv2.circle(overlay, p, r, (0, 140, 255), -1, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
        cv2.circle(img, p, r, (0, 90, 255), 2, cv2.LINE_AA)
        cv2.putText(img, str(k), (p[0] - r // 2, p[1] + r // 3), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def draw_aois(img, aois):
    import cv2

    for a in aois:
        p0 = (int(a["x"]), int(a["y"]))
        p1 = (int(a["x"] + a["w"]), int(a["y"] + a["h"]))
        cv2.rectangle(img, p0, p1, (255, 255, 255), 2)
        cv2.putText(img, a["name"], (p0[0] + 4, p0[1] + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------ pipeline
def analyze(session_dir, out_dir=None, background=None, aoi_path=None,
            max_dispersion=None, min_duration=0.1, heatmap_cfg=None):
    """Run the full analysis and write results into ``out_dir``.

    Writes summary.json, fixations.csv, heatmap.png, heatmap_timeline.png,
    heatmap.npz, scanpath.png and, when AOIs are given, aois.csv. Returns the
    summary dict. ``heatmap_cfg`` is a ``heatmap.HeatmapConfig``.
    """
    import cv2

    from .heatmap import HeatmapConfig, build_session_heatmaps

    session = load_session(session_dir)
    out_dir = out_dir or os.path.join(session_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    w, h = screen_size(session)
    fr = session["frames"]
    valid = valid_gaze(fr)
    t, x, y = fr["t"][valid], fr["screen_x"][valid], fr["screen_y"][valid]

    # Default dispersion: ~3% of the screen diagonal (webcam gaze is noisy).
    if max_dispersion is None:
        max_dispersion = 0.03 * float(np.hypot(w, h))
    fixations = detect_fixations(t, x, y, max_dispersion=max_dispersion, min_duration=min_duration)

    with open(os.path.join(out_dir, "fixations.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["index", "start", "end", "duration", "x", "y", "n"])
        wr.writeheader()
        for i, fx in enumerate(fixations, 1):
            wr.writerow({"index": i, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in fx.items()}})

    summary = summarize(session, fixations)
    summary["fixation_params"] = {"max_dispersion_px": round(max_dispersion, 2), "min_duration_s": min_duration}

    aois = load_aois(aoi_path) if aoi_path else []
    if aois:
        stats = aoi_stats(fixations, aois)
        summary["aois"] = stats
        with open(os.path.join(out_dir, "aois.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["name", "fixations", "dwell_s", "first_fixation_s"])
            wr.writeheader()
            wr.writerows(stats)

    cfg = heatmap_cfg or HeatmapConfig()
    if cfg.fixation_dispersion_px is None:
        cfg.fixation_dispersion_px = max_dispersion
    cfg.min_fixation_s = min_duration
    summary["heatmap"] = build_session_heatmaps(session, out_dir, cfg, background=background, aois=aois)

    scan = scanpath_image(fixations, w, h, background=background)
    if aois:
        draw_aois(scan, aois)
    cv2.imwrite(os.path.join(out_dir, "scanpath.png"), scan)

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
