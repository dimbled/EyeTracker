"""Session gaze heatmaps: where the user looked over a whole tracking session.

Data flow::

    load_session(dir)                       analysis.py
        |
        v
    select_samples(session, cfg)  -> GazeSamples      which frames count, and how much
        |   (optional) reproject_to_canvas()            fix early samples mapped by a smaller canvas
        v
    accumulate(samples, w, h, cfg) -> DensityGrid       seconds of gaze per cell, smoothed
        |                    \\
        |                     time_slices(samples, ...) -> [DensityGrid]   one heatmap per 30 s chunk
        v
    render_heatmap(grid, ...)      -> BGR image         colour, alpha, background, colour bar
    render_timeline(grids, ...)    -> BGR image         small multiples, one panel per chunk
    heatmap_stats(grid, ...)       -> dict              peak, spread, top regions (for summary.json)
    save_grid(grid, path)                               raw numbers for notebooks / comparison
        |
        v
    build_session_heatmaps(session, out_dir, cfg, ...)  one entry point, called by analyze()

Density units: ``DensityGrid.smoothed`` is "seconds of gaze nearby": each
sample contributes its weight times a Gaussian whose *peak* is 1. A point
looked at steadily for 5 s reads 5 s at its centre, whatever the cell size.
"""

import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .analysis import detect_fixations, draw_aois, screen_size, valid_gaze, _canvas

# Event names written by MonitorTracking.py.
CALIBRATE_EVENT = "calibrate_center"

ROW_NAMES = {3: ("top", "middle", "bottom")}
COL_NAMES = {4: ("left", "center-left", "center-right", "right")}


def fmt_time(s):
    s = max(0.0, float(s))
    m, sec = divmod(int(round(s)), 60)
    return f"{m}:{sec:02d}"


# ----------------------------------------------------------------- data types
@dataclass
class HeatmapConfig:
    """Every knob for heatmap generation. Defaults are what ``analyze()`` uses."""

    # Which samples count.
    weighting: str = "time"          # "time" (seconds of dwell), "samples" (1 per frame), "fixations"
    max_dwell_s: float = 0.075       # cap per-sample dwell so dropped frames add no weight
    skip_uncalibrated: bool = True   # drop samples before the first calibrate_center event
    source: str = "screen"           # "screen" (logged pixels) or "reprojected" (yaw/pitch via final canvas)
    fixation_dispersion_px: Optional[float] = None  # weighting="fixations"; None -> 3% of diagonal
    min_fixation_s: float = 0.1

    # Density grid.
    cell_px: Optional[int] = None    # accumulation cell size; None -> longest side / 480
    sigma_px: Optional[float] = None  # Gaussian blur; None -> screen diagonal * 0.02

    # Time-resolved output: fixed-length chunks from session start, so chunk k
    # covers the same seconds in every session. The last chunk is cut short.
    chunk_s: float = 30.0            # 0 disables heatmap_timeline.png

    # Rendering.
    colormap: str = "jet"            # any cv2.COLORMAP_* name, lower case
    alpha: float = 0.6               # overlay strength at the peak
    min_visible: float = 0.05        # density (fraction of vmax) below which nothing is drawn
    colorbar: bool = True            # draw a seconds-of-gaze colour bar


@dataclass
class GazeSamples:
    """Gaze points chosen for the heatmap, in screen pixels, with a weight each."""

    t: np.ndarray                    # seconds since session start
    x: np.ndarray                    # screen pixels
    y: np.ndarray
    weight: np.ndarray               # seconds (weighting="time"/"fixations") or counts
    dropped: dict = field(default_factory=dict)  # reason -> frame count, reported in summary.json


@dataclass
class DensityGrid:
    """Accumulated gaze on a coarse grid covering the screen.

    ``values[r, c]`` is the weight that fell in the cell at rows
    ``r*cell_px``, columns ``c*cell_px``. ``smoothed`` is seconds of gaze
    nearby (see module docstring).
    """

    values: np.ndarray
    smoothed: np.ndarray
    cell_px: int
    screen: Tuple[int, int]          # (width, height)
    t_range: Tuple[float, float]     # session time covered
    total_weight: float


# ------------------------------------------------------------------- samples
def _dwell(t, cap):
    """Seconds until the next logged frame, capped. Last frame gets the median."""
    t = np.asarray(t, float)
    if len(t) == 0:
        return t.copy()
    dt = np.empty_like(t)
    dt[:-1] = np.diff(t)
    dt[-1] = np.nanmedian(dt[:-1]) if len(t) > 1 else cap
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, 0.0)
    return np.minimum(dt, cap)


def select_samples(session, cfg: HeatmapConfig) -> GazeSamples:
    """Pick the frames that go into the heatmap and weight them.

    - Starts from tracked frames (``analysis.valid_gaze`` for logged pixels).
    - ``skip_uncalibrated`` drops frames before the first ``calibrate_center``.
    - ``source="reprojected"`` replaces x/y with ``reproject_to_canvas``.
    - ``weighting="time"`` gives each sample ``min(t[i+1] - t[i], max_dwell_s)``
      seconds, so a 15 fps stretch counts as much as a 30 fps stretch.
    - ``weighting="fixations"`` replaces samples with fixation centroids,
      weighted by fixation duration.
    """
    if cfg.weighting not in ("time", "samples", "fixations"):
        raise ValueError(f"unknown weighting {cfg.weighting!r}")
    if cfg.source not in ("screen", "reprojected"):
        raise ValueError(f"unknown source {cfg.source!r}")

    fr = session["frames"]
    w, h = screen_size(session)
    t_all = fr["t"]
    n = len(t_all)
    dropped = {}

    if cfg.source == "screen":
        x_all, y_all = fr["screen_x"], fr["screen_y"]
        keep = valid_gaze(fr)
    else:
        x_all, y_all = reproject_to_canvas(fr, w, h)
        tracked = (fr["tracking"] == 1) & np.isfinite(fr["yaw"]) & np.isfinite(fr["pitch"])
        keep = tracked & np.isfinite(x_all) & np.isfinite(y_all)
        dropped["off_canvas"] = int(np.sum(tracked & ~keep))
        tracked_n = int(tracked.sum())
    dropped["untracked"] = int(n - (keep.sum() if cfg.source == "screen" else tracked_n))

    if cfg.skip_uncalibrated:
        cal = [e["t"] for e in session["events"] if e.get("event") == CALIBRATE_EVENT]
        before = keep & (t_all < min(cal)) if cal else np.zeros(n, bool)
        dropped["uncalibrated"] = int(before.sum())
        keep = keep & ~before

    dwell = _dwell(t_all, cfg.max_dwell_s)
    t, x, y = t_all[keep], x_all[keep], y_all[keep]

    if cfg.weighting == "time":
        wt = dwell[keep]
    elif cfg.weighting == "samples":
        wt = np.ones(len(t))
    else:
        disp = cfg.fixation_dispersion_px or 0.03 * float(np.hypot(w, h))
        fx = detect_fixations(t, x, y, max_dispersion=disp, min_duration=cfg.min_fixation_s)
        t = np.array([f["start"] for f in fx], float)
        x = np.array([f["x"] for f in fx], float)
        y = np.array([f["y"] for f in fx], float)
        wt = np.array([f["duration"] for f in fx], float)
    return GazeSamples(t=np.asarray(t, float), x=np.asarray(x, float), y=np.asarray(y, float),
                       weight=np.asarray(wt, float), dropped=dropped)


def final_canvas(frames):
    """Last logged (left, right, bottom, top) canvas in degrees, or None."""
    idx = np.flatnonzero(np.isfinite(frames["canvas_left"]) & np.isfinite(frames["canvas_right"])
                         & np.isfinite(frames["canvas_bottom"]) & np.isfinite(frames["canvas_top"]))
    if not len(idx):
        return None
    i = idx[-1]
    return tuple(float(frames[f"canvas_{k}"][i]) for k in ("left", "right", "bottom", "top"))


def reproject_to_canvas(frames, width, height, bounds=None, margin_px=10):
    """Re-map logged yaw/pitch to pixels with one canvas for the whole session.

    The progressive canvas grows during a session, so early ``screen_x/y`` were
    mapped with a smaller box than later ones. Re-mapping every sample with the
    final canvas (``bounds=None``) or a given ``(left, right, bottom, top)`` in
    degrees puts the whole session in one coordinate frame. Uses the same
    formula as ``ProgressiveCanvas.to_screen``. Returns float arrays (x, y);
    frames past the canvas edge are NaN rather than clamped to the border.
    """
    yaw = np.asarray(frames["yaw"], float)
    pitch = np.asarray(frames["pitch"], float)
    if bounds is None:
        bounds = final_canvas(frames)
    if bounds is None:
        nan = np.full(len(yaw), np.nan)
        return nan, nan.copy()
    left, right, bottom, top = bounds
    u = (yaw - left) / (right - left)
    v = (top - pitch) / (top - bottom)
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    x = margin_px + u * (width - 1 - 2 * margin_px)
    y = margin_px + v * (height - 1 - 2 * margin_px)
    return np.where(inside, x, np.nan), np.where(inside, y, np.nan)


# ------------------------------------------------------------------- density
def _cell_and_sigma(width, height, cfg):
    cell = int(cfg.cell_px or max(1, int(max(width, height) // 480)))
    sigma_px = float(cfg.sigma_px or 0.02 * float(np.hypot(width, height)))
    return cell, sigma_px


def accumulate(samples: GazeSamples, width, height, cfg: HeatmapConfig,
               t_range: Optional[Tuple[float, float]] = None, include_end=False) -> DensityGrid:
    """Bin weighted samples into cells and blur them.

    ``t_range`` restricts to samples with ``t_range[0] <= t < t_range[1]``
    (``<=`` at the end when ``include_end``).
    """
    import cv2

    cell, sigma_px = _cell_and_sigma(width, height, cfg)
    gw, gh = -(-width // cell), -(-height // cell)
    values = np.zeros((gh, gw), np.float64)

    ok = np.isfinite(samples.x) & np.isfinite(samples.y) & np.isfinite(samples.weight)
    if t_range is not None:
        lo, hi = t_range
        ok &= samples.t >= lo
        ok &= (samples.t <= hi) if include_end else (samples.t < hi)
    else:
        t_ok = samples.t[np.isfinite(samples.t)]
        t_range = (float(t_ok.min()), float(t_ok.max())) if len(t_ok) else (0.0, 0.0)
    if ok.any():
        xi = np.clip((samples.x[ok] // cell).astype(int), 0, gw - 1)
        yi = np.clip((samples.y[ok] // cell).astype(int), 0, gh - 1)
        np.add.at(values, (yi, xi), samples.weight[ok])

    sigma_c = sigma_px / cell
    blurred = cv2.GaussianBlur(values.astype(np.float32), (0, 0), sigmaX=sigma_c, sigmaY=sigma_c,
                               borderType=cv2.BORDER_CONSTANT)
    # GaussianBlur's kernel sums to 1; rescale so its peak is 1 ("seconds nearby").
    smoothed = blurred.astype(np.float64) * (2 * np.pi * sigma_c ** 2)
    return DensityGrid(values=values, smoothed=smoothed, cell_px=cell, screen=(int(width), int(height)),
                       t_range=(float(t_range[0]), float(t_range[1])), total_weight=float(values.sum()))


def chunk_edges(duration, chunk_s):
    """``[(0, c), (c, 2c), ..., (k*c, duration)]``; the last chunk is cut short."""
    if chunk_s <= 0 or duration <= 0:
        return []
    starts = np.arange(0.0, duration, chunk_s)
    return [(float(a), float(min(a + chunk_s, duration))) for a in starts]


def time_slices(samples: GazeSamples, width, height, cfg: HeatmapConfig,
                duration: Optional[float] = None) -> List[DensityGrid]:
    """Split the session into ``cfg.chunk_s`` chunks counted from session
    start (t = 0) and accumulate each one. All grids share a cell size, so
    chunk k means the same seconds in every session and can be compared."""
    if duration is None:
        duration = float(np.nanmax(samples.t)) if len(samples.t) else 0.0
    edges = chunk_edges(duration, cfg.chunk_s)
    return [accumulate(samples, width, height, cfg, t_range=e, include_end=(k == len(edges) - 1))
            for k, e in enumerate(edges)]


# ----------------------------------------------------------------- rendering
def _cmap(cfg):
    import cv2

    name = "COLORMAP_" + cfg.colormap.upper()
    if not hasattr(cv2, name):
        raise ValueError(f"unknown colormap {cfg.colormap!r}")
    return getattr(cv2, name)


def _fmt_s(v):
    if v <= 0:
        return "0 s"
    return f"{v:.0f} s" if v >= 10 else f"{v:.1f} s" if v >= 1 else f"{v:.2f} s"


def _text(img, s, org, scale, color=(255, 255, 255)):
    import cv2

    th = max(1, int(round(scale * 2)))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _colorbar(img, vmax, cfg, x0, y0, bar_w, bar_h, scale, label="gaze nearby"):
    """Vertical colour bar with labels 0, vmax/2, vmax, drawn into ``img``."""
    import cv2

    ramp = np.linspace(255, 0, bar_h).astype(np.uint8)[:, None].repeat(bar_w, 1)
    img[y0:y0 + bar_h, x0:x0 + bar_w] = cv2.applyColorMap(ramp, _cmap(cfg))
    cv2.rectangle(img, (x0, y0), (x0 + bar_w - 1, y0 + bar_h - 1), (255, 255, 255), 1)
    for frac in (1.0, 0.5, 0.0):
        yy = int(y0 + (1 - frac) * (bar_h - 1))
        _text(img, _fmt_s(vmax * frac), (x0 + bar_w + 6, yy + int(5 * scale * 2)), scale)
    _text(img, label, (x0 - int(20 * scale * 2), y0 - int(10 * scale * 2)), scale)


def render_heatmap(grid: DensityGrid, cfg: HeatmapConfig, background=None,
                   vmax: Optional[float] = None, title: Optional[str] = None,
                   size: Optional[Tuple[int, int]] = None, colorbar: Optional[bool] = None) -> np.ndarray:
    """Colour a density grid over the screen (or a screenshot) as a BGR image.

    ``vmax`` fixes the top of the colour scale (seconds), so several heatmaps
    can share one scale; by default it is the grid's own peak. ``size``
    renders at a different output size than the screen. Adds a colour bar
    labelled in seconds of gaze when ``cfg.colorbar`` is set.
    """
    import cv2

    w, h = size or grid.screen
    if vmax is None:
        vmax = float(grid.smoothed.max())
    # Crop the padded edge cells, then resize to the output.
    sw, sh = grid.screen
    full = cv2.resize(grid.smoothed.astype(np.float32),
                      (grid.smoothed.shape[1] * grid.cell_px, grid.smoothed.shape[0] * grid.cell_px),
                      interpolation=cv2.INTER_LINEAR)[:sh, :sw]
    dens = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    norm = np.clip(dens / vmax, 0, 1) if vmax > 0 else np.zeros_like(dens)

    color = cv2.applyColorMap((norm * 255).astype(np.uint8), _cmap(cfg))
    base = _canvas(w, h, background).astype(np.float32)
    a = np.clip(norm * 1.5, 0, 1) * cfg.alpha
    a[norm < cfg.min_visible] = 0
    img = (base * (1 - a[..., None]) + color * a[..., None]).astype(np.uint8)

    scale = max(0.35, min(w, h) / 1400.0)
    if title:
        _text(img, title, (int(12 * scale * 2), int(30 * scale * 2)), scale)
    if (cfg.colorbar if colorbar is None else colorbar) and vmax > 0:
        bar_h, bar_w = int(h * 0.3), max(8, int(w * 0.012))
        x0 = w - bar_w - int(90 * scale * 2)
        y0 = h - bar_h - int(20 * scale * 2)
        _colorbar(img, vmax, cfg, x0, y0, bar_w, bar_h, scale)
    return img


def timeline_columns(n):
    return max(1, min(n, 4 if n <= 16 else 6))


def render_timeline(grids: Sequence[DensityGrid], cfg: HeatmapConfig, background=None,
                    max_width=1920, aois=None) -> np.ndarray:
    """Small multiples: one heatmap per chunk on a shared colour scale, each
    labelled with its time range, tiled into one image with a colour bar."""
    import cv2

    if not grids:
        raise ValueError("no grids to render")
    sw, sh = grids[0].screen
    cols = timeline_columns(len(grids))
    rows = -(-len(grids) // cols)
    gap = 6
    pw = max(80, (max_width - gap * (cols + 1)) // cols)
    ph = max(45, int(round(pw * sh / sw)))
    vmax = max(float(g.smoothed.max()) for g in grids)
    footer = 60
    W = cols * pw + gap * (cols + 1)
    H = rows * ph + gap * (rows + 1) + footer
    out = np.full((H, W, 3), 20, np.uint8)
    scale = max(0.4, pw / 900.0)

    for k, g in enumerate(grids):
        r, c = divmod(k, cols)
        x0, y0 = gap + c * (pw + gap), gap + r * (ph + gap)
        label = f"{fmt_time(g.t_range[0])}-{fmt_time(g.t_range[1])}"
        label += f"  {g.total_weight:.1f} s" if cfg.weighting != "samples" else f"  {int(g.total_weight)} samples"
        if g.total_weight <= 0:
            label += " (no gaze)"
        panel = render_heatmap(g, cfg, background, vmax=vmax, size=(pw, ph), colorbar=False)
        if aois:
            f = pw / float(sw)
            for a in aois:
                cv2.rectangle(panel, (int(a["x"] * f), int(a["y"] * f)),
                              (int((a["x"] + a["w"]) * f), int((a["y"] + a["h"]) * f)), (255, 255, 255), 1)
        _text(panel, label, (8, int(22 * scale * 1.6)), scale * 0.9)
        out[y0:y0 + ph, x0:x0 + pw] = panel

    # Shared horizontal colour bar in the footer.
    if vmax > 0:
        bw, bh = min(600, W // 2), 16
        bx, by = (W - bw) // 2, H - footer + 14
        ramp = np.linspace(0, 255, bw).astype(np.uint8)[None, :].repeat(bh, 0)
        out[by:by + bh, bx:bx + bw] = cv2.applyColorMap(ramp, _cmap(cfg))
        cv2.rectangle(out, (bx, by), (bx + bw - 1, by + bh - 1), (255, 255, 255), 1)
        _text(out, "0 s", (bx - 45, by + 14), 0.5)
        _text(out, _fmt_s(vmax) + "  seconds of gaze nearby, shared scale", (bx + bw + 8, by + 14), 0.5)
    return out


# --------------------------------------------------------------- numbers out
def _region_label(r, c, rows, cols):
    rn = ROW_NAMES.get(rows, [f"row{i + 1}" for i in range(rows)])[r]
    cn = COL_NAMES.get(cols, [f"col{i + 1}" for i in range(cols)])[c]
    return f"{rn} {cn}"


def heatmap_stats(grid: DensityGrid, regions=(4, 3), top_n=3) -> dict:
    """Numbers for summary.json.

    - ``peak_xy``: screen pixel with the highest smoothed density.
    - ``gaze_seconds``: total weight in the grid.
    - ``regions``: share of gaze in each cell of a ``regions`` (cols, rows)
      grid, labelled like "top left", and ``top_regions``, the ``top_n`` largest.
    - ``spread``: normalised entropy of the smoothed density, 0 = one spot, 1 = even.
    """
    sw, sh = grid.screen
    cols, rows = regions
    out = {
        "t_range": [round(grid.t_range[0], 3), round(grid.t_range[1], 3)],
        "gaze_seconds": round(grid.total_weight, 3),
        "peak_xy": None,
        "peak_seconds_nearby": None,
        "spread": None,
        "regions": [],
        "top_regions": [],
    }
    if grid.total_weight <= 0:
        return out

    r, c = np.unravel_index(int(np.argmax(grid.smoothed)), grid.smoothed.shape)
    out["peak_xy"] = [int(min(sw - 1, (c + 0.5) * grid.cell_px)), int(min(sh - 1, (r + 0.5) * grid.cell_px))]
    out["peak_seconds_nearby"] = round(float(grid.smoothed[r, c]), 3)

    p = grid.smoothed[: -(-sh // grid.cell_px), : -(-sw // grid.cell_px)].ravel()
    p = p[p > 0] / p.sum() if p.sum() > 0 else p
    ncells = grid.smoothed.size
    out["spread"] = round(float(-(p * np.log(p)).sum() / np.log(ncells)), 4) if ncells > 1 and len(p) else 0.0

    gh, gw = grid.values.shape
    cy = (np.arange(gh) + 0.5) * grid.cell_px
    cx = (np.arange(gw) + 0.5) * grid.cell_px
    ri = np.clip((cy / sh * rows).astype(int), 0, rows - 1)
    ci = np.clip((cx / sw * cols).astype(int), 0, cols - 1)
    shares = np.zeros((rows, cols))
    np.add.at(shares, (ri[:, None].repeat(gw, 1), ci[None, :].repeat(gh, 0)), grid.values)
    shares /= grid.total_weight
    for rr in range(rows):
        for cc in range(cols):
            out["regions"].append({
                "name": _region_label(rr, cc, rows, cols),
                "x": int(cc * sw / cols), "y": int(rr * sh / rows),
                "w": int(sw / cols), "h": int(sh / rows),
                "share": round(float(shares[rr, cc]), 4),
            })
    out["top_regions"] = [
        {"name": g["name"], "share": g["share"]}
        for g in sorted(out["regions"], key=lambda g: -g["share"])[:top_n] if g["share"] > 0
    ]
    return out


def save_grid(grid: DensityGrid, path_npz: str) -> None:
    """Save values, smoothed, cell_px, screen and t_range to an .npz file."""
    np.savez_compressed(path_npz, values=grid.values, smoothed=grid.smoothed, cell_px=grid.cell_px,
                        screen=np.array(grid.screen), t_range=np.array(grid.t_range),
                        total_weight=grid.total_weight)


def load_grid(path_npz: str) -> DensityGrid:
    with np.load(path_npz) as d:
        return DensityGrid(values=d["values"], smoothed=d["smoothed"], cell_px=int(d["cell_px"]),
                           screen=tuple(int(v) for v in d["screen"]),
                           t_range=tuple(float(v) for v in d["t_range"]),
                           total_weight=float(d["total_weight"]))


# --------------------------------------------------------------- entry point
def build_session_heatmaps(session, out_dir, cfg: Optional[HeatmapConfig] = None,
                           background=None, aois=None) -> dict:
    """Make every heatmap output for one session.

    Writes into ``out_dir``:
        heatmap.png            whole session, with colour bar
        heatmap_timeline.png   one panel per ``cfg.chunk_s`` chunk (if chunk_s > 0)
        heatmap.npz            raw whole-session grid for notebooks and comparison

    AOI rectangles are drawn on both images when given. Returns the dict that
    ``analyze()`` stores under ``summary["heatmap"]``: config used, dropped
    frame counts, and ``heatmap_stats`` for the whole session and each chunk.
    """
    import cv2

    cfg = cfg or HeatmapConfig()
    os.makedirs(out_dir, exist_ok=True)
    w, h = screen_size(session)
    t_all = session["frames"]["t"]
    duration = float(np.nanmax(t_all)) if len(t_all) and np.isfinite(t_all).any() else 0.0

    samples = select_samples(session, cfg)
    whole = accumulate(samples, w, h, cfg, t_range=(0.0, duration), include_end=True)
    unit = "samples" if cfg.weighting == "samples" else "s of gaze"
    amount = f"{int(whole.total_weight)}" if cfg.weighting == "samples" else f"{whole.total_weight:.1f}"
    img = render_heatmap(whole, cfg, background,
                         title=f"Whole session {fmt_time(0)}-{fmt_time(duration)}, {amount} {unit}")
    if aois:
        draw_aois(img, aois)
    cv2.imwrite(os.path.join(out_dir, "heatmap.png"), img)
    save_grid(whole, os.path.join(out_dir, "heatmap.npz"))

    result = {
        "config": {k: v for k, v in asdict(cfg).items()},
        "dropped_frames": samples.dropped,
        "sigma_px": round(_cell_and_sigma(w, h, cfg)[1], 2),
        "whole": heatmap_stats(whole),
        "chunks": [],
    }
    if cfg.chunk_s > 0 and duration > 0:
        grids = time_slices(samples, w, h, cfg, duration=duration)
        tl = render_timeline(grids, cfg, background, aois=aois)
        cv2.imwrite(os.path.join(out_dir, "heatmap_timeline.png"), tl)
        for g in grids:
            st = heatmap_stats(g)
            st.pop("regions")
            result["chunks"].append(st)
    return result
