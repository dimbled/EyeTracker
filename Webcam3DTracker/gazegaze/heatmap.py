"""Session gaze heatmaps: where the user looked over a whole tracking session.

SCAFFOLD: interfaces, data types and data flow only. Every function body
raises ``NotImplementedError`` until the design is approved. The existing
``analysis.heatmap_image`` keeps working in the meantime, and ``analyze()``
does not call this module yet. See ``docs/heatmap_design.md``.

Data flow::

    load_session(dir)                       analysis.py (existing)
        |
        v
    select_samples(session, cfg)  -> GazeSamples      which frames count, and how much
        |   (optional) reproject_to_canvas()            fix early samples mapped by a smaller canvas
        v
    accumulate(samples, w, h, cfg) -> DensityGrid       seconds of gaze per cell, smoothed
        |                    \\
        |                     time_slices(samples, ...) -> [DensityGrid]   heatmap per part of the session
        v
    render_heatmap(grid, ...)      -> BGR image         colour, alpha, background, colour bar
    render_timeline(grids, ...)    -> BGR image         small multiples, one panel per slice
    heatmap_stats(grid, ...)       -> dict              peak, spread, top regions (for summary.json)
    save_grid(grid, path)                               raw numbers for notebooks / comparison
        |
        v
    build_session_heatmaps(session, out_dir, cfg, ...)  one entry point, called by analyze()
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Event names written by MonitorTracking.py that reset the gaze mapping.
MAPPING_RESET_EVENTS = ("calibrate_center", "recenter", "canvas_reset")


# ----------------------------------------------------------------- data types
@dataclass
class HeatmapConfig:
    """Every knob for heatmap generation. Defaults are what ``analyze()`` uses."""

    # Which samples count.
    weighting: str = "time"          # "time" (seconds of dwell), "samples" (1 per frame), "fixations"
    max_dwell_s: float = 0.075       # cap per-sample dwell so a gap (blink, lost face) adds no weight
    skip_uncalibrated: bool = True   # drop samples before the first calibrate_center event
    source: str = "screen"           # "screen" (logged pixels) or "reprojected" (yaw/pitch via final canvas)

    # Density grid.
    cell_px: Optional[int] = None    # accumulation cell size; None -> longest side / 480
    sigma_px: Optional[float] = None  # Gaussian blur; None -> screen diagonal * 0.02

    # Time-resolved output.
    time_slices: int = 4             # panels in heatmap_timeline.png; 0 or 1 disables it

    # Rendering.
    colormap: str = "jet"            # any cv2.COLORMAP_* name, lower case
    alpha: float = 0.6               # overlay strength at the peak
    min_visible: float = 0.05        # density (fraction of peak) below which nothing is drawn
    colorbar: bool = True            # draw a seconds-of-gaze colour bar


@dataclass
class GazeSamples:
    """Gaze points chosen for the heatmap, in screen pixels, with a weight each."""

    t: np.ndarray                    # seconds since session start
    x: np.ndarray                    # screen pixels
    y: np.ndarray
    weight: np.ndarray               # seconds (weighting="time") or counts
    dropped: dict = field(default_factory=dict)  # reason -> count, reported in summary.json


@dataclass
class DensityGrid:
    """Accumulated gaze on a coarse grid covering the screen.

    ``values[r, c]`` is the weight (seconds for time weighting) that fell in the
    cell at rows ``r*cell_px``, columns ``c*cell_px`` before smoothing;
    ``smoothed`` is the same after the Gaussian blur.
    """

    values: np.ndarray
    smoothed: np.ndarray
    cell_px: int
    screen: Tuple[int, int]          # (width, height)
    t_range: Tuple[float, float]     # session time covered
    total_weight: float


# ------------------------------------------------------------------- samples
def select_samples(session, cfg: HeatmapConfig) -> GazeSamples:
    """Pick the frames that go into the heatmap and weight them.

    - Starts from ``analysis.valid_gaze`` (tracking and on-screen).
    - ``skip_uncalibrated`` drops frames before the first ``calibrate_center``.
    - ``source="reprojected"`` replaces x/y with ``reproject_to_canvas``.
    - ``weighting="time"`` gives each sample ``min(t[i+1] - t[i], max_dwell_s)``
      seconds, so a 15 fps stretch counts as much as a 30 fps stretch.
    - ``weighting="fixations"`` replaces samples with fixation centroids,
      weighted by fixation duration (uses ``analysis.detect_fixations``).
    """
    raise NotImplementedError


def reproject_to_canvas(frames, width, height, bounds=None, margin_px=10):
    """Re-map logged yaw/pitch to pixels with one canvas for the whole session.

    The progressive canvas grows during a session, so early ``screen_x/y`` were
    mapped with a smaller box than later ones. Re-mapping every sample with the
    final canvas (``bounds=None``) or a given ``(left, right, bottom, top)`` in
    degrees puts the whole session in one coordinate frame. Uses the same
    formula as ``ProgressiveCanvas.to_screen``. Returns float arrays (x, y);
    frames past the canvas edge are NaN rather than clamped to the border.
    """
    raise NotImplementedError


# ------------------------------------------------------------------- density
def accumulate(samples: GazeSamples, width, height, cfg: HeatmapConfig,
               t_range: Optional[Tuple[float, float]] = None) -> DensityGrid:
    """Bin weighted samples into cells and blur them.

    ``t_range`` restricts to samples with ``t_range[0] <= t < t_range[1]``.
    """
    raise NotImplementedError


def time_slices(samples: GazeSamples, width, height, cfg: HeatmapConfig) -> List[DensityGrid]:
    """Split the session into ``cfg.time_slices`` equal-length parts and
    accumulate each one. All grids share a cell size so they can be compared."""
    raise NotImplementedError


# ----------------------------------------------------------------- rendering
def render_heatmap(grid: DensityGrid, cfg: HeatmapConfig, background=None,
                   vmax: Optional[float] = None, title: Optional[str] = None) -> np.ndarray:
    """Colour a density grid over the screen (or a screenshot) as a BGR image.

    ``vmax`` fixes the top of the colour scale (seconds), so several heatmaps
    can share one scale; by default it is the grid's own peak. Adds a colour
    bar labelled in seconds of gaze when ``cfg.colorbar`` is set.
    """
    raise NotImplementedError


def render_timeline(grids: Sequence[DensityGrid], cfg: HeatmapConfig, background=None,
                    max_width=1920) -> np.ndarray:
    """Small multiples: one heatmap per time slice on a shared colour scale,
    each labelled with its time range, tiled into one image."""
    raise NotImplementedError


# --------------------------------------------------------------- numbers out
def heatmap_stats(grid: DensityGrid, regions=(4, 3), top_n=3) -> dict:
    """Numbers for summary.json.

    - ``peak_xy``: screen pixel with the highest smoothed density.
    - ``gaze_seconds``: total weight in the grid.
    - ``regions``: share of gaze in each cell of a ``regions`` grid
      (default 4 x 3, e.g. "top-left"), and the ``top_n`` largest.
    - ``spread``: normalised entropy of the density, 0 = one spot, 1 = even.
    """
    raise NotImplementedError


def save_grid(grid: DensityGrid, path_npz: str) -> None:
    """Save values, smoothed, cell_px, screen and t_range to an .npz file."""
    raise NotImplementedError


def load_grid(path_npz: str) -> DensityGrid:
    raise NotImplementedError


# --------------------------------------------------------------- entry point
def build_session_heatmaps(session, out_dir, cfg: Optional[HeatmapConfig] = None,
                           background=None, aois=None) -> dict:
    """Make every heatmap output for one session.

    Writes into ``out_dir``:
        heatmap.png            whole session, with colour bar (replaces the current one)
        heatmap_timeline.png   one panel per time slice (if cfg.time_slices > 1)
        heatmap.npz            raw grid for notebooks and cross-session comparison

    AOI rectangles are drawn on both images when given. Returns the dict that
    ``analyze()`` stores under ``summary["heatmap"]``: config used, dropped
    sample counts, and ``heatmap_stats`` for the whole session and each slice.
    """
    raise NotImplementedError
