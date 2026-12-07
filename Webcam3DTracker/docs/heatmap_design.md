# Session gaze heatmap: design (scaffold)

Status: scaffold for review. Interfaces are in `gazegaze/heatmap.py`; bodies raise
`NotImplementedError`. Test skeletons are in `tests/test_heatmap.py` (skipped).
Nothing in the current pipeline changes until this is approved.

## Goal

`analyze_session.py` should produce a heatmap of where the user looked throughout the
session, that is accurate enough to trust and can be compared across time and sessions.

## What exists today, and what's wrong with it

`analysis.heatmap_image` already writes `heatmap.png`, but:

1. **Every frame counts the same.** Webcam frame rate drops when the CPU is busy, so a
   slow stretch is under-counted. The new heatmap weights each sample by its dwell time
   (seconds), capped so a blink or lost face adds nothing.
2. **The canvas grows during the session.** Early `screen_x/y` were mapped with a smaller
   canvas, so early gaze is stretched toward the edges. Option `source="reprojected"`
   re-maps the logged yaw/pitch with the final canvas, putting the whole session in one
   coordinate frame.
3. **Frames before calibration** (before the first C press) are noise. They are dropped by
   default and the count is reported.
4. **No scale.** The image is normalised to its own peak with no legend, so you cannot tell
   two seconds from two minutes. The new one has a colour bar in seconds of gaze.
5. **One picture for the whole session.** "Throughout the session" is answered by a
   timeline: the session split into N equal parts (default 4), drawn on a shared scale.
6. **No numbers.** `summary.json` gets a `heatmap` block: peak point, total gaze seconds,
   share of gaze per screen region (4 x 3), and a 0-1 spread score.

## Modules

| Piece | Where | Role |
| --- | --- | --- |
| `HeatmapConfig` | heatmap.py | all settings, defaults used by `analyze()` |
| `GazeSamples` | heatmap.py | chosen points + weights + drop counts |
| `DensityGrid` | heatmap.py | raw and smoothed seconds-per-cell, cell size, time range |
| `select_samples` | heatmap.py | valid frames, calibration filter, weighting |
| `reproject_to_canvas` | heatmap.py | yaw/pitch to pixels with one canvas |
| `accumulate`, `time_slices` | heatmap.py | bin and blur, whole session or per slice |
| `render_heatmap`, `render_timeline` | heatmap.py | images, shared scale, colour bar |
| `heatmap_stats`, `save_grid`, `load_grid` | heatmap.py | numbers for summary and notebooks |
| `build_session_heatmaps` | heatmap.py | single entry point |
| `analyze()` | analysis.py | calls `build_session_heatmaps` instead of `heatmap_image` |
| CLI flags | analyze_session.py | see below |

`analysis.heatmap_image` stays as a thin wrapper so notebooks and `replay.py` keep working.

## Data flow

```
gaze.csv + events.csv
  -> load_session                      (existing)
  -> select_samples  [-> reproject_to_canvas]
  -> accumulate          -> render_heatmap   -> heatmap.png
  -> time_slices         -> render_timeline  -> heatmap_timeline.png
  -> save_grid                               -> heatmap.npz
  -> heatmap_stats                           -> summary.json["heatmap"]
```

## Outputs (in `SESSION/analysis/`)

- `heatmap.png`: whole session, colour bar, optional screenshot and AOIs (replaces current).
- `heatmap_timeline.png`: one panel per time slice, labelled `0:00-1:15` etc.
- `heatmap.npz`: raw grid for notebooks and comparing sessions.
- `summary.json` gains `"heatmap": {config, dropped, whole: {...}, slices: [...]}`.

## CLI (analyze_session.py)

| Flag | Default | Meaning |
| --- | --- | --- |
| `--heatmap-weight time\|samples\|fixations` | time | what each point counts for |
| `--heatmap-source screen\|reprojected` | screen | logged pixels or re-mapped with final canvas |
| `--heatmap-sigma PX` | 2% of diagonal | blur radius |
| `--heatmap-slices N` | 4 | timeline panels (0 disables) |
| `--include-uncalibrated` | off | keep frames before the first calibration |

## Open questions for review

1. Default `source`: keep `screen` (matches what the cursor did live) or switch to
   `reprojected` (more consistent across the session)? I lean to `screen` by default, with
   reprojected as an option, until we've compared them on real sessions.
2. Timeline slicing: equal time parts (proposed), or split at calibration/recenter events?
3. Is an animated "heatmap building up" video wanted? It's left out of this scaffold; the
   replay video already shows motion over time.
4. Cross-session aggregate (e.g. average heatmap of several users on the same screen)?
   `heatmap.npz` makes this easy to add later; not in this scope.
