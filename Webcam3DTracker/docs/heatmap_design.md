# Session gaze heatmap: design (scaffold)

Status: implemented in `gazegaze/heatmap.py`, tested in `tests/test_heatmap.py`, and
called from `analysis.analyze()`.

Decisions from review:
- Default source is the logged pixels; `--heatmap-source reprojected` is opt-in.
- The timeline uses fixed 30 s chunks counted from session start (t = 0), so chunk k
  covers the same seconds in every session. The last chunk is cut short.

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
   timeline: one panel per 30 s chunk, drawn on a shared scale.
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
| `accumulate`, `chunk_edges`, `time_slices` | heatmap.py | bin and blur, whole session or per 30 s chunk |
| `render_heatmap`, `render_timeline` | heatmap.py | images, shared scale, colour bar |
| `heatmap_stats`, `save_grid`, `load_grid` | heatmap.py | numbers for summary and notebooks |
| `build_session_heatmaps` | heatmap.py | single entry point |
| `analyze()` | analysis.py | calls `build_session_heatmaps` instead of `heatmap_image` |
| CLI flags | analyze_session.py | see below |

`analysis.heatmap_image` stays as the simple version for notebooks.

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
- `heatmap_timeline.png`: one panel per 30 s chunk, labelled `0:00-0:30` etc. Up to 16
  chunks are tiled 4 per row, longer sessions 6 per row (a 10-minute session is 20 panels).
- `heatmap.npz`: raw grid for notebooks and comparing sessions.
- `summary.json` gains `"heatmap": {config, dropped, whole: {...}, slices: [...]}`.

## CLI (analyze_session.py)

| Flag | Default | Meaning |
| --- | --- | --- |
| `--heatmap-weight time\|samples\|fixations` | time | what each point counts for |
| `--heatmap-source screen\|reprojected` | screen | logged pixels or re-mapped with final canvas |
| `--heatmap-sigma PX` | 2% of diagonal | blur radius |
| `--heatmap-chunk S` | 30 | seconds per timeline panel, from session start (0 disables) |
| `--include-uncalibrated` | off | keep frames before the first calibration |

## Density units

`DensityGrid.smoothed` is "seconds of gaze nearby": each sample adds its weight times a
Gaussian whose peak is 1 (sigma = 2% of the screen diagonal). A point looked at steadily
for 5 s reads 5 s at its centre, whatever the cell size, so the colour bar means the same
thing on every screen.

## Not in scope

- An animated "heatmap building up" video (the replay video already shows motion).
- Cross-session averages. `heatmap.npz` plus fixed 30 s chunks make this easy to add.
