# Gaze Gaze: webcam eye tracking

Gaze Gaze tracks where you are looking on your screen using an ordinary webcam. It models your face
and eyes in 3D, measures the gaze angle, maps it to a point on the screen, and calibrates itself by
growing a "canvas" as you look around the monitor. Every run is recorded, and a separate script turns
a recording into heatmaps, fixations, a scanpath and summary statistics.

The project lives in [`Webcam3DTracker/`](Webcam3DTracker/). This page covers setup and the everyday
workflow; [`Webcam3DTracker/readme.md`](Webcam3DTracker/readme.md) has the full reference (every
option, the CSV columns, and how the canvas works).

## Repository layout

| Path | What it is |
| --- | --- |
| `Webcam3DTracker/MonitorTracking.py` | The tracker. Opens the webcam, shows the debug windows, records a session. |
| `Webcam3DTracker/analyze_session.py` | Analyzes a recorded session (heatmaps, fixations, `summary.json`). |
| `Webcam3DTracker/replay_session.py` | Animated replay of a session, in a window or as an .mp4. |
| `Webcam3DTracker/gaze_overlay.py` | Live gaze ring drawn over the screen (started by `--overlay`). |
| `Webcam3DTracker/gazegaze/` | The library: camera, landmarks, canvas, logging, analysis, heatmap, replay. |
| `Webcam3DTracker/tests/` | Unit tests (no camera needed). |
| Everything else | Jason Orlosky's original pupil trackers this project builds on (see [the end of this page](#original-pupil-tracker)). |

## Setup

You need Python 3 (tested on 3.13), a webcam, and a desktop session (the tracker opens
windows and reads the screen size).

```bash
git clone https://github.com/dimbled/EyeTracker.git
cd EyeTracker/Webcam3DTracker

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

This installs `opencv-python`, `numpy`, `mediapipe`, `scipy` and `pyautogui`.

- **Linux:** `pyautogui` also needs tkinter: `sudo apt-get install python3-tk`.
- **Optional:** `pip install keyboard` adds a global F7 hotkey and held-key orbit controls. Without it
  (or on Linux without root), keys work while a tracker window is focused, which is fine.
- **First run:** on MediaPipe 0.10.30 or newer the tracker downloads its face model (about 4 MB) into
  `Webcam3DTracker/models/`, so the first start needs internet access.

All commands below are run from inside `Webcam3DTracker/`.

## 1. Track your gaze

```bash
python MonitorTracking.py                  # default camera (index 0)
python MonitorTracking.py --overlay        # also show a green gaze ring over your screen
python MonitorTracking.py --list-cameras   # find the right camera index
python MonitorTracking.py --camera 1       # use another camera
```

Then calibrate:

1. Sit normally, **look at the center of your screen and press `C`**. This locks the 3D eye model
   and starts the canvas.
2. **Slowly look at the edges and corners of the screen**, about half a second each. The console
   prints `[Canvas] expanded ...` as the mapping grows to fit your monitor.
3. Press **`B`** to freeze the canvas once the gaze point reaches every edge. Press **`V`** to start
   the canvas over (for example after moving your chair).
4. Look at whatever you want to study. Press **`X`** to drop a marker where you are looking, which is
   logged as an event.
5. Press **`Q`** to quit. The console prints the session folder and the command to analyze it.

Main keys (press them with a tracker window focused):

| Key | Action |
| --- | --- |
| `C` | Calibrate: look at the screen center |
| `S` | Re-center the mapping on where you are looking now |
| `V` | Reset the canvas to its initial size |
| `B` | Freeze or unfreeze canvas growth |
| `M` (or `F7`) | Toggle mouse control by gaze (off by default) |
| `X` | Stamp a marker at your gaze point |
| `J` `L` `I` `K`, `[` `]`, `R` | Orbit, zoom and reset the 3D debug view |
| `Q` | Quit and save the session |

Other useful options: `--width 1280 --height 720` (camera resolution), `--video FILE` (process a
recorded video instead of a camera), `--no-log` (don't record), `--fixed-canvas` (fixed mapping
instead of the self-calibrating canvas). Run `python MonitorTracking.py --help` for the full list.

Each run is saved to `Webcam3DTracker/sessions/<date>_<time>/` with `metadata.json`, `gaze.csv` (one
row per camera frame) and `events.csv` (calibrations, markers, canvas changes).

## 2. Analyze a session

```bash
python analyze_session.py --latest                              # most recent session
python analyze_session.py sessions/2026-12-03_16-45-02          # a specific session
python analyze_session.py --latest --background screenshot.png  # draw over a screenshot of what you looked at
python analyze_session.py --latest --replay                     # also render replay.mp4
```

Results go to `<session>/analysis/`:

| File | Contents |
| --- | --- |
| `summary.json` | Duration, fps, face and tracking rates, screen coverage, fixation stats, final canvas, and heatmap stats (peak, share of gaze per screen region, spread score, per-30 s numbers) |
| `heatmap.png` | Where you looked over the whole session, in seconds of gaze |
| `heatmap_timeline.png` | One heatmap per 30 s of the session, on a shared colour scale |
| `heatmap.npz` | The raw heatmap grid, for notebooks |
| `fixations.csv` | Detected fixations |
| `scanpath.png` | Numbered fixations, sized by duration |
| `aois.csv` | Per-area stats, when you pass `--aois areas.json` |
| `replay.mp4` | Animated replay, when you pass `--replay` |

Common tweaks: `--heatmap-chunk 10` for 10 s timeline panels (`0` turns the timeline off),
`--heatmap-sigma PX` for the blur radius, `--dispersion` and `--min-fixation` for fixation detection.
See `python analyze_session.py --help` and the
[analysis section of the detailed readme](Webcam3DTracker/readme.md#analysis-output).

## 3. Replay a session

```bash
python replay_session.py --latest                          # play in a window
python replay_session.py --latest --video replay.mp4       # save an .mp4
python replay_session.py --latest --speed 2 --trail 1.0    # faster, longer trail
```

In the window, Space pauses, Left/Right (or A/D) seek 5 seconds, and Q or Esc quits.

## Running the tests

```bash
pip install pytest
python -m pytest tests
```

The tests cover gaze geometry, the canvas, session logging, fixation detection, the heatmap and the
full analysis pipeline. They don't need a camera.

## Troubleshooting

- **Wrong camera, or "can't grab frame":** run `python MonitorTracking.py --list-cameras` and pass the
  right `--camera N`. Only one app can use a webcam at a time, so close OBS, Teams, Zoom or the Camera
  app. To record with OBS, use **Start Virtual Camera** in OBS and pass its index (usually the highest).
- **Gaze point stuck at an edge:** keep looking around so the canvas can grow, or press `V` to reset it.
- **Jittery gaze:** use even, frontal lighting; you can also raise `filter_length` in
  `MonitorTracking.py`.
- **`No sessions found`** from `--latest`: record a session first, or pass the session folder directly.

More in the [detailed readme](Webcam3DTracker/readme.md#troubleshooting).

## Original pupil tracker

Gaze Gaze builds on Jason Orlosky's open-source 3D eye tracker. The scripts in the repository root and
the other folders (`3DTracker/`, `FrontCameraTracker/`, `HeadTracker/`, `MobileEyeTrackerPi/`,
`VREyeTracker/`) are his original tools for IR eye cameras, and are documented below as he wrote them.

This repository is an open-source 3D eye tracking algorithm written in Python. Currently, it is an updated version of the pupil tracker from https://github.com/YutaItoh/3D-Eye-Tracker/blob/master/main/pupilFitter.h that has been optimized, simplified, and improved upon. 

To use the script, run "python .\OrloskyPupilDetector.py" from your shell. If the hardcoded file path in the select_video() function does not find a video at the specified path, it will open a browse window that allows you to select a video. The process_video() function handles the majority of the processing and can be easily modified to work with a camera capture or image. It returns a rotated_rect that represents the pupil ellipse. A lite version is also included that is more efficient, but less robust. Be sure to have an adequate light source for the lite version. 

A test video (eye_test.mp4) is included in the root directory for testing. Algorithm details are explained here: https://www.youtube.com/watch?v=bL92JUBG8xw

When running the script on this test video, your results should look like this: https://youtu.be/B06cUMplDHw.  

If you need an eye camera with custome LEDs, I have instructions for building your own IR camera for under $100 here: https://www.youtube.com/watch?v=8lZqCMRMtC8
Alternatively, there is a small $17 IR camera that works well with some modification: https://amzn.to/41x8p2W

To help support this software and other open-source projects, please consider subscribing to my YouTube channel: https://www.youtube.com/@jeoresearch, or joining for $1 per month: https://www.youtube.com/@jeoresearch/join. 

Other useful tools/supplies 
- GC0308 Camera (~$20): https://amzn.to/41x8p2W (price may vary)
- LEDs for Spinel ($8): https://amzn.to/41rEwAS
- USB Extension cable x2 ($8): https://amzn.to/4knyf1N (for extending GC0308 cable)

As an Amazon Associate, I earn from qualifying purchases at no extra cost to you.  

Requirements:
- A Python environment

Packages
- numpy ****There is a known issue with numpy 2.0.0. Downgrading to 1.26.0 or another version can solve this issue.
- opencv

Assumptions
- Works best with 640x480 videos. Images will be cropped to size equally horizontally/vertically if aspect ratio is not 4:3.
- The image must be that of the entire eye. Dark regions in the corners of the image (e.g. VR display lens borders) should be cropped. 
