**Gaze Gaze: Webcam Eye Tracking with Session Logging and a Self-Calibrating Canvas**

====================================

A 3D eye tracker that works with an ordinary webcam. It builds on Jason Orlosky's prototype
(https://www.youtube.com/@jeoresearch) and adds:

- **Session recording:** every run records a timestamped CSV of gaze, head and screen data.
- **Analysis tools:** summary statistics, fixation detection, a heatmap, a scanpath and areas of interest (AOIs).
- **Gaze animation:** a live marker that floats over your screen while tracking (`--overlay`), and an
  animated replay of any recorded session (`replay_session.py`), shown in a window or saved as an .mp4.
- **Progressive canvas (auto-calibration):** the screen mapping starts small and grows as you look
  around the screen, instead of using a fixed angle range or a calibration grid.
- **Portability:** no hard-coded paths, a choice of camera, the `keyboard` package is optional, and it
  works on both old and new MediaPipe versions.


Install
-----
```bash
pip install -r requirements.txt
```
- Any recent Python 3 works. On MediaPipe 0.10.30 or newer, which is the only option on Python 3.13+, the
  tracker uses the MediaPipe Tasks Face Landmarker and downloads its model (~4 MB) to `models/` on first run.
- On Linux, `pyautogui` also needs tkinter (`sudo apt-get install python3-tk`).


Quick start
-----
1. Run the tracker:
   ```bash
   python MonitorTracking.py               # camera 0
   python MonitorTracking.py --camera 1    # another camera
   python MonitorTracking.py --width 1280 --height 720
   ```
2. Sit normally, **look at the center of your screen and press C**. This locks the eye model and
   starts the canvas.
3. **Slowly look at the four edges and corners of your screen** for about half a second each.
   The canvas grows to match your monitor, and the console prints `[Canvas] expanded ...`.
   Press **B** to freeze it once the cursor reaches all the edges.
4. Press **F7** (or **M** in the video window) to let your gaze drive the mouse. To see your gaze
   without moving the mouse, start the tracker with `--overlay`, which shows a green ring over the screen.
5. Press **Q** to quit. The console prints the session folder and the command to analyze it.
6. Analyze the session:
   ```bash
   python analyze_session.py --latest
   python analyze_session.py sessions/2026-12-03_16-45-02 --background screenshot.png --aois aois.json
   ```
7. Watch it back:
   ```bash
   python replay_session.py --latest                         # play in a window
   python replay_session.py --latest --video replay.mp4      # save a video
   ```


Controls
-----
- c = calibrate: look at the screen center (locks the eye spheres and resets the canvas)
- s = re-center the screen mapping on where you are looking now
- v = reset the canvas to its initial size
- b = freeze or unfreeze canvas growth
- F7 / m = toggle mouse control (disabled by default)
- x = stamp a marker where your gaze hits; also logged as an event
- j/l = orbit yaw left/right, i/k = orbit pitch up/down
- [ / ] = zoom orbit view out/in, r = reset orbit view
- q = quit

If the `keyboard` package isn't installed or usable (it needs root on Linux), keys only work while
one of the tracker's windows is focused. The orbit keys then move one step per press.


Command-line options
-----
| Option | Meaning |
| --- | --- |
| `--camera N` | camera index (default 0) |
| `--list-cameras` | list camera indices that deliver frames, then exit |
| `--camera-backend auto\|dshow\|msmf\|...` | force an OpenCV capture backend (auto tries DirectShow, then MSMF on Windows) |
| `--video FILE` | process a video file instead of a camera |
| `--width W --height H` | request a camera resolution |
| `--sessions-dir DIR` | where sessions are saved (default `Webcam3DTracker/sessions`) |
| `--no-log` | don't record a session |
| `--position-file FILE` | also keep the latest `x,y` in FILE (the original script's output, e.g. for Unity) |
| `--overlay` | show a live gaze ring floating over the screen (see below) |
| `--fixed-canvas` | use the original fixed ±15° × ±5° mapping instead of the progressive canvas |
| `--landmark-backend auto\|solutions\|tasks` | force a MediaPipe API |


How the progressive canvas works
-----
After you press C, gaze angles are measured relative to the point you were looking at. The canvas is
a box in angle space, starting at ±4° horizontally and ±2.5° vertically, that is stretched to fill the
screen. Each frame's calibrated gaze goes into a short window of 9 frames. When the **median** of that
window sits past an edge, that edge moves out to it. Each edge grows independently, because the
webcam is rarely centered on the monitor.

- Brief spikes such as blinks, landmark glitches and quick glances don't move the median, so they
  don't stretch the canvas.
- Gaze far outside any plausible screen (more than 1.5 × the limit) counts as looking away and is ignored.
- Edges stop growing at ±35° and ±25°. **B** freezes the canvas, and **V** starts it over.

The canvas bounds are logged every frame, so you can see how quickly calibration converged.


Animating the gaze
-----
**Live, on the screen itself:** `python MonitorTracking.py --overlay` starts `gaze_overlay.py`, a small
always-on-top ring that follows your gaze over every window. It shows up once you calibrate (C), hides
when tracking is lost, and closes with the tracker. It uses only tkinter. The area around the ring is
transparent on Windows and macOS; on Linux it sits on a small dark square. To run it separately (for
example on a second machine that reads the same file):
```bash
python MonitorTracking.py --position-file gaze_position.txt
python gaze_overlay.py gaze_position.txt --radius 30 --color "#ff3366"
```

**Replay of a recorded session:** `replay_session.py` animates the gaze point with a fading trail over
the screen (or over a screenshot with `--background`). It also shows a ring on the current fixation,
the session time, a progress bar, and events such as calibrations and markers as they happen.
- In a window: Space pauses, Left/Right or A/D seek 5 seconds, and Q/Esc quits.
- `--video out.mp4` saves the replay, and `--speed 2` plays at twice real time.
- `--trail 1.0` sets the trail length in seconds.
- `analyze_session.py --replay` also writes `analysis/replay.mp4`.


Session data
-----
Each run creates `sessions/<date>_<time>/`:

- `metadata.json`: screen size, camera, MediaPipe version and backend, canvas settings, start and end
  time, frame counts.
- `gaze.csv`: one row per camera frame, including frames with no face.
  - `t`: seconds since start. `frame`: frame index.
  - `face`: 1 if a face was found. `tracking`: 1 if calibrated gaze is valid.
  - `yaw`, `pitch`: calibrated gaze angles in degrees (+yaw = right, +pitch = up).
  - `dir_x`, `dir_y`, `dir_z`: smoothed 3D gaze direction. `head_x`, `head_y`, `head_z`: head center.
  - `screen_x`, `screen_y`: mapped screen pixel.
  - `canvas_left`, `canvas_right`, `canvas_bottom`, `canvas_top`: canvas bounds in degrees.
  - `mouse`: 1 if mouse control was on.
- `events.csv`: calibrations, re-centers, canvas resets and freezes, markers and mouse toggles, each
  with a time and frame.


Analysis output
-----
`analyze_session.py` writes to `<session>/analysis/`:

- `summary.json`: duration, fps, face-detection and tracking rates, screen coverage, fixation count and
  mean duration, final canvas.
- `fixations.csv`: fixations found by dispersion-threshold detection (I-DT). The default threshold is 3%
  of the screen diagonal with a 100 ms minimum; change it with `--dispersion` and `--min-fixation`.
  Gaps longer than 75 ms, such as blinks or a lost face, end a fixation.
- `heatmap.png`: where you looked over the whole session, optionally over a screenshot (`--background`).
  Each frame counts for the time it was on screen (so a low frame rate doesn't under-count), frames
  before the first calibration are left out, and the colour bar reads in **seconds of gaze nearby**:
  a spot looked at steadily for 5 s reads 5 s.
- `heatmap_timeline.png`: one heatmap per 30 s of the session, counted from the start (0:00-0:30,
  0:30-1:00, ...; the last one is cut short), all on one colour scale. Panel *k* covers the same seconds
  in every session, so sessions can be compared side by side.
- `heatmap.npz`: the raw heatmap grid, for notebooks (`gazegaze.heatmap.load_grid`).
- `scanpath.png`: numbered fixations, with circle area proportional to duration.
- `summary.json` → `heatmap`: the peak point, total seconds of gaze, the share of gaze in each of 12
  screen regions (4 × 3, e.g. "top left") and the top 3, a 0-1 `spread` score (0 = one spot, 1 = even),
  the same numbers per 30 s chunk, and how many frames were left out and why.
- `replay.mp4`: with `--replay`, an animated replay of the session.
- `aois.csv`: with `--aois`, the fixation count, dwell time and time to first fixation for each area.
  The AOI file is JSON:
  ```json
  [{"name": "header", "x": 0, "y": 0, "w": 1920, "h": 120},
   {"name": "sidebar", "x": 0, "y": 120, "w": 300, "h": 960}]
  ```

Heatmap options:

| Option | Meaning |
| --- | --- |
| `--heatmap-weight time\|samples\|fixations` | what each gaze point counts for (default `time`) |
| `--heatmap-source screen\|reprojected` | logged pixels (default), or yaw/pitch re-mapped with the final canvas so early frames match later ones |
| `--heatmap-sigma PX` | blur radius (default 2% of the screen diagonal) |
| `--heatmap-chunk S` | seconds per timeline panel (default 30; 0 turns the timeline off) |
| `--include-uncalibrated` | keep frames from before the first calibration |

The same functions are available in Python (`gazegaze.analysis.load_session`, `detect_fixations`,
`heatmap_image`, ...) for notebooks.


Tests
-----
```bash
pip install pytest
python -m pytest tests
```
The tests cover the gaze angles, the canvas, logging, fixation detection and the full analysis
pipeline. They don't need a camera or MediaPipe.


Troubleshooting
-----
- If gaze is jittery, increase `filter_length` in `MonitorTracking.py`.
- If the wrong camera opens, use `--camera 1` (or 2, ...). `--list-cameras` shows which indices work.
- **"can't grab frame" / 0 frames saved (Windows):** another app has the webcam. A webcam can only be
  used by one app at a time, so OBS, Teams, Zoom, the Camera app or an earlier tracker run will block
  it. Close the other app. **Recording with OBS:** keep the webcam source in OBS, click
  **Start Virtual Camera**, run `python MonitorTracking.py --list-cameras`, then pass the OBS Virtual
  Camera index, usually the highest one, e.g. `python MonitorTracking.py --overlay --camera 2`. The
  tracker now tries DirectShow before MSMF, retries failed reads, and reopens the camera before giving up.
- If the cursor sticks to an edge, keep looking around the screen so the canvas can grow, or press
  V to start over after moving your chair.
- For better accuracy, use consistent, frontal lighting.
