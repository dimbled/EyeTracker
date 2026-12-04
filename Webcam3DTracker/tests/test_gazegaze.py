import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gazegaze.analysis import aoi_stats, analyze, detect_fixations, load_session  # noqa: E402
from gazegaze.canvas import FixedCanvas, ProgressiveCanvas  # noqa: E402
from gazegaze.datalog import FRAME_FIELDS, SessionLogger, write_latest_position  # noqa: E402
from gazegaze.geometry import gaze_angles  # noqa: E402


# ---------------------------------------------------------------- geometry
def test_straight_ahead_is_zero():
    assert gaze_angles([0, 0, -1]) == pytest.approx((0.0, 0.0))


def test_angle_signs_match_original_script():
    # Original script: x<0 in camera space -> positive yaw; y<0 (image up) -> positive pitch.
    yaw, pitch = gaze_angles([-np.tan(np.radians(10)), 0, -1])
    assert yaw == pytest.approx(10.0)
    assert pitch == pytest.approx(0.0)
    yaw, pitch = gaze_angles([0, -np.tan(np.radians(5)), -1])
    assert pitch == pytest.approx(5.0)


def test_zero_direction_rejected():
    with pytest.raises(ValueError):
        gaze_angles([0, 0, 0])


# ------------------------------------------------------------------ canvas
def make_canvas(**kw):
    return ProgressiveCanvas(1920, 1080, window=5, **kw)


def test_canvas_starts_at_min_box_and_maps_center():
    c = make_canvas()
    assert c.bounds.as_tuple() == (-4.0, 4.0, -2.5, 2.5)
    assert c.normalize(0, 0) == pytest.approx((0.5, 0.5))
    x, y = c.to_screen(0, 0)
    assert abs(x - 960) <= 1 and abs(y - 540) <= 1


def test_canvas_corners_and_clamping():
    c = make_canvas()
    assert c.to_screen(-100, 100) == (10, 10)       # top-left, clamped to margin
    assert c.to_screen(100, -100) == (1909, 1069)   # bottom-right


def test_canvas_expands_on_sustained_gaze_only():
    c = make_canvas()
    # A single spike (blink / glitch) must not grow the canvas.
    for v in [0, 0, 20, 0, 0, 0]:
        c.update(v, 0)
    assert c.bounds.right == 4.0
    # Sustained gaze past the right edge grows it to the median.
    for _ in range(5):
        c.update(12.0, 0)
    assert c.bounds.right == pytest.approx(12.0)
    assert c.bounds.left == -4.0  # other edges independent
    # Looking back at the old edge now maps inside the screen.
    assert c.normalize(12.0, 0)[0] == pytest.approx(1.0)
    assert c.normalize(4.0, 0)[0] == pytest.approx(0.5)  # canvas is now -4..12 deg


def test_canvas_respects_max_and_rejects_look_away():
    c = make_canvas(max_half_yaw=20, max_half_pitch=10)
    for _ in range(10):
        c.update(25.0, 0)       # beyond max but within reject range -> clamp to max
    assert c.bounds.right == 20.0
    for _ in range(10):
        c.update(0, -80.0)      # looking far away -> ignored
    assert c.bounds.bottom == -2.5


def test_canvas_freeze_and_reset():
    c = make_canvas()
    c.frozen = True
    for _ in range(10):
        c.update(-15, 8)
    assert c.bounds.as_tuple() == (-4.0, 4.0, -2.5, 2.5)
    c.frozen = False
    for _ in range(10):
        c.update(-15, 8)
    assert c.bounds.left == pytest.approx(-15) and c.bounds.top == pytest.approx(8)
    assert c.expansions > 0
    c.reset()
    assert c.bounds.as_tuple() == (-4.0, 4.0, -2.5, 2.5)


def test_canvas_ignores_nan():
    c = make_canvas()
    assert c.update(float("nan"), 0) is False


def test_fixed_canvas_matches_legacy_range():
    c = FixedCanvas(1920, 1080)
    assert c.normalize(15, -5) == (1.0, 1.0)
    assert c.update(40, 40) is False


# ----------------------------------------------------------------- datalog
def write_synthetic_session(root, screen=(1920, 1080)):
    """30 Hz session: fixate (400,300) 0.5 s, saccade, fixate (1500,800) 0.5 s, face lost, fixate again."""
    clock = {"t": 0.0}
    log = SessionLogger(str(root), metadata={"screen_width": screen[0], "screen_height": screen[1]},
                        name="s1", clock=lambda: clock["t"])
    rng = np.random.default_rng(0)

    def frame(x=None, y=None):
        if x is None:
            log.log_frame(face=0, tracking=0)
        else:
            log.log_frame(face=1, tracking=1, yaw=0.0, pitch=0.0,
                          screen_x=int(x + rng.normal(0, 5)), screen_y=int(y + rng.normal(0, 5)),
                          canvas_left=-4.0, canvas_right=4.0, canvas_bottom=-2.5, canvas_top=2.5)
        clock["t"] += 1 / 30

    log.log_event("calibrate_center", {"head": [1, 2, 3]})
    for _ in range(15):
        frame(400, 300)
    for k in range(3):
        frame(400 + 360 * (k + 1), 300 + 160 * (k + 1))
    for _ in range(15):
        frame(1500, 800)
    for _ in range(10):
        frame()
    for _ in range(15):
        frame(1500, 800)
    log.close()
    return log.dir


def test_logger_roundtrip(tmp_path):
    d = write_synthetic_session(tmp_path)
    with open(os.path.join(d, "gaze.csv")) as f:
        assert f.readline().strip().split(",") == FRAME_FIELDS
    s = load_session(d)
    assert s["meta"]["frames"] == 58
    assert s["meta"]["tracked_frames"] == 48
    assert len(s["frames"]["t"]) == 58
    assert np.isnan(s["frames"]["screen_x"][40])          # face lost -> empty cell
    assert s["events"][0]["event"] == "calibrate_center"
    assert json.loads(s["events"][0]["detail"]) == {"head": [1, 2, 3]}


def test_logger_rejects_unknown_fields_and_avoids_overwrite(tmp_path):
    a = SessionLogger(str(tmp_path), name="same")
    b = SessionLogger(str(tmp_path), name="same")
    assert a.dir != b.dir
    with pytest.raises(KeyError):
        a.log_frame(bogus=1)
    a.close()
    b.close()


def test_write_latest_position(tmp_path):
    p = str(tmp_path / "pos.txt")
    assert write_latest_position(p, 12, 34)
    assert open(p).read() == "12,34\n"


# ---------------------------------------------------------------- analysis
def test_idt_fixations_split_by_saccade_and_gap():
    t = np.arange(0, 1.0, 1 / 30)
    x = np.where(t < 0.5, 100.0, 900.0)
    y = np.full_like(t, 200.0)
    fx = detect_fixations(t, x, y, max_dispersion=30, min_duration=0.1)
    assert len(fx) == 2
    assert fx[0]["x"] == pytest.approx(100) and fx[1]["x"] == pytest.approx(900)
    # A gap (lost face) inside a stable gaze splits it.
    t2 = np.concatenate([np.arange(0, 0.3, 1 / 30), np.arange(1.0, 1.3, 1 / 30)])
    fx2 = detect_fixations(t2, np.full_like(t2, 50.0), np.full_like(t2, 50.0), max_dispersion=30)
    assert len(fx2) == 2


def test_idt_too_short_is_not_a_fixation():
    t = np.arange(0, 0.05, 1 / 30)
    assert detect_fixations(t, np.zeros_like(t), np.zeros_like(t), min_duration=0.1) == []


def test_aoi_stats():
    fx = [{"start": 0.0, "duration": 0.2, "x": 10, "y": 10}, {"start": 1.0, "duration": 0.3, "x": 500, "y": 10}]
    stats = aoi_stats(fx, [{"name": "a", "x": 0, "y": 0, "w": 100, "h": 100},
                           {"name": "b", "x": 0, "y": 500, "w": 10, "h": 10}])
    assert stats[0] == {"name": "a", "fixations": 1, "dwell_s": 0.2, "first_fixation_s": 0.0}
    assert stats[1]["fixations"] == 0 and stats[1]["first_fixation_s"] is None


def test_full_analysis_pipeline(tmp_path):
    pytest.importorskip("cv2")
    d = write_synthetic_session(tmp_path)
    aoi = tmp_path / "aois.json"
    aoi.write_text(json.dumps([{"name": "left", "x": 0, "y": 0, "w": 960, "h": 1080}]))
    summary = analyze(d, aoi_path=str(aoi))
    out = os.path.join(d, "analysis")
    for name in ("summary.json", "fixations.csv", "heatmap.png", "scanpath.png", "aois.csv"):
        assert os.path.isfile(os.path.join(out, name)), name
    assert summary["fixations"] == 3
    assert summary["tracking_pct"] == pytest.approx(100 * 48 / 58, abs=0.01)
    assert summary["aois"][0]["fixations"] == 1
    assert summary["final_canvas_deg"] == {"left": -4.0, "right": 4.0, "bottom": -2.5, "top": 2.5}


# ------------------------------------------------------------------ replay
def test_replay_renders_and_writes_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from gazegaze.replay import Replay

    d = write_synthetic_session(tmp_path)
    r = Replay(d, max_width=640, fps=10)
    assert r.size == (640, 360)
    img = r.render(0.3)                        # during the first fixation at (400, 300)
    assert img.shape == (360, 640, 3)
    # Gaze dot (yellow) drawn near the scaled gaze point.
    x, y = int(400 / 3), int(300 / 3)
    patch = img[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3)
    assert ((patch[:, 1] > 200) & (patch[:, 2] > 200) & (patch[:, 0] < 80)).any()
    # During the face-lost gap there is no gaze dot.
    assert not np.array_equal(r.render(1.4), r.render(0.3))
    out = str(tmp_path / "replay.mp4")
    n = r.write_video(out)
    assert n == len(list(r.frames()))
    cap = cv2.VideoCapture(out)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n


def test_overlay_reads_position(tmp_path):
    pytest.importorskip("tkinter")
    from gaze_overlay import read_position

    p = tmp_path / "pos.txt"
    assert read_position(str(p)) is None
    p.write_text("12,34\n")
    assert read_position(str(p)) == (12, 34)
    p.write_text("garbage")
    assert read_position(str(p)) is None


# ------------------------------------------------------------------ camera
class FakeCap:
    def __init__(self, script):
        self.script = list(script)  # True = good frame, False = failed read
        self.released = False

    def isOpened(self):
        return not self.released

    def read(self):
        ok = self.script.pop(0) if self.script else False
        return (True, np.zeros((4, 4, 3), np.uint8)) if ok else (False, None)

    def get(self, prop):
        return 0

    def release(self):
        self.released = True


def test_robust_reader_retries_and_reopens(monkeypatch):
    pytest.importorskip("cv2")
    from gazegaze import camera

    monkeypatch.setattr(camera.time, "sleep", lambda s: None)
    reopened = []

    def fake_open(index, backend="auto", width=0, height=0):
        reopened.append(backend)
        return FakeCap([True]), "dshow"

    monkeypatch.setattr(camera, "open_camera", fake_open)
    r = camera.RobustReader(FakeCap([True, False, False, True] + [False] * 20), 0, "msmf", max_failures=10)
    assert r.read()[0]                 # good
    assert r.read()[0]                 # two failures, then recovers
    assert r.failures == 0 and not reopened
    assert r.read()[0]                 # 10 failures -> reopen -> good frame
    assert reopened == ["auto"] and r.backend == "dshow"


def test_robust_reader_gives_up(monkeypatch):
    pytest.importorskip("cv2")
    from gazegaze import camera

    t = {"now": 0.0}
    monkeypatch.setattr(camera.time, "monotonic", lambda: t["now"])

    def fake_sleep(s):
        t["now"] += 1.0

    monkeypatch.setattr(camera.time, "sleep", fake_sleep)
    monkeypatch.setattr(camera, "open_camera",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("busy")))
    r = camera.RobustReader(FakeCap([]), 0, "dshow", give_up_s=5.0)
    assert r.read() == (False, None)


def test_backend_order(monkeypatch):
    pytest.importorskip("cv2")
    from gazegaze import camera

    monkeypatch.setattr(camera.sys, "platform", "win32")
    assert camera.backend_order() == ["dshow", "msmf", "any"]
    assert camera.backend_order("msmf") == ["msmf"]
    monkeypatch.setattr(camera.sys, "platform", "linux")
    assert camera.backend_order() == ["any"]
