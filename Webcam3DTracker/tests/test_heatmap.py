"""Tests for gazegaze.heatmap. They need OpenCV but no camera or MediaPipe."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gazegaze import heatmap as hm  # noqa: E402
from gazegaze.analysis import analyze, load_session  # noqa: E402
from gazegaze.canvas import ProgressiveCanvas  # noqa: E402
from gazegaze.datalog import SessionLogger  # noqa: E402

cv2 = pytest.importorskip("cv2")

SCREEN = (1920, 1080)


def make_session(root, segments, fps=30.0, calibrate_at=0.0, name="s", canvas=(-4.0, 4.0, -2.5, 2.5)):
    """``segments`` is a list of (seconds, x, y); x=None means face lost.
    Yaw/pitch are derived from x/y with ``canvas`` so reprojection can be tested."""
    clock = {"t": 0.0}
    log = SessionLogger(str(root), metadata={"screen_width": SCREEN[0], "screen_height": SCREEN[1]},
                        name=name, clock=lambda: clock["t"])
    left, right, bottom, top = canvas
    calibrated = False
    for dur, x, y in segments:
        for _ in range(int(round(dur * fps))):
            if not calibrated and calibrate_at is not None and clock["t"] >= calibrate_at:
                log.log_event("calibrate_center", {"head": [0, 0, 0]})
                calibrated = True
            if x is None:
                log.log_frame(face=0, tracking=0)
            else:
                u, v = (x - 10) / (SCREEN[0] - 21), (y - 10) / (SCREEN[1] - 21)
                log.log_frame(face=1, tracking=1, yaw=left + u * (right - left), pitch=top - v * (top - bottom),
                              screen_x=x, screen_y=y, canvas_left=left, canvas_right=right,
                              canvas_bottom=bottom, canvas_top=top)
            clock["t"] += 1 / fps
    log.close()
    return log.dir


def test_time_weighting_caps_gaps():
    t = np.array([0.0, 1 / 30, 2 / 30, 0.5, 0.5 + 1 / 30])
    d = hm._dwell(t, 0.075)
    assert d[2] == pytest.approx(0.075)
    assert d[0] == pytest.approx(1 / 30)
    assert d.max() <= 0.075


def test_time_weight_equalises_frame_rates(tmp_path):
    """10 s at 30 fps on the left and 10 s at 15 fps on the right get equal weight."""
    a = make_session(tmp_path, [(10, 400, 500)], fps=30, name="a")
    b = make_session(tmp_path, [(10, 1500, 500)], fps=15, name="b")
    cfg = hm.HeatmapConfig()
    wa = hm.select_samples(load_session(a), cfg).weight.sum()
    wb = hm.select_samples(load_session(b), cfg).weight.sum()
    assert wa == pytest.approx(10, abs=0.1)
    assert wb == pytest.approx(10, abs=0.1)
    cfg_n = hm.HeatmapConfig(weighting="samples")
    assert hm.select_samples(load_session(a), cfg_n).weight.sum() == 2 * hm.select_samples(
        load_session(b), cfg_n).weight.sum()


def test_uncalibrated_samples_dropped_and_counted(tmp_path):
    d = make_session(tmp_path, [(1, 100, 100), (2, 900, 500)], calibrate_at=0.99)
    s = load_session(d)
    smp = hm.select_samples(s, hm.HeatmapConfig())
    assert smp.dropped["uncalibrated"] == 30
    assert np.all(smp.t >= 0.99)
    keep = hm.select_samples(s, hm.HeatmapConfig(skip_uncalibrated=False))
    assert len(keep.t) == 90 and "uncalibrated" not in keep.dropped


def test_reproject_matches_canvas_to_screen():
    c = ProgressiveCanvas(*SCREEN)
    c.bounds.left, c.bounds.right, c.bounds.bottom, c.bounds.top = -12.0, 9.0, -6.0, 7.0
    yaws, pitches = np.array([-11.0, 0.0, 8.5, 20.0]), np.array([6.0, 0.0, -5.5, 0.0])
    frames = {"yaw": yaws, "pitch": pitches, "canvas_left": np.full(4, -12.0), "canvas_right": np.full(4, 9.0),
              "canvas_bottom": np.full(4, -6.0), "canvas_top": np.full(4, 7.0)}
    x, y = hm.reproject_to_canvas(frames, *SCREEN)
    for i in range(3):
        ex, ey = c.to_screen(yaws[i], pitches[i])
        assert abs(x[i] - ex) <= 1 and abs(y[i] - ey) <= 1
    assert np.isnan(x[3])  # past the right edge


def test_reprojected_source_uses_final_canvas(tmp_path):
    d = make_session(tmp_path, [(2, 960, 540)])
    smp = hm.select_samples(load_session(d), hm.HeatmapConfig(source="reprojected"))
    assert np.allclose(smp.x, 960, atol=1) and np.allclose(smp.y, 540, atol=1)


def test_density_peak_at_longest_dwell(tmp_path):
    d = make_session(tmp_path, [(1, 300, 300), (4, 1500, 800), (1, None, None), (1, 300, 300)])
    smp = hm.select_samples(load_session(d), hm.HeatmapConfig())
    g = hm.accumulate(smp, *SCREEN, hm.HeatmapConfig())
    st = hm.heatmap_stats(g)
    assert abs(st["peak_xy"][0] - 1500) <= g.cell_px and abs(st["peak_xy"][1] - 800) <= g.cell_px
    # "Seconds nearby" at a steady 4 s point reads close to 4 s.
    assert st["peak_seconds_nearby"] == pytest.approx(4, rel=0.1)


def test_density_total_equals_tracked_seconds(tmp_path):
    d = make_session(tmp_path, [(3, 500, 500), (1, None, None), (2, 1000, 600)])
    g = hm.accumulate(hm.select_samples(load_session(d), hm.HeatmapConfig()), *SCREEN, hm.HeatmapConfig())
    assert g.total_weight == pytest.approx(5, abs=0.1)


def test_chunk_edges_fixed_length_last_cut_short():
    assert hm.chunk_edges(70, 30) == [(0, 30), (30, 60), (60, 70)]
    assert hm.chunk_edges(60, 30) == [(0, 30), (30, 60)]
    assert hm.chunk_edges(10, 30) == [(0, 10)]
    assert hm.chunk_edges(10, 0) == []


def test_time_slices_partition_the_session(tmp_path):
    d = make_session(tmp_path, [(25, 300, 300), (25, 1500, 300), (20, 900, 900)])
    s = load_session(d)
    cfg = hm.HeatmapConfig()
    smp = hm.select_samples(s, cfg)
    dur = float(np.nanmax(s["frames"]["t"]))
    grids = hm.time_slices(smp, *SCREEN, cfg, duration=dur)
    assert [round(g.t_range[0]) for g in grids] == [0, 30, 60]
    assert grids[-1].t_range[1] == pytest.approx(dur)
    whole = hm.accumulate(smp, *SCREEN, cfg)
    assert sum(g.total_weight for g in grids) == pytest.approx(whole.total_weight)


def test_stats_regions_sum_to_one(tmp_path):
    d = make_session(tmp_path, [(2, 100, 100), (2, 1800, 1000)])
    g = hm.accumulate(hm.select_samples(load_session(d), hm.HeatmapConfig()), *SCREEN, hm.HeatmapConfig())
    st = hm.heatmap_stats(g)
    assert len(st["regions"]) == 12
    assert sum(r["share"] for r in st["regions"]) == pytest.approx(1, abs=1e-3)
    assert {r["name"] for r in st["top_regions"]} == {"top left", "bottom right"}
    assert 0 <= st["spread"] <= 1


def test_spread_is_higher_for_scattered_gaze(tmp_path):
    a = make_session(tmp_path, [(4, 960, 540)], name="a")
    b = make_session(tmp_path, [(1, 200, 200), (1, 1700, 200), (1, 200, 900), (1, 1700, 900)], name="b")
    cfg = hm.HeatmapConfig()
    sa = hm.heatmap_stats(hm.accumulate(hm.select_samples(load_session(a), cfg), *SCREEN, cfg))["spread"]
    sb = hm.heatmap_stats(hm.accumulate(hm.select_samples(load_session(b), cfg), *SCREEN, cfg))["spread"]
    assert sb > sa


def test_grid_roundtrip(tmp_path):
    d = make_session(tmp_path, [(2, 600, 400)])
    g = hm.accumulate(hm.select_samples(load_session(d), hm.HeatmapConfig()), *SCREEN, hm.HeatmapConfig())
    p = str(tmp_path / "g.npz")
    hm.save_grid(g, p)
    g2 = hm.load_grid(p)
    assert np.array_equal(g.values, g2.values) and np.allclose(g.smoothed, g2.smoothed)
    assert (g2.cell_px, g2.screen, g2.t_range) == (g.cell_px, g.screen, g.t_range)


def test_render_sizes_and_timeline_layout(tmp_path):
    d = make_session(tmp_path, [(40, 500, 500)])
    s = load_session(d)
    cfg = hm.HeatmapConfig()
    smp = hm.select_samples(s, cfg)
    img = hm.render_heatmap(hm.accumulate(smp, *SCREEN, cfg), cfg, title="x")
    assert img.shape == (SCREEN[1], SCREEN[0], 3)
    grids = hm.time_slices(smp, *SCREEN, cfg, duration=40)
    assert len(grids) == 2
    tl = hm.render_timeline(grids, cfg, max_width=960)
    assert tl.shape[1] <= 960 and tl.shape[2] == 3


def test_empty_session_does_not_crash(tmp_path):
    d = make_session(tmp_path, [(2, None, None)])
    out = str(tmp_path / "out")
    res = hm.build_session_heatmaps(load_session(d), out)
    assert res["whole"]["gaze_seconds"] == 0 and res["whole"]["peak_xy"] is None
    assert os.path.exists(os.path.join(out, "heatmap.png"))


def test_build_session_heatmaps_writes_outputs(tmp_path):
    d = make_session(tmp_path, [(20, 300, 300), (20, 1500, 800), (5, None, None), (20, 300, 300)])
    aois = tmp_path / "aois.json"
    aois.write_text(json.dumps([{"name": "a", "x": 0, "y": 0, "w": 600, "h": 600}]))
    summary = analyze(d, aoi_path=str(aois))
    out = os.path.join(d, "analysis")
    for name in ("heatmap.png", "heatmap_timeline.png", "heatmap.npz"):
        assert os.path.exists(os.path.join(out, name)), name
    h = summary["heatmap"]
    assert [c["t_range"][0] for c in h["chunks"]] == [0, 30, 60]
    assert h["whole"]["gaze_seconds"] == pytest.approx(60, abs=0.2)
    assert h["config"]["chunk_s"] == 30
    with open(os.path.join(out, "summary.json")) as f:
        assert "heatmap" in json.load(f)


def test_fixation_weighting(tmp_path):
    d = make_session(tmp_path, [(1, 300, 300), (1, 1500, 800)])
    smp = hm.select_samples(load_session(d), hm.HeatmapConfig(weighting="fixations"))
    assert len(smp.t) == 2
    assert smp.weight.sum() == pytest.approx(2, abs=0.15)
