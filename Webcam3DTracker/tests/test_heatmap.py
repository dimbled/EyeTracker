"""Tests for gazegaze.heatmap. Skipped until the scaffold is implemented."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gazegaze import heatmap  # noqa: E402,F401

pytestmark = pytest.mark.skip(reason="heatmap scaffold: not implemented yet")


def test_time_weighting_caps_gaps():
    """A 0.3 s face-lost gap adds at most max_dwell_s to the sample before it."""


def test_uncalibrated_samples_dropped_and_counted():
    """Frames before calibrate_center are excluded and reported in samples.dropped."""


def test_reproject_matches_canvas_to_screen():
    """With the final canvas, reprojection equals ProgressiveCanvas.to_screen (within 1 px)."""


def test_density_peak_at_longest_fixation():
    """Synthetic session: the peak cell is at the fixation with the most dwell time."""


def test_density_total_equals_tracked_seconds():
    """With time weighting, total_weight is close to tracked seconds."""


def test_time_slices_partition_the_session():
    """Slice totals sum to the whole-session total, and t_ranges tile the session."""


def test_shared_scale_for_timeline():
    """render_timeline uses one vmax for every panel."""


def test_stats_regions_sum_to_one():
    """heatmap_stats region shares sum to 1 and spread is in [0, 1]."""


def test_grid_roundtrip(tmp_path):
    """save_grid then load_grid returns identical arrays and metadata."""


def test_build_session_heatmaps_writes_outputs(tmp_path):
    """heatmap.png, heatmap_timeline.png, heatmap.npz exist and summary has 'heatmap'."""
