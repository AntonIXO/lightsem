import numpy as np

from lightsem.eval.temporal_integrity import check_matcher, phase_nulls
from scripts.evaluation.audit_temporal_integrity import CORE_WINDOWS, delay_inputs


def test_event_matcher_recovers_lag_with_missing_and_extra_events():
    assert check_matcher()["median_signed_ms"] == 125


def test_phase_rotations_preserve_event_count_per_section():
    edges = np.array([2., 4., 9., 10.])
    observed = np.array([2., 3., 4., 7., 8., 9.5])
    expected, _ = np.histogram(observed, bins=edges)
    for rotated in phase_nulls(observed, edges):
        actual, _ = np.histogram(rotated, bins=edges)
        np.testing.assert_array_equal(actual, expected)
        assert np.all(np.diff(rotated) >= 0)


def test_local_feature_delay_changes_only_tapered_windows_and_replays_15_rows_in_cores():
    time = np.arange(6000) / 30
    features = np.column_stack((time, np.sin(2 * time))).astype(np.float32)
    delayed = delay_inputs(features, time)
    edited_windows = np.zeros(len(time), dtype=bool)
    for start, end in CORE_WINDOWS:
        core = (time >= start) & (time < end)
        edited_windows |= (time > start - 4) & (time < end + 4)
        np.testing.assert_array_equal(delayed[core], features[np.flatnonzero(core) - 15])
    np.testing.assert_array_equal(delayed[~edited_windows], features[~edited_windows])
