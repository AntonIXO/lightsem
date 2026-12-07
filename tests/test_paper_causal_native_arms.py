from __future__ import annotations

import numpy as np

from scripts.evaluation.run_dance_feature_causal import (
    BASE92_DIM,
    EXTRA_DIM,
    MUQ_DIM,
    _apply_arm,
)


def test_native_c_support_matched_arms_preserve_shape_and_only_change_declared_groups():
    base = np.arange(20 * BASE92_DIM, dtype=np.float32).reshape(20, BASE92_DIM)
    extra = np.arange(20 * EXTRA_DIM, dtype=np.float32).reshape(20, EXTRA_DIM)
    base_mean = base.mean(axis=0)
    extra_mean = extra.mean(axis=0)
    local_base, local_extra, receipt = _apply_arm(
        base, extra, "local_base92_rhythm_phase",
        base_mean=base_mean, extra_mean=extra_mean, local_seed=9)
    assert local_base.shape == base.shape
    assert local_extra.shape == extra.shape
    np.testing.assert_array_equal(local_extra, extra)
    untouched = np.ones(BASE92_DIM, dtype=bool)
    for index in receipt["changed_groups"]:
        assert index.startswith("base92_")
    # The local intervention is support matched, so it must differ somewhere
    # without changing the declared extra feature family.
    assert np.any(local_base != base)


def test_native_c_local_muq_and_mean_muq_use_explicit_extra_feature_contract():
    base = np.zeros((8, BASE92_DIM), dtype=np.float32)
    extra = np.arange(8 * EXTRA_DIM, dtype=np.float32).reshape(8, EXTRA_DIM)
    mean = extra.mean(axis=0)
    local_base, local_extra, local_receipt = _apply_arm(base, extra, "local_muq", extra_mean=mean, local_seed=3)
    assert local_base.shape == base.shape
    assert local_extra.shape == extra.shape
    np.testing.assert_array_equal(local_extra[:, MUQ_DIM:], extra[:, MUQ_DIM:])
    _, mean_extra, mean_receipt = _apply_arm(base, extra, "mean_muq", extra_mean=mean)
    np.testing.assert_allclose(mean_extra[:, :MUQ_DIM], np.broadcast_to(mean[:MUQ_DIM], (len(mean_extra), MUQ_DIM)))
    assert local_receipt["replacement"] == "support-matched local"
    assert mean_receipt["replacement"] == "checkpoint TRAIN mean"
