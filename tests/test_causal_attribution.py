from __future__ import annotations

import numpy as np

from lightsem.eval.causal_attribution import (
    body_intervention_report,
    decoded_dmx_intervention_report,
    conditional_dependence_screen,
    factorial_effects,
    fans_pns,
    finite_difference_sensitivity_screen,
    interchange_report,
    linear_cka,
    paired_raw_safety_gate,
    support_matched_local_replace,
)


def test_support_matched_replacement_is_deterministic_and_not_self_sampled():
    values = np.arange(30, dtype=float).reshape(10, 3)
    first, meta = support_matched_local_replace(values, channel_indices=[1], window=2, seed=4)
    second, _ = support_matched_local_replace(values, channel_indices=[1], window=2, seed=4)
    np.testing.assert_array_equal(first, second)
    assert meta["self_donor_forbidden"] is True
    assert np.array_equal(first[:, [0, 2]], values[:, [0, 2]])
    assert np.all(first[:, 1] != values[:, 1])


def test_fans_reports_paired_necessity_sufficiency_and_pns():
    result = fans_pns([1, 1, 0, 1], [0, 1, 0, 0], [1, 1, 0, 1])
    assert result["necessity_rate"] == 0.5
    assert result["sufficiency_rate"] == 0.5
    assert result["pns"] == 0.5


def test_factorial_decomposition_is_additive():
    factual = np.array([0., 1.])
    audio = np.array([1., 2.])
    body = np.array([2., 1.])
    both = np.array([4., 4.])
    result = factorial_effects(factual, audio, body, both)
    np.testing.assert_allclose(result["interaction"], [1., 2.])
    np.testing.assert_allclose(result["total"], result["direct"] + result["mediated"] + result["interaction"])


def test_screening_metrics_are_finite_and_explicitly_noncausal():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 3))
    y = x[:, 0] + 0.1 * rng.normal(size=40)
    cka = linear_cka(x, x + 0.01 * rng.normal(size=x.shape))
    dep = conditional_dependence_screen(x, y, condition=x[:, 1])
    fd = finite_difference_sensitivity_screen(x, x + 0.1, x, x + 0.01)
    assert 0.0 <= cka["linear_cka"] <= 1.0
    assert dep["scope"].startswith("linear conditional")
    assert fd["local_gain"] > 0.0


def test_interchange_separates_target_cause_and_off_target_isolation():
    factual = np.zeros((2, 3))
    patched = np.array([[1., 0., 0.], [1., 0., 0.]])
    result = interchange_report(factual, patched, target_mask=np.array([[1, 0, 0], [1, 0, 0]], dtype=bool),
                                off_target_mask=np.array([[0, 1, 1], [0, 1, 1]], dtype=bool))
    assert result["cause"] == 1.0
    assert result["isolate_off_target"] == 1.0


def test_body_report_is_root_relative_and_safety_rejects_jerk_explosion():
    t = np.arange(12, dtype=float)
    factual = np.zeros((12, 3, 3))
    factual[:, :, 1] = 1.0
    candidate = factual.copy()
    candidate[:, 1, 0] = np.sin(t)
    report = body_intervention_report(factual, candidate)
    assert report["root_relative_articulation_rms"] > 0.0
    gate = paired_raw_safety_gate(report["candidate_raw"], report["factual_raw"])
    assert gate["status"] == "failed_safety"


def test_decoded_dmx_reports_angular_degrees_separately_from_rgb_and_brightness():
    factual = {
        "pan": np.zeros((4, 2)), "tilt": np.zeros((4, 2)),
        "dimmer": np.zeros((4, 2)), "rgb": np.zeros((4, 2, 3)),
    }
    candidate = {
        "pan": np.full((4, 2), 5.0), "tilt": np.zeros((4, 2)),
        "dimmer": np.full((4, 2), .5), "rgb": np.ones((4, 2, 3)),
    }
    result = decoded_dmx_intervention_report(factual, candidate)
    assert result["angular_rms_deg"] == 5.0
    assert result["brightness_rms"] == .5
    assert result["rgb_rms"] == 1.0
