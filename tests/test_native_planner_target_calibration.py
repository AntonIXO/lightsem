"""Parity of the held-out evaluator with the actual, padded native planner objective."""
import numpy as np
import pytest
import torch

from lightsem.experiments.native_dynamics.kinematics import coarse_targets
from lightsem.experiments.native_dynamics.model import Planner, planner_loss


PADDED = 1024
COMPONENTS = {'quantile_huber': 'planner_quantile', 'low_bce': 'planner_low',
              'duration_ce': 'planner_duration', 'recurrence_mse': 'planner_recurrence'}


@pytest.fixture(scope='module')
def planner_case():
    # Includes bins 340 and 341: sample 21 of the actual float32 1024-bin
    # recurrence grid floors to 340, whereas a float64 linspace floors to 341.
    rng = np.random.default_rng(42)
    n = 5207
    steps = np.arange(n) // 75
    phase = np.clip((np.arange(n) % 75 - 15) / 32., 0., 1.)[:, None, None]
    poses = rng.normal(0, .45, (steps[-1] + 2, 13, 2))
    pose = (1. - phase) * poses[steps] + phase * poses[steps + 1]
    mask = np.ones((n, 13), dtype=bool)
    mask[340:420, 4:7] = False
    mask[920:1010] = False
    mask[1810:1931, 7:10] = False
    labels = coarse_targets(pose.astype('float32'), mask)
    for axis in range(3):
        support = labels['plan_valid'][..., axis]
        assert support.any() and not support.all()
    assert labels['pose_context_valid'][[340, 341]].all()
    real_n = len(labels['time'])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        planner = Planner(dimension=8, width=16, heads=2).eval()
        audio = torch.randn(1, PADDED, 8)
        valid = torch.arange(PADDED)[None] < real_n
        output = planner(audio, valid)
    return labels, {k: output[k] for k in ('raw', 'packed', 'embedding')}


def torch_objective(labels, plan, bins=PADDED):
    def padded(key):
        value = torch.from_numpy(labels[key])
        result = torch.zeros((1, bins, *value.shape[1:]), dtype=value.dtype)
        result[0, :len(value)] = value
        return result
    p = {key: value[:, :bins] for key, value in plan.items()}
    return planner_loss(p, padded('plan'), padded('plan_valid'), padded('pose_context'),
                        padded('pose_context_valid'))


def test_loss_matches_real_1024_bin_planner_with_poisoned_or_absent_padding(planner_case):
    from lightsem.eval.planner_target_calibration import score_record

    labels, plan = planner_case
    n = len(labels['time'])
    total, parts = torch_objective(labels, plan)
    recurrence_grid = torch.linspace(0, PADDED-1, 64, dtype=torch.float32).long()
    assert recurrence_grid[21].item() == 340 and recurrence_grid[-1].item() == 1023
    # The fixture discriminates an evaluator that incorrectly samples 64 points
    # over the real sequence instead of keeping only valid pairs in the padded grid.
    _, wrong_clock = torch_objective(labels, plan, bins=n)
    assert abs((parts['planner_recurrence'] - wrong_clock['planner_recurrence']).item()) > 1e-3
    unpadded = {key: value[0, :n].numpy().copy() for key, value in plan.items()}
    poisoned = {key: value.numpy().copy() for key, value in plan.items()}
    for value in poisoned.values():
        value[:, n:] = np.nan
    result = score_record(labels, {'unpadded': unpadded, 'poisoned': poisoned}, padded_bins=PADDED)
    for name in ('unpadded', 'poisoned'):
        role = result['roles'][name]
        for metric, torch_name in COMPONENTS.items():
            assert role['components'][metric] == pytest.approx(parts[torch_name].item(), rel=1e-5, abs=3e-7)
        assert role['loss'] == pytest.approx(total.item(), rel=1e-5, abs=3e-7)


@pytest.mark.parametrize('unobserved', ['duration_ce', 'recurrence_mse'])
def test_missing_component_does_not_gain_a_zero_loss_or_hide_observed_errors(planner_case, unobserved):
    from lightsem.eval.planner_target_calibration import score_record

    original, plan = planner_case
    labels = {key: value.copy() for key, value in original.items()}
    if unobserved == 'duration_ce':
        labels['plan_valid'][:, :, 2] = False
    else:
        # Individual observed pose bins remain, but only one eligible sampled
        # pose is present, so there is no supported pair at the required lag.
        labels['pose_context_valid'][:] = False
        labels['pose_context_valid'][16] = True
    role_pred = {key: value[0, :len(labels['time'])].numpy() for key, value in plan.items()}
    role = score_record(labels, {'candidate': role_pred}, padded_bins=PADDED)['roles']['candidate']
    _, parts = torch_objective(labels, plan)
    assert role['loss'] is None and role['components'][unobserved] is None
    for metric, torch_name in COMPONENTS.items():
        if metric != unobserved:
            assert role['components'][metric] == pytest.approx(parts[torch_name].item(), rel=1e-5, abs=3e-7)
