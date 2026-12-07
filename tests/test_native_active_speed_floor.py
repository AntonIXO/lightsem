"""The raw active-speed floor must oppose amplitude collapse."""

import torch

from scripts.motion.train_native_stereo_e2e import active_speed_floor_loss


def _trajectory(scale: float) -> torch.Tensor:
    t = torch.arange(60, dtype=torch.float32)[None, :, None, None] / 30.0
    body = torch.zeros(1, 60, 2, 3)
    body[:, :, 1, 0] = (t[:, :, 0, 0] * scale)
    return body


def test_active_speed_floor_pushes_slow_candidate_up():
    baseline = _trajectory(1.0)
    candidate_scale = torch.tensor(0.5, requires_grad=True)
    candidate = _trajectory(1.0) * candidate_scale
    valid = torch.ones(1, 60, dtype=torch.bool)

    loss = active_speed_floor_loss(candidate, baseline, valid, target_ratio=.9, min_speed_m_s=.05)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(candidate_scale.grad)
    assert candidate_scale.grad < 0, 'The floor must push a slow candidate toward the incumbent speed'


def test_active_speed_floor_ignores_quiet_incumbent_edges():
    baseline = _trajectory(0.0)
    candidate_scale = torch.tensor(0.5, requires_grad=True)
    candidate = _trajectory(1.0) * candidate_scale
    valid = torch.ones(1, 60, dtype=torch.bool)

    loss = active_speed_floor_loss(candidate, baseline, valid, target_ratio=.9, min_speed_m_s=.05)
    loss.backward()

    assert loss.item() == 0.0
    assert candidate_scale.grad.item() == 0.0
