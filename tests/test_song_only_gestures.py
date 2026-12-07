import torch

from lightsem.experiments.motion_study.geometry import matrix_to_rotation_6d
from scripts.motion.train_song_only_gestures import kinetic_terms
from scripts.motion.train_song_only_peaks import peak_loss


def native_track(frames=180):
    native = torch.zeros(1, frames, 139)
    native[..., 2] = .9
    native[..., 3:135] = torch.tensor([1., 0, 0, 0, 1., 0]).repeat(22)
    return native


def rotate_at_joint(native, joint, angle):
    cos, sin = angle.cos(), angle.sin()
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    matrix = torch.stack((cos, zero, sin, zero, one, zero, -sin, zero, cos),-1)
    native[..., 3+joint*6:9+joint*6] = matrix_to_rotation_6d(matrix.reshape(-1,3,3))


def test_root_turn_cannot_satisfy_local_gesture_objective():
    root_only, stationary, gestures = [native_track() for _ in range(3)]
    trajectory = torch.linspace(0, 1.8, 180).sin()
    rotate_at_joint(root_only, 0, trajectory)
    rotate_at_joint(gestures, 18, trajectory)
    for loss in kinetic_terms(root_only, stationary):
        torch.testing.assert_close(loss, torch.zeros(()), atol=1e-8, rtol=0)
    angle, wrist, _ = kinetic_terms(stationary, gestures)
    assert angle > .001 and wrist > .001


def test_peak_loss_detects_single_articulated_joint_spike():
    reference = native_track()
    trajectory = torch.linspace(0, 3.14, 180).sin()
    rotate_at_joint(reference, 18, trajectory)
    candidate = reference.clone()
    trajectory[90] += 1.
    rotate_at_joint(candidate, 18, trajectory)
    candidate.requires_grad_()
    torch.testing.assert_close(peak_loss(reference, reference), torch.zeros(()))
    penalty = peak_loss(candidate, reference)
    penalty.backward()
    assert penalty > 0 and torch.isfinite(candidate.grad).all()
    assert candidate.grad[0, 90, 111:117].abs().sum() > 0
