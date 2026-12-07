import torch

from lightsem.dance.song_only import INPUT_DIM, SongOnlyMotion, evaluate_spline
from lightsem.experiments.motion_study.geometry import rotation_6d_to_matrix


def test_spline_clock_supports_incomplete_native_bins():
    knots = torch.ones(1, 4, 139)
    for count in (1, 9, 10, 11, 12):
        torch.testing.assert_close(evaluate_spline(knots, count), torch.ones(1, count, 139))


def test_song_only_motion_depends_on_song_without_random_state():
    torch.manual_seed(0)
    model = SongOnlyMotion(width=16).eval()
    # Valid neutral 6D rotation bias is also fitted in real training.
    model.motion_center[3:135] = torch.tensor([1., 0, 0, 0, 1., 0]).repeat(22)
    a, b = torch.randn(2, 31, INPUT_DIM).split(1)
    first, latent = model(a, return_latent=True)
    torch.manual_seed(999)
    repeat = model(a)
    changed = model(b)

    assert first.shape == (1, 31, 139)
    assert latent.shape[:2] == (1, 11)
    assert torch.equal(first, repeat)
    assert not torch.equal(first, changed)
    rotation = rotation_6d_to_matrix(first[..., 3:135].reshape(1, 31, 22, 6))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(1,31,22))
