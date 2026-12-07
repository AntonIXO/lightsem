import numpy as np

from lightsem.eval.native_pose_timing import pose_timing


def test_known_timing_across_coordinates_clocks_and_offsets(tmp_path):
    # Piecewise constant velocities with a unique envelope and changing
    # directions, sampled independently at native and observation rates.
    rng = np.random.default_rng(17)
    velocity = rng.uniform(0.1, 3, (64, 8, 1)) * rng.normal(size=(64, 8, 3))
    ends = np.concatenate([np.zeros((1, 8, 3)), np.cumsum(velocity * .5, axis=0)])
    def positions(t, n, index):
        bins = np.minimum((t * 2).astype(int), len(velocity) - 1)
        q = np.zeros((len(t), n, 3))
        q[:, index[:4]] = [[1, 0, 0], [-1, 0, 0], [1, 2, 0], [-1, 2, 0]]
        q[:, index[4:]] = ends[bins] + velocity[bins] * (t - bins / 2)[:, None, None]
        return q
    t = np.arange(961) / 30
    native = positions(t, 22, [1, 2, 16, 17, 20, 21, 18, 19, 4, 5, 7, 8])
    # The observed take starts four seconds after the released audio starts.
    u = np.arange(1441) / 60
    observed = positions(u + 4, 17, [11, 12, 5, 6, 9, 10, 7, 8, 13, 14, 15, 16])
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    observed = 12 * (observed @ rotation) + (u[:, None, None] * [7, 3, 4])
    path = tmp_path / "observed.npz"
    np.savez(path, world_coco17=observed, time60=u)
    result = pose_timing(native, t, path, offset_s=4)
    assert result["complete_bins"] == 48
    assert result["aligned"] > .999999 and result["direction_aligned"] > .999999
    assert result["timing_margin"] > .5 and result["direction_margin"] > .5
    assert pose_timing(native, t, path)["aligned"] < .4
    # Drop entire bins at original times. Later frames must keep their clock.
    observed[300:480] = np.nan
    np.savez(path, world_coco17=observed, time60=u)
    masked = pose_timing(native, t, path, offset_s=4)
    assert masked["aligned"] > .999999 and masked["complete_bins"] == 48
    assert 8 <= masked["regions"]["wrists"]["speed_bins"] < 48
