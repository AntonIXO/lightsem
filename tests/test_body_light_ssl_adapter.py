import numpy as np

from lightsem.experiments.body_light_ssl.adapter import SSLAdapter


def test_bounded_residual_respects_position_speed_and_acceleration_on_dmx_grid():
    # With the earlier velocity limiter even a bounded long step overshot 1°.
    desired = np.zeros((240, 2), dtype=np.float32)
    desired[5:100] = 1.0
    desired[100:] = -1.0
    quantum = np.array([540.0, 270.0]) / 65535
    result = SSLAdapter._bounded_residual(desired, max_speed=20.0, max_accel=40.0,
                                          max_residual_deg=1.0, degrees_per_tick=quantum)
    speed = np.diff(result, axis=0) * 40.0
    accel = np.diff(result, n=2, axis=0) * 40.0 ** 2
    assert np.max(np.abs(result)) <= 1.0
    assert np.max(np.abs(speed)) <= 20.0 + 1e-8
    assert np.max(np.abs(accel)) <= 40.0 + 1e-8
    np.testing.assert_allclose(result / quantum, np.rint(result / quantum))
    np.testing.assert_allclose(result[99], np.floor(1.0 / quantum) * quantum)
    np.testing.assert_allclose(result[-1], -result[99])


def test_bounded_residual_is_causal():
    desired = np.zeros((12, 2), dtype=np.float32)
    first = SSLAdapter._bounded_residual(desired, max_speed=20.0, max_accel=40.0)
    desired[-1] = 1.0
    second = SSLAdapter._bounded_residual(desired, max_speed=20.0, max_accel=40.0)
    np.testing.assert_array_equal(first[:-1], second[:-1])
