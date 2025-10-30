import numpy as np
import pytest

from inkwell.fusion import (
    OrientationFilter,
    estimate_writing_plane,
    quat_multiply,
    quat_normalize,
    quat_rotate,
    quat_to_matrix,
    run_filter,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_identity_quaternion_rotates_nothing():
    v = np.array([0.3, -0.7, 0.2])
    np.testing.assert_allclose(quat_rotate(IDENTITY, v), v)


def test_quaternion_multiply_matches_matrix_composition(rng):
    a = quat_normalize(rng.normal(size=4))
    b = quat_normalize(rng.normal(size=4))

    np.testing.assert_allclose(
        quat_to_matrix(quat_multiply(a, b)),
        quat_to_matrix(a) @ quat_to_matrix(b),
        atol=1e-9,
    )


def test_rotation_matrices_are_orthonormal(rng):
    r = quat_to_matrix(quat_normalize(rng.normal(size=4)))

    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_normalize_survives_a_zero_quaternion():
    np.testing.assert_allclose(quat_normalize(np.zeros(4)), IDENTITY)


def test_initialisation_levels_the_estimate(rng):
    """Whatever attitude the pen wakes up in, gravity should end up along +z."""
    for _ in range(8):
        direction = quat_normalize(rng.normal(size=3))
        filt = OrientationFilter()
        filt.initialize_from_accel(direction)

        np.testing.assert_allclose(quat_rotate(filt.quaternion, direction), [0, 0, 1], atol=1e-6)


def test_upside_down_initialisation_does_not_blow_up():
    filt = OrientationFilter()
    filt.initialize_from_accel(np.array([0.0, 0.0, -1.0]))

    assert np.all(np.isfinite(filt.quaternion))
    assert np.linalg.norm(filt.quaternion) == pytest.approx(1.0)


def test_gyro_bias_is_learned_while_at_rest(rng):
    """Left uncorrected this is the dominant error: 0.5 deg/s is 30 degrees a minute."""
    bias = np.array([0.4, -0.25, 0.15])
    n, dt = 4000, 1 / 200

    filt = OrientationFilter()
    accel = np.tile([0.0, -0.5, np.sqrt(0.75)], (n, 1)) + rng.normal(0, 0.01, (n, 3))
    gyro = np.tile(bias, (n, 1)) + rng.normal(0, 0.05, (n, 3))
    run_filter(accel, gyro, np.arange(n) * dt, filt)

    assert filt.state.at_rest
    # Converges toward the truth rather than onto it -- the integral gain is
    # deliberately slow so a long stroke cannot train a real rotation into it.
    assert np.dot(filt.state.gyro_bias_dps, bias) > 0
    assert np.linalg.norm(filt.state.gyro_bias_dps) < np.linalg.norm(bias)


def test_attitude_holds_level_despite_gyro_bias(rng):
    """Bias must not walk the attitude away, whatever it does to the bias estimate."""
    n, dt = 4000, 1 / 200
    filt = OrientationFilter()
    accel = np.tile([0.0, -0.5, np.sqrt(0.75)], (n, 1)) + rng.normal(0, 0.01, (n, 3))
    gyro = np.tile([0.4, -0.25, 0.15], (n, 1)) + rng.normal(0, 0.05, (n, 3))
    run_filter(accel, gyro, np.arange(n) * dt, filt)

    recovered = quat_rotate(filt.quaternion, accel[-1])
    np.testing.assert_allclose(recovered, [0, 0, 1], atol=0.05)


def test_hard_acceleration_does_not_tilt_the_estimate():
    """During a fast stroke the accelerometer is not a gravity reference."""
    n, dt = 400, 1 / 200
    filt = OrientationFilter()
    filt.initialize_from_accel(np.array([0.0, 0.0, 1.0]))
    before = filt.quaternion

    # Sustained 2 g sideways, well outside the gate.
    for _ in range(n):
        filt.update(np.array([2.0, 0.0, 1.0]), np.zeros(3), dt)

    np.testing.assert_allclose(filt.quaternion, before, atol=1e-6)


def test_zero_dt_is_ignored():
    filt = OrientationFilter()
    filt.initialize_from_accel(np.array([0.0, 0.0, 1.0]))
    before = filt.quaternion

    filt.update(np.array([0.0, 0.0, 1.0]), np.array([50.0, 0.0, 0.0]), 0.0)

    np.testing.assert_allclose(filt.quaternion, before)


def test_linear_acceleration_removes_gravity():
    filt = OrientationFilter()
    filt.initialize_from_accel(np.array([0.0, 0.0, 1.0]))

    at_rest = filt.linear_acceleration(np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(at_rest, np.zeros(3), atol=1e-6)


def test_plane_estimation_finds_the_surface(rng):
    t = np.linspace(0, 4, 800)
    motion = np.stack([np.sin(6 * t), np.cos(5 * t), np.zeros_like(t)], axis=1)
    motion += rng.normal(0, 0.01, motion.shape)

    normal = estimate_writing_plane(motion)

    assert normal is not None
    assert abs(abs(float(np.dot(normal, [0, 0, 1]))) - 1.0) < 0.01


def test_plane_estimation_refuses_free_space_scribble(rng):
    """Motion in all three axes has no plane, and guessing one shears every letter."""
    assert estimate_writing_plane(rng.normal(0, 1, (600, 3))) is None


def test_plane_estimation_refuses_insufficient_data(rng):
    assert estimate_writing_plane(rng.normal(0, 1, (8, 3))) is None


def test_run_filter_rejects_mismatched_lengths(rng):
    with pytest.raises(ValueError):
        run_filter(rng.normal(size=(10, 3)), rng.normal(size=(9, 3)), np.arange(10) / 200)
