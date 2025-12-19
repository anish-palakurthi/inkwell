import numpy as np
import pytest

from inkwell.features import (
    RESAMPLE_POINTS,
    character_paths,
    character_trajectory,
    integrate_stroke,
    normalize_path,
    path_features,
    plane_basis,
    remove_slow_drift,
    resample_path,
    rotate_in_plane,
    PenPath,
)


def rest_to_rest_stroke(n=60, duration=0.28, seed=0):
    """A stroke whose velocity vanishes at both ends, as real ones do."""
    t = np.linspace(0, duration, n)
    bell = np.sin(np.pi * t / duration) ** 2
    velocity = np.stack([0.06 * bell * np.cos(3 * t / duration),
                         0.05 * bell * np.sin(5 * t / duration + 0.4)], axis=1)
    position = np.vstack([np.zeros((1, 2)),
                          np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(t)[:, None], axis=0)])
    accel = np.gradient(velocity, t, axis=0)
    return t, position, accel


def test_integration_recovers_the_stroke_shape():
    t, position, accel = rest_to_rest_stroke()
    recovered = integrate_stroke(accel, t)

    a = normalize_path(resample_path(position))
    b = normalize_path(resample_path(recovered))
    assert np.sqrt(((a - b) ** 2).sum(1).mean()) < 0.05


def test_endpoint_anchoring_beats_naive_integration(rng):
    """The whole reason strokes are integrated one at a time."""
    t, position, accel = rest_to_rest_stroke()
    noisy = accel + rng.normal(0, 0.08, accel.shape) + np.array([0.03, -0.02])

    anchored = normalize_path(resample_path(integrate_stroke(noisy, t)))

    velocity = np.vstack([np.zeros((1, 2)),
                          np.cumsum(0.5 * (noisy[1:] + noisy[:-1]) * np.diff(t)[:, None], axis=0)])
    naive = np.vstack([np.zeros((1, 2)),
                       np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * np.diff(t)[:, None], axis=0)])
    naive = normalize_path(resample_path(naive))

    truth = normalize_path(resample_path(position))
    anchored_err = np.sqrt(((truth - anchored) ** 2).sum(1).mean())
    naive_err = np.sqrt(((truth - naive) ** 2).sum(1).mean())

    assert anchored_err < naive_err / 2


def test_constant_acceleration_bias_is_removed_exactly():
    """A rest-to-rest stroke has zero mean acceleration by definition."""
    t, position, accel = rest_to_rest_stroke()
    biased = accel + np.array([0.5, -0.3])

    clean = normalize_path(resample_path(integrate_stroke(accel, t)))
    with_bias = normalize_path(resample_path(integrate_stroke(biased, t)))

    np.testing.assert_allclose(clean, with_bias, atol=0.02)


def test_drift_removal_is_not_in_the_default_path():
    """It measured worse than plain anchoring, so it must stay opt-in.

    Guards against someone reinstating it on the strength of the docstring's
    reasoning without rerunning the numbers underneath it.
    """
    t, _, accel = rest_to_rest_stroke()
    biased = accel + np.array([0.4, -0.2])

    anchored = integrate_stroke(biased, t)
    detrended = integrate_stroke(remove_slow_drift(biased, degree=2), t)

    assert not np.allclose(anchored, detrended)


def test_degree_zero_detrend_is_redundant_with_anchoring():
    """A rest-to-rest stroke has zero mean acceleration, so anchoring covers it."""
    t, _, accel = rest_to_rest_stroke()
    biased = accel + np.array([0.4, -0.2])

    np.testing.assert_allclose(
        integrate_stroke(biased, t),
        integrate_stroke(remove_slow_drift(biased, degree=0), t),
        atol=1e-12,
    )


def test_drift_removal_handles_short_strokes():
    short = np.ones((3, 2))
    np.testing.assert_allclose(remove_slow_drift(short), np.zeros((3, 2)), atol=1e-12)


def test_resample_gives_the_requested_length():
    _, position, _ = rest_to_rest_stroke()
    assert resample_path(position, 31).shape == (31, 2)
    assert resample_path(position).shape == (RESAMPLE_POINTS, 2)


def test_resample_is_invariant_to_writing_speed():
    """Arc-length resampling, not time -- speed varies hugely within a word."""
    t, position, _ = rest_to_rest_stroke()
    # Same path, traversed on a wildly nonuniform schedule.
    idx = np.unique((np.linspace(0, 1, 200) ** 2 * (len(position) - 1)).astype(int))
    np.testing.assert_allclose(
        resample_path(position), resample_path(position[idx]), atol=0.02
    )


def test_resample_survives_a_degenerate_stroke():
    stuck = np.zeros((20, 2))
    assert resample_path(stuck).shape == (RESAMPLE_POINTS, 2)
    assert np.all(np.isfinite(resample_path(stuck)))


def test_normalize_centres_and_scales():
    points = np.array([[2.0, 3.0], [4.0, 7.0], [6.0, 3.0]])
    out = normalize_path(points)

    np.testing.assert_allclose(out.mean(axis=0), [0, 0], atol=1e-12)
    assert np.max(np.abs(out)) == pytest.approx(1.0)


def test_normalize_preserves_aspect_ratio():
    """A tall thin l and a round o differ mostly in aspect."""
    tall = np.stack([np.zeros(20), np.linspace(0, 10, 20)], axis=1)
    out = normalize_path(tall)
    assert np.ptp(out[:, 1]) > 10 * max(np.ptp(out[:, 0]), 1e-9)


def test_path_features_carry_direction():
    """Two paths can overlap in position while running opposite ways."""
    forward = np.stack([np.linspace(0, 1, 20), np.zeros(20)], axis=1)
    backward = forward[::-1]

    f = path_features(forward)
    b = path_features(backward)

    np.testing.assert_allclose(f[:-1, 2], 1.0, atol=1e-9)
    np.testing.assert_allclose(b[:-1, 2], -1.0, atol=1e-9)


def test_plane_basis_is_orthonormal(rng):
    for _ in range(6):
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        e1, e2 = plane_basis(normal)

        assert np.dot(e1, e2) == pytest.approx(0.0, abs=1e-9)
        assert np.linalg.norm(e1) == pytest.approx(1.0)
        assert np.dot(e1, normal) == pytest.approx(0.0, abs=1e-9)


def test_plane_basis_follows_the_reference_direction():
    e1, _ = plane_basis(np.array([0.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0]))
    np.testing.assert_allclose(e1, [np.sqrt(0.5), np.sqrt(0.5), 0], atol=1e-9)


def test_plane_basis_ignores_a_reference_along_the_normal():
    e1, e2 = plane_basis(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 5.0]))
    assert np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))


def test_rotation_in_plane_preserves_orthonormality():
    e1, e2 = plane_basis(np.array([0.0, 0.0, 1.0]))
    r1, r2 = rotate_in_plane(e1, e2, 0.7)

    assert np.dot(r1, r2) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(r1) == pytest.approx(1.0)


def test_character_trajectory_keeps_strokes_apart():
    """An i is a stem and a dot above it, not two shapes at the origin."""
    n = 40
    times = np.arange(2 * n + 20) / 200.0
    accel = np.zeros((2 * n + 20, 3))

    e1, e2 = plane_basis(np.array([0.0, 0.0, 1.0]))
    # Two strokes with a hop between them; the hop carries real acceleration.
    accel[n : n + 20, 1] = np.concatenate([np.full(10, 4.0), np.full(10, -4.0)])

    paths = character_trajectory(accel, times, [(0, n), (n + 20, 2 * n + 20)], e1, e2)

    assert len(paths) == 2
    separation = np.linalg.norm(paths[1].points[0] - paths[0].points[-1])
    assert separation > 1e-4


def test_character_paths_normalizes_strokes_together():
    big = PenPath(points=np.stack([np.linspace(0, 1, 30), np.zeros(30)], axis=1),
                  times=np.arange(30) / 200)
    small = PenPath(points=np.stack([np.linspace(0, 0.05, 30), np.full(30, 2.0)], axis=1),
                    times=np.arange(30) / 200)

    features = character_paths([big, small])

    assert features.shape == (2 * RESAMPLE_POINTS, 4)
    # The small stroke stays small rather than being blown up to full size.
    assert np.ptp(features[RESAMPLE_POINTS:, 0]) < np.ptp(features[:RESAMPLE_POINTS, 0])


def test_character_paths_of_nothing_is_empty():
    assert character_paths([]).shape == (0, 4)
