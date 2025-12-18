"""Turn stroke-segmented inertial data into normalized 2D pen paths.

This is where the drift problem gets confronted. Double-integrating an
accelerometer is hopeless over any real duration -- bias integrates to a
quadratic and the reconstructed position is metres off within seconds. What
makes it tractable is that handwriting hands you a boundary condition for free:
the tip is momentarily at rest when it touches down and again when it lifts.

So integration never runs longer than one stroke, and each stroke is corrected
to land on its known endpoint velocity of zero. The residual drift over 100-300
milliseconds is small enough that the recovered shape is recognisable, which is
all the decoder needs -- it matches on normalized shape, not on millimetres.

Heading is unobservable on this hardware. With no magnetometer there is nothing
to say which way is "along the line of text", so the writing direction is taken
from the dominant axis of motion across a word. That is a real assumption and it
fails for a single isolated character, which is why the decoder prefers to work
on whole words.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Resampled points per stroke. Enough to keep the shape of a cursive letter,
#: small enough that the quadratic DTW cost stays cheap at interactive rates.
RESAMPLE_POINTS = 48

#: A stroke shorter than this in samples cannot be reconstructed usefully.
MIN_STROKE_SAMPLES = 6

#: Default polynomial order for :func:`remove_slow_drift`, which is **off** in
#: the default reconstruction path. See that function for why.
DRIFT_POLY_DEGREE = 2


@dataclass(frozen=True)
class PenPath:
    """A reconstructed stroke in writing-plane coordinates.

    ``points`` is (n, 2) in metres before normalization and in arbitrary units
    after. ``times`` is the matching host timestamps.
    """

    points: np.ndarray
    times: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if self.times.size > 1 else 0.0

    @property
    def arc_length(self) -> float:
        if self.points.shape[0] < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))


def plane_basis(normal: np.ndarray, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes for a plane with the given normal.

    When ``reference`` is supplied -- typically the dominant motion direction
    across a word -- the first axis is aligned with its in-plane component, so
    the recovered path comes out the right way up. Without it the choice of
    axes is arbitrary but still consistent, and the caller has to fix the
    rotation some other way.
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)

    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        e1 = ref - np.dot(ref, n) * n
        if np.linalg.norm(e1) < 1e-9:
            e1 = None
        else:
            e1 = e1 / np.linalg.norm(e1)
    else:
        e1 = None

    if e1 is None:
        # Any vector not parallel to the normal will do to get started.
        seed = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(seed, n)) > 0.9:
            seed = np.array([0.0, 1.0, 0.0])
        e1 = seed - np.dot(seed, n) * n
        e1 = e1 / np.linalg.norm(e1)

    e2 = np.cross(n, e1)
    e2 = e2 / np.linalg.norm(e2)
    return e1, e2


def rotate_in_plane(e1: np.ndarray, e2: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a plane basis within its own plane."""
    c, s = np.cos(angle), np.sin(angle)
    return c * e1 + s * e2, -s * e1 + c * e2


def dominant_direction(linear_accel: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """In-plane axis carrying the most acceleration.

    Careful with this one. It is the axis along which the tip *accelerates*
    most, which is only the direction of text when averaged over enough writing
    that the per-letter shapes cancel. Over a single character it is a property
    of that letter -- the long axis of an l, the sweep of a c -- and using it as
    the writing direction rotates every character by an arbitrary angle. The
    pipeline resolves the text direction by search instead and keeps this for
    seeding that search.

    Sign is not recoverable either way: a left-to-right line and a right-to-left
    one share a principal axis.
    """
    a = np.asarray(linear_accel, dtype=np.float64)
    if a.shape[0] < 16:
        return None

    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    in_plane = a - np.outer(a @ n, n)

    centered = in_plane - in_plane.mean(axis=0)
    if float(np.linalg.norm(centered)) < 1e-9:
        return None

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[0]


def _cumulative_trapezoid(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Cumulative integral with a leading zero, shape preserved."""
    if values.shape[0] < 2:
        return np.zeros_like(values)
    dt = np.diff(times)[:, None]
    increments = 0.5 * (values[1:] + values[:-1]) * dt
    return np.vstack([np.zeros((1, values.shape[1])), np.cumsum(increments, axis=0)])


def remove_slow_drift(accel_2d: np.ndarray, degree: int = DRIFT_POLY_DEGREE) -> np.ndarray:
    """Strip a low-order polynomial from stroke acceleration.

    **Off by default, and measured to be harmful when on.** Kept because the
    problem it was written for is real, and because a future capture from
    hardware with a looser grip may need it.

    The reasoning that produced it: a pen wobbles in the hand at well under a
    hertz, the orientation filter lags that wobble, and a fraction of a degree
    of lag leaks a slowly-varying slice of gravity into the horizontal axes.
    Half a metre per second squared of leak is tens of millimetres of drift
    across a quarter-second stroke, several times the size of the letter. Across
    150-300 ms a sub-hertz wobble is very nearly a quadratic, so subtracting one
    ought to be cheap.

    It is not cheap. Measured against a reconstructed rest-to-rest stroke, as
    normalized RMS shape error:

    ==============================  =====
    zero-velocity anchoring alone   0.082
    plus degree-0 detrend           0.082
    plus degree-1 detrend           0.425
    plus degree-2 detrend           0.280
    plus degree-3 detrend           0.528
    ==============================  =====

    Degree 0 changes nothing because the anchoring in :func:`integrate_stroke`
    already removes the mean exactly -- a rest-to-rest stroke has zero mean
    acceleration by definition, which makes that correction provably right.
    Nothing above degree 0 has any such justification, and each one removes real
    stroke content: handwriting has plenty of energy in the band a low-order
    polynomial spans, so the fit absorbs the writing along with the drift.

    The lesson is that the leak belongs to the orientation estimate and should
    be fixed there, not papered over downstream.
    """
    accel_2d = np.asarray(accel_2d, dtype=np.float64)
    n = accel_2d.shape[0]
    if n < 2 * (degree + 1):
        # Not enough support to fit; fall back to mean removal, which is always
        # justified for a rest-to-rest stroke.
        return accel_2d - accel_2d.mean(axis=0) if n else accel_2d

    x = np.linspace(-1.0, 1.0, n)
    basis = np.vander(x, degree + 1)
    coefficients, *_ = np.linalg.lstsq(basis, accel_2d, rcond=None)
    return accel_2d - basis @ coefficients


def integrate_stroke(accel_2d: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Position from in-plane acceleration, anchored at both endpoints.

    Velocity is integrated, then a linear ramp is subtracted so that it arrives
    at zero at the end of the stroke -- the pen was stationary when it lifted,
    so any residual velocity is accumulated bias. Removing it linearly assumes
    the bias was constant across the stroke, which over a couple of hundred
    milliseconds is close enough.

    This is the whole of the drift correction, deliberately. It is exact for a
    constant acceleration error and it is the only correction here with a
    physical constraint behind it. :func:`remove_slow_drift` documents what
    happened when a more aggressive one was tried.
    """
    accel_2d = np.asarray(accel_2d, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    if accel_2d.shape[0] < 2:
        return np.zeros((accel_2d.shape[0], 2))

    velocity = _cumulative_trapezoid(accel_2d, times)

    span = times[-1] - times[0]
    if span > 0:
        ramp = ((times - times[0]) / span)[:, None]
        velocity = velocity - ramp * velocity[-1]

    return _cumulative_trapezoid(velocity, times)


def resample_path(points: np.ndarray, n: int = RESAMPLE_POINTS) -> np.ndarray:
    """Resample to ``n`` points evenly spaced along arc length.

    Arc length rather than time, deliberately: it makes the representation
    invariant to how fast the letter was written, and writing speed varies
    enormously within one word, let alone between sessions.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] == 0:
        return np.zeros((n, 2))
    if points.shape[0] == 1:
        return np.repeat(points, n, axis=0)

    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = cumulative[-1]

    if total < 1e-12:
        # Degenerate: the whole stroke sits at one place.
        return np.repeat(points[:1], n, axis=0)

    targets = np.linspace(0.0, total, n)
    out = np.empty((n, 2))
    for axis in range(2):
        out[:, axis] = np.interp(targets, cumulative, points[:, axis])
    return out


def normalize_path(points: np.ndarray) -> np.ndarray:
    """Center on the centroid and scale so the larger extent is 1.

    Scaling both axes by the same factor keeps the aspect ratio, which carries
    real information -- a normalized l and a normalized o differ mostly in how
    tall they are relative to their width.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] == 0:
        return points

    centered = points - points.mean(axis=0)
    extent = float(np.max(np.abs(centered))) if centered.size else 0.0
    if extent < 1e-12:
        return centered
    return centered / extent


def path_features(points: np.ndarray) -> np.ndarray:
    """Feature sequence the matcher compares, shape (n, 4).

    Position plus unit tangent direction. Direction is what actually carries the
    letter shape -- two paths can overlap closely in position while running in
    opposite directions, and position alone scores those as similar.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] < 2:
        return np.zeros((points.shape[0], 4))

    deltas = np.diff(points, axis=0, append=points[-1:])
    norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    tangent = np.divide(deltas, norms, out=np.zeros_like(deltas), where=norms > 1e-12)

    return np.hstack([points, tangent])


def stroke_to_path(
    linear_accel: np.ndarray,
    times: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> PenPath:
    """Reconstruct one stroke as a 2D path in the plane spanned by e1, e2."""
    linear_accel = np.asarray(linear_accel, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    if linear_accel.shape[0] < MIN_STROKE_SAMPLES:
        return PenPath(points=np.zeros((0, 2)), times=times)

    accel_2d = np.stack([linear_accel @ e1, linear_accel @ e2], axis=1)
    points = integrate_stroke(accel_2d, times)
    return PenPath(points=points, times=times)


def character_trajectory(
    linear_accel: np.ndarray,
    times: np.ndarray,
    stroke_spans: list[tuple[int, int]],
    e1: np.ndarray,
    e2: np.ndarray,
) -> list[PenPath]:
    """Reconstruct a whole character, keeping the geometry between its strokes.

    Reconstructing each stroke on its own puts them all at the origin, which
    throws away where they sit relative to each other -- and that offset is the
    entire difference between an i and an l, or a t and an l. So the character
    is integrated as one continuous path across both the strokes and the pen-up
    hops between them.

    Each segment gets its own zero-velocity boundary conditions. That is exact
    for a stroke, and an approximation for a hop: the tip really is at rest at
    the moment it lifts and again at the moment it lands, but it is not at rest
    in between, and there is no third anchor to pin the middle of the arc. The
    recovered hop is therefore good enough for "the dot is above the stem" and
    not good enough for millimetres.

    ``stroke_spans`` are index pairs into ``linear_accel``, in writing order.
    """
    linear_accel = np.asarray(linear_accel, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    if not stroke_spans:
        return []

    accel_2d = np.stack([linear_accel @ e1, linear_accel @ e2], axis=1)

    # Alternating stroke / hop segments across the whole character.
    segments: list[tuple[int, int, bool]] = []
    for i, (lo, hi) in enumerate(stroke_spans):
        if i and lo > stroke_spans[i - 1][1]:
            segments.append((stroke_spans[i - 1][1], lo, False))
        segments.append((lo, hi, True))

    paths: list[PenPath] = []
    origin = np.zeros(2)

    for lo, hi, is_stroke in segments:
        if hi - lo < 2:
            continue
        points = integrate_stroke(accel_2d[lo:hi], times[lo:hi]) + origin
        origin = points[-1].copy()
        if is_stroke:
            paths.append(PenPath(points=points, times=times[lo:hi]))

    return paths


def character_paths(
    stroke_paths: list[PenPath],
    n: int = RESAMPLE_POINTS,
) -> np.ndarray:
    """Normalize a character's strokes together into one feature block.

    Every stroke is normalized against the character's overall extent rather
    than its own, so the dot of an i stays small relative to its stem instead of
    being blown up to full size. The paths are expected to already carry their
    relative offsets -- see :func:`character_trajectory`.
    """
    usable = [p for p in stroke_paths if p.points.shape[0] >= 2]
    if not usable:
        return np.zeros((0, 4))

    combined = np.vstack([p.points for p in usable])
    centroid = combined.mean(axis=0)
    extent = float(np.max(np.abs(combined - centroid)))
    if extent < 1e-12:
        extent = 1.0

    blocks = []
    for path in usable:
        scaled = (path.points - centroid) / extent
        blocks.append(path_features(resample_path(scaled, n)))

    return np.vstack(blocks)
