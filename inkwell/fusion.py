"""Pen orientation from gyro and accelerometer.

A complementary filter in the Mahony style: integrate the gyro for the fast
response, and lean on gravity to stop the integration walking away. The
accelerometer is only a gravity reference while the pen is not accelerating, so
the correction is gated on the measured magnitude sitting near 1 g. During a
fast stroke the tip pulls several g and the filter deliberately coasts on the
gyro for those tens of milliseconds.

Gyro bias is the thing that actually matters here. An uncorrected 0.5 deg/s bias
is 30 degrees of heading error a minute into a session, and heading error turns
directly into a rotated, sheared reconstruction of the letter. The integral term
learns the bias whenever the pen is judged to be at rest.

Quaternions are ``[w, x, y, z]`` and rotate body-frame vectors into the world
frame. World is z-up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G_MS2 = 9.80665

#: Proportional gain on the gravity correction. Higher pulls level faster and
#: lets more stroke acceleration through as false tilt.
DEFAULT_KP = 1.0

#: Integral gain, which is what learns the gyro bias. Kept an order of magnitude
#: below Kp so a long stroke cannot train a bias out of a real rotation.
DEFAULT_KI = 0.08

#: Gravity correction only applies while |a| is inside 1 g +/- this, in g.
ACCEL_GATE_G = 0.28

#: Rest detection, for bias learning: gyro magnitude below this in deg/s and
#: acceleration within the gate for REST_SAMPLES consecutive samples.
REST_GYRO_DPS = 4.0
REST_SAMPLES = 40


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix taking body-frame vectors to world."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_matrix(q) @ v


@dataclass
class FusionState:
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    gyro_bias_dps: np.ndarray = field(default_factory=lambda: np.zeros(3))
    at_rest: bool = False


class OrientationFilter:
    """Streaming orientation estimate.

    Feed it samples in order with the timestamps :mod:`inkwell.timebase`
    produced. It is cheap enough to run per sample at 200 Hz without batching.
    """

    def __init__(
        self,
        kp: float = DEFAULT_KP,
        ki: float = DEFAULT_KI,
        accel_gate_g: float = ACCEL_GATE_G,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.accel_gate_g = float(accel_gate_g)
        self.reset()

    def reset(self) -> None:
        self.state = FusionState()
        self._rest_run = 0
        self._initialized = False

    @property
    def quaternion(self) -> np.ndarray:
        return self.state.quaternion.copy()

    def initialize_from_accel(self, accel_g: np.ndarray) -> None:
        """Seed the attitude from one gravity observation.

        Only pitch and roll are observable from an accelerometer; heading is
        left at zero and stays unobservable for the whole session, because there
        is no magnetometer on this hardware. Everything downstream works in a
        heading-free frame for that reason.
        """
        a = np.asarray(accel_g, dtype=np.float64)
        norm = np.linalg.norm(a)
        if norm < 1e-6:
            return
        a = a / norm

        # Shortest rotation carrying the measured gravity direction onto +z.
        target = np.array([0.0, 0.0, 1.0])
        axis = np.cross(a, target)
        dot = float(np.clip(np.dot(a, target), -1.0, 1.0))
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-9:
            # Already aligned, or exactly inverted. Inverted picks an arbitrary
            # perpendicular axis; either choice is as good as the other.
            q = np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0 else np.array([0.0, 1.0, 0.0, 0.0])
        else:
            axis = axis / axis_norm
            angle = np.arccos(dot)
            q = np.concatenate([[np.cos(angle / 2)], axis * np.sin(angle / 2)])

        self.state.quaternion = quat_normalize(q)
        self._initialized = True

    def update(self, accel_g: np.ndarray, gyro_dps: np.ndarray, dt: float) -> np.ndarray:
        """Advance one sample. Returns the updated quaternion.

        ``dt`` of zero or less is ignored rather than raising -- a duplicated
        timestamp from a stalled link should not take the filter down.
        """
        if dt <= 0.0:
            return self.quaternion

        accel_g = np.asarray(accel_g, dtype=np.float64)
        gyro_dps = np.asarray(gyro_dps, dtype=np.float64)

        if not self._initialized:
            self.initialize_from_accel(accel_g)

        accel_norm = float(np.linalg.norm(accel_g))
        trust_accel = abs(accel_norm - 1.0) < self.accel_gate_g

        corrected = gyro_dps - self.state.gyro_bias_dps

        if trust_accel and accel_norm > 1e-6:
            a_hat = accel_g / accel_norm
            # Gravity as the current attitude predicts it, in the body frame.
            r = quat_to_matrix(self.state.quaternion)
            g_body = r.T @ np.array([0.0, 0.0, 1.0])
            error = np.cross(a_hat, g_body)

            corrected = corrected + self.kp * np.degrees(error)

            if self._update_rest(gyro_dps, trust_accel):
                self.state.gyro_bias_dps = self.state.gyro_bias_dps - self.ki * np.degrees(error) * dt
        else:
            self._update_rest(gyro_dps, trust_accel)

        omega = np.radians(corrected)
        q = self.state.quaternion
        q_dot = 0.5 * quat_multiply(q, np.concatenate([[0.0], omega]))
        self.state.quaternion = quat_normalize(q + q_dot * dt)

        return self.quaternion

    def _update_rest(self, gyro_dps: np.ndarray, trust_accel: bool) -> bool:
        still = trust_accel and float(np.linalg.norm(gyro_dps)) < REST_GYRO_DPS
        self._rest_run = self._rest_run + 1 if still else 0
        self.state.at_rest = self._rest_run >= REST_SAMPLES
        return self.state.at_rest

    def linear_acceleration(self, accel_g: np.ndarray) -> np.ndarray:
        """World-frame acceleration with gravity removed, in m/s^2."""
        world = quat_rotate(self.state.quaternion, np.asarray(accel_g, dtype=np.float64))
        return (world - np.array([0.0, 0.0, 1.0])) * G_MS2


def run_filter(
    accel_g: np.ndarray,
    gyro_dps: np.ndarray,
    times: np.ndarray,
    filt: OrientationFilter | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch helper: orientation and world linear acceleration for a whole run.

    Returns ``(quaternions (n,4), linear_accel_world (n,3) in m/s^2)``.
    """
    accel_g = np.asarray(accel_g, dtype=np.float64)
    gyro_dps = np.asarray(gyro_dps, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n = accel_g.shape[0]
    if gyro_dps.shape[0] != n or times.shape[0] != n:
        raise ValueError("accel, gyro and times must be the same length")

    filt = filt or OrientationFilter()
    if n and not filt._initialized:
        filt.initialize_from_accel(accel_g[0])

    quats = np.empty((n, 4))
    lin = np.empty((n, 3))

    for i in range(n):
        dt = float(times[i] - times[i - 1]) if i else 0.0
        filt.update(accel_g[i], gyro_dps[i], dt)
        quats[i] = filt.quaternion
        lin[i] = filt.linear_acceleration(accel_g[i])

    return quats, lin


def estimate_writing_plane(linear_accel: np.ndarray, min_samples: int = 64) -> np.ndarray | None:
    """Normal of the surface being written on, from tip motion.

    The tip is constrained to a plane during a stroke, so its acceleration lives
    in that plane too. The smallest principal component of the world-frame
    acceleration is therefore the plane normal. This is better than assuming the
    normal is gravity: people write on slanted desks, clipboards and their own
    knee, and a 15 degree error in the assumed plane shears every letter.

    Returns ``None`` when there is not enough motion to define a plane -- the
    caller should fall back to gravity rather than trusting a degenerate fit.
    """
    a = np.asarray(linear_accel, dtype=np.float64)
    if a.shape[0] < min_samples:
        return None

    centered = a - a.mean(axis=0)
    # Anything this small is sensor noise, and its principal axes are arbitrary.
    if float(np.linalg.norm(centered)) < 1e-6:
        return None

    _, singular, vt = np.linalg.svd(centered, full_matrices=False)

    # Require the in-plane motion to actually dominate the out-of-plane motion,
    # otherwise this was a scribble in free space and there is no plane to find.
    if singular[1] < 1e-9 or singular[2] / singular[1] > 0.55:
        return None

    normal = vt[2]
    return normal / np.linalg.norm(normal)
