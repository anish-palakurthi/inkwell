"""A simulated pen, for tests and for working on the decoder without hardware.

Runs the whole pipeline backwards: takes text, lays out the prototype letter
shapes along a baseline, moves a tip along them with a plausible speed profile,
differentiates to get acceleration, rotates that into a tilted pen body frame,
adds gravity, sensor noise, gyro bias and BLE transport damage, and emits
protocol frames.

The obvious caveat: text written by this and then recognised by the decoder is
being matched against the very shapes it was generated from, so end-to-end
accuracy here says nothing about accuracy on a human. What it does test is that
every stage composes -- timebase into fusion into segmentation into
reconstruction into matching -- which is the part that breaks silently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .protocol import (
    MAX_SAMPLES_PER_FRAME,
    NOMINAL_RATE_HZ,
    TICK_MODULUS,
    TIP_STATUS_SETTLING,
    build_frame,
)
from .templates import _ALPHABET

#: Tip force in ADC counts while writing, and the resting level.
TIP_DOWN = 1400
TIP_REST = 420

#: Letter advance in metres. About right for adult handwriting at 7 mm x-height.
LETTER_ADVANCE = 0.009
X_HEIGHT_M = 0.007
SPACE_ADVANCE = 0.006

#: Gaussian sigma, in samples, used to band-limit the generated tip path.
#: At 200 Hz, 3.5 samples puts the corner near 10 Hz.
TRAJECTORY_SMOOTH_SAMPLES = 3.5

#: How high the tip arcs while hopping between strokes, as a fraction of the
#: distance travelled, and the ceiling on it. Writers lift a few millimetres;
#: nobody raises the pen a hand's width to cross a letter.
LIFT_FRACTION = 0.35
MAX_LIFT_M = 0.008


@dataclass
class PenConfig:
    """Everything that makes a simulated pen imperfect."""

    rate_hz: float = NOMINAL_RATE_HZ
    #: Crystal error, parts per million. Real parts run tens of ppm off.
    clock_ppm: float = 38.0
    #: White noise on the accelerometer, in g.
    accel_noise_g: float = 0.012
    #: White noise on the gyro, in deg/s.
    gyro_noise_dps: float = 0.35
    #: Constant gyro bias, deg/s per axis.
    gyro_bias_dps: tuple[float, float, float] = (0.42, -0.28, 0.16)
    #: Pen tilt from vertical, degrees. A normal grip is 40-60.
    tilt_deg: float = 48.0
    #: Slow wobble amplitude and rate, so the fusion filter has work to do.
    wobble_deg: float = 3.0
    wobble_hz: float = 0.4
    #: Fraction of frames the link drops.
    drop_rate: float = 0.015
    #: Transport delay floor and the exponential tail above it, in seconds.
    latency_floor_s: float = 0.004
    latency_scale_s: float = 0.006
    #: Seconds per stroke, before length scaling.
    stroke_base_s: float = 0.16
    #: Pause between strokes of one character, and between words.
    intra_char_pause_s: float = 0.05
    inter_char_pause_s: float = 0.40
    inter_word_pause_s: float = 0.75
    #: Chance that a writer runs one letter into the next without lifting long
    #: enough to read as a break. Nobody prints with metronomic gaps, and this
    #: is the case gap-based segmentation cannot see: the pause between two
    #: joined letters is indistinguishable from a pause inside one letter.
    join_probability: float = 0.0


def _smooth(values: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Gaussian low-pass along axis 0, edges held rather than zero-padded.

    Hand motion carries essentially nothing above about 15 Hz, so the raw
    polyline traversal -- which is piecewise linear and has infinite curvature
    at every vertex -- is not a physically possible tip path. Differentiating it
    twice produces acceleration spikes an order of magnitude larger than real
    handwriting. Band-limiting first is what makes the simulated signal resemble
    the thing being simulated.
    """
    if sigma_samples <= 0:
        return values
    radius = max(int(round(3 * sigma_samples)), 1)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    kernel /= kernel.sum()

    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(values)
    for axis in range(values.shape[1]):
        out[:, axis] = np.convolve(padded[:, axis], kernel, mode="valid")
    return out


def _traverse(polyline: np.ndarray, duration: float, rate: float) -> np.ndarray:
    """Sample a polyline over time with a bell-shaped speed profile.

    Speed vanishes at both ends, which is what real strokes do and what the
    reconstruction's zero-velocity assumption depends on.
    """
    n = max(int(round(duration * rate)), 4)
    t = np.linspace(0.0, duration, n)

    steps = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    if total < 1e-12:
        return np.repeat(polyline[:1], n, axis=0)

    # Integrate sin^2 to get arc length as a function of time; it normalises to
    # exactly the path length at t = duration.
    profile = 0.5 * (t - duration / (2 * np.pi) * np.sin(2 * np.pi * t / duration))
    s = total * profile / profile[-1]

    out = np.empty((n, polyline.shape[1]))
    for axis in range(polyline.shape[1]):
        out[:, axis] = np.interp(s, cumulative, polyline[:, axis])
    return _smooth(out, TRAJECTORY_SMOOTH_SAMPLES)


def _rotation(tilt_deg: float, wobble: float) -> np.ndarray:
    """Body-to-world rotation for a pen tilted back and wobbling slightly."""
    tilt = np.radians(tilt_deg + wobble)
    ct, st = np.cos(tilt), np.sin(tilt)
    # Tilt about the world x axis: pen's own +z leans away from vertical.
    return np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])


class SyntheticPen:
    """Generates protocol frames for written text."""

    def __init__(self, config: PenConfig | None = None, seed: int = 0) -> None:
        self.config = config or PenConfig()
        self.rng = np.random.default_rng(seed)

    def _plan(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build the full tip trajectory for ``text``.

        Returns ``(positions (n,3) metres, tip_force (n,), times (n,))``, with
        the first two axes in the writing plane and the third normal to it.

        Pen-up spans are real motion, not gaps. An earlier version held position
        during pauses and let the tip jump to the start of the next letter,
        which put a position discontinuity into the trajectory and therefore an
        unbounded spike into the second derivative -- the generated
        accelerometer signal peaked around 50 m/s^2, roughly an order of
        magnitude above anything a hand produces. The pen now flies between
        letters the way a real one does.
        """
        cfg = self.config
        rate = cfg.rate_hz
        pos_chunks: list[np.ndarray] = []
        force_chunks: list[np.ndarray] = []

        cursor_x = 0.0
        scale = X_HEIGHT_M  # templates use x-height 1.0
        current = np.array([0.0, 0.0, 0.0])

        def hold(seconds: float) -> None:
            n = max(int(round(seconds * rate)), 1)
            pos_chunks.append(np.repeat(current[None, :], n, axis=0))
            force_chunks.append(np.full(n, float(TIP_REST)))

        def fly_to(target: np.ndarray, seconds: float) -> None:
            """Move the lifted tip to ``target``, arcing off the page and back.

            The arc matters. A tip that slid between strokes at zero height
            would make the out-of-plane axis carry no information, and the
            reconstruction uses exactly that axis to decide whether it believes
            a recovered hop -- the tip has to come back down to the page it left.
            """
            nonlocal current
            n = max(int(round(seconds * rate)), 2)
            u = np.linspace(0.0, 1.0, n)
            # Smoothstep: zero velocity at both ends, so no discontinuity where
            # this meets the hold before it or the stroke after it.
            ease = (3 * u**2 - 2 * u**3)[:, None]
            path = current[None, :] * (1 - ease) + target[None, :] * ease

            distance = float(np.linalg.norm(target[:2] - current[:2]))
            lift = min(LIFT_FRACTION * distance, MAX_LIFT_M)
            # Half a sine: on the page at both ends, highest in the middle.
            path[:, 2] = path[:, 2] + lift * np.sin(np.pi * u)

            pos_chunks.append(path)
            force_chunks.append(np.full(n, float(TIP_REST)))
            current = np.array(target, dtype=np.float64)

        # Settle at rest first so the orientation filter can initialise and the
        # tip baseline tracker has something to lock onto.
        hold(0.5)

        # The gap owed before the next stroke goes down. One budget, spent on
        # flying there and then sitting still, so that the pen-up time the
        # segmenter measures is exactly the pause the config asks for.
        pending_gap = cfg.inter_char_pause_s

        for ch in text:
            if ch == " ":
                cursor_x += SPACE_ADVANCE
                pending_gap = cfg.inter_word_pause_s
                continue

            strokes = _ALPHABET.get(ch.lower())
            if strokes is None:
                continue

            for stroke in strokes:
                placed = np.column_stack([stroke * scale + np.array([cursor_x, 0.0]), np.zeros(len(stroke))])

                fly = min(max(pending_gap * 0.6, 0.03), pending_gap)
                fly_to(placed[0], fly)
                if pending_gap - fly > 1e-3:
                    hold(pending_gap - fly)

                length = float(np.sum(np.linalg.norm(np.diff(placed, axis=0), axis=1)))
                duration = cfg.stroke_base_s * (0.6 + length / (2.5 * scale))

                traversed = _traverse(placed, duration, rate)
                pos_chunks.append(traversed)
                force_chunks.append(np.full(traversed.shape[0], float(TIP_DOWN)))
                current = traversed[-1].copy()

                pending_gap = cfg.intra_char_pause_s

            cursor_x += LETTER_ADVANCE
            # A joined letter gets the short within-character gap instead of the
            # long between-character one, which is exactly what makes it
            # invisible to a segmenter working on gaps alone.
            joined = self.rng.random() < cfg.join_probability
            pending_gap = cfg.intra_char_pause_s if joined else cfg.inter_char_pause_s

        hold(0.4)

        positions = np.vstack(pos_chunks)
        force = np.concatenate(force_chunks)
        # One more pass over the assembled path: the joins between segments are
        # continuous in position and velocity but not in acceleration, and the
        # residual corners are still not things a hand does.
        positions = _smooth(positions, TRAJECTORY_SMOOTH_SAMPLES)
        times = np.arange(positions.shape[0]) / rate
        return positions, force, times

    def _to_sensors(
        self, positions: np.ndarray, times: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Differentiate the trajectory into body-frame accel (g) and gyro (dps)."""
        cfg = self.config
        n = positions.shape[0]

        # Writing plane is the world xy plane; y in the template frame is "up
        # the page", which maps onto world +y with the page flat on a desk.
        accel_world = np.gradient(np.gradient(positions, times, axis=0), times, axis=0)
        accel_world /= 9.80665  # to g
        accel_world[:, 2] += 1.0  # gravity as an accelerometer sees it

        wobble = cfg.wobble_deg * np.sin(2 * np.pi * cfg.wobble_hz * times)
        accel_body = np.empty((n, 3))
        gyro_body = np.zeros((n, 3))

        for i in range(n):
            r = _rotation(cfg.tilt_deg, wobble[i])
            accel_body[i] = r.T @ accel_world[i]

        # Wobble is a rotation about body x, so its rate lands on that axis.
        gyro_body[:, 0] = np.gradient(wobble, times)

        accel_body += self.rng.normal(0.0, cfg.accel_noise_g, accel_body.shape)
        gyro_body += self.rng.normal(0.0, cfg.gyro_noise_dps, gyro_body.shape)
        gyro_body += np.array(cfg.gyro_bias_dps)

        return accel_body, gyro_body

    def stream(self, text: str, start_time: float = 1000.0):
        """Yield ``(payload, arrival_time)`` for each frame, in order.

        Dropped frames are simply not yielded, which is what the transport sees.
        """
        cfg = self.config
        positions, force, times = self._plan(text)
        accel, gyro = self._to_sensors(positions, times)

        true_rate = cfg.rate_hz * (1.0 + cfg.clock_ppm * 1e-6)
        n = positions.shape[0]

        # The tip reports "settling" for the first moments after wake.
        settling_until = int(0.25 * cfg.rate_hz)

        tick = 0
        for start in range(0, n, MAX_SAMPLES_PER_FRAME):
            stop = min(start + MAX_SAMPLES_PER_FRAME, n)
            count = stop - start
            if count == 0:
                break

            status = np.where(np.arange(start, stop) < settling_until, TIP_STATUS_SETTLING, 0)

            payload = build_frame(
                tick % TICK_MODULUS,
                accel[start:stop],
                gyro[start:stop],
                force[start:stop].astype(np.int64),
                battery=max(0, 96 - int(start / max(n, 1) * 4)),
                tip_status=status,
            )

            produced = start_time + tick / true_rate
            arrival = produced + cfg.latency_floor_s + self.rng.exponential(cfg.latency_scale_s)

            tick += count

            if self.rng.random() < cfg.drop_rate:
                continue

            yield payload, arrival

    def ground_truth(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The trajectory the stream was generated from, for test assertions."""
        return self._plan(text)
