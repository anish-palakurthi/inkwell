"""Reconstruct a host-referenced timeline from device ticks.

The pen counts samples on its own crystal and stamps each frame with a 16-bit
tick. Three things make that counter hard to use directly:

* it wraps every ``2**16 / 200`` seconds, a little over five minutes;
* the crystal is not disciplined, so the real rate is off nominal by some tens
  of parts per million, and 40 ppm is a drifting millisecond every 25 seconds;
* notifications arrive in bursts with one-sided delay -- the link can only ever
  make a frame *later* than it was produced, never earlier.

That last property is the useful one. If you fit a line to (tick, arrival) pairs
by ordinary least squares, every buffering hiccup drags the fit upward and the
recovered rate is biased. The delay floor is the honest signal, so this fits the
*lower envelope* of the point cloud instead: fit, discard everything sitting
above the line, refit. Two or three passes is enough to sit on the floor.

Gaps, reboots and reordered notifications are reported rather than smoothed
over. A stroke segmenter that silently interpolates across a 300 ms dropout will
happily invent a pen stroke that never happened.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .protocol import NOMINAL_RATE_HZ, TICK_MODULUS

#: Frames are assumed to arrive in order. A tick that looks like it went
#: backwards by less than this is treated as a late notification rather than a
#: device reboot -- BLE stacks do occasionally deliver out of order.
REORDER_TOLERANCE_TICKS = 400

#: Backwards by more than the tolerance means the counter restarted.
#: Everything the estimator learned belongs to the previous boot.
_RESET_GUARD = REORDER_TOLERANCE_TICKS

#: How far the fitted rate may stray from nominal before it is rejected as a bad
#: window. Real crystals in this class are specified to +/- 50 ppm; the margin is
#: for temperature drift and for the firmware's own rounding.
MAX_SKEW_PPM = 300.0

#: Frames needed before the fit is trusted. Below this the nominal rate is used
#: anchored on the first arrival, which is accurate enough for segmentation but
#: not for anything that integrates.
MIN_FRAMES_FOR_FIT = 8

DEFAULT_WINDOW_FRAMES = 256


@dataclass(frozen=True)
class FrameTiming:
    """When the samples of one frame actually happened, in host time."""

    start_time: float
    period: float
    dropped_before: int
    reset: bool = False
    stale: bool = False
    confident: bool = False

    def sample_times(self, count: int) -> np.ndarray:
        return self.start_time + self.period * np.arange(count, dtype=np.float64)


def _fit_lower_envelope(ticks: np.ndarray, arrivals: np.ndarray, passes: int = 3):
    """Least squares against the minimum-delay edge of the cloud.

    Returns ``(slope, intercept)`` in seconds per tick. Points above the current
    line are dropped between passes; the fit is abandoned and the previous one
    returned once too few points survive to define a line.
    """
    keep = np.ones(ticks.shape[0], dtype=bool)
    slope, intercept = np.polyfit(ticks, arrivals, 1)

    for _ in range(passes):
        residual = arrivals - (slope * ticks + intercept)
        # Keep the lower half by residual. Using the median rather than a fixed
        # threshold keeps this scale-free across link conditions.
        cutoff = np.median(residual[keep])
        candidate = keep & (residual <= cutoff)
        if candidate.sum() < 4:
            break
        keep = candidate
        slope, intercept = np.polyfit(ticks[keep], arrivals[keep], 1)

    return float(slope), float(intercept)


class TimebaseEstimator:
    """Maps device ticks onto host time, one frame at a time.

    Not thread safe. The transport owns one of these per connection and feeds it
    from whatever thread the BLE callbacks land on.
    """

    def __init__(
        self,
        nominal_rate: float = NOMINAL_RATE_HZ,
        window: int = DEFAULT_WINDOW_FRAMES,
        max_skew_ppm: float = MAX_SKEW_PPM,
    ) -> None:
        if nominal_rate <= 0:
            raise ValueError("nominal_rate must be positive")
        self.nominal_rate = float(nominal_rate)
        self.window = int(window)
        self.max_skew_ppm = float(max_skew_ppm)
        self._nominal_period = 1.0 / self.nominal_rate
        self.reset()

    def reset(self) -> None:
        self._history: deque[tuple[int, float]] = deque(maxlen=self.window)
        self._extended_tick: int | None = None
        self._last_raw_tick: int | None = None
        self._expected_next: int | None = None
        self._slope = self._nominal_period
        self._intercept: float | None = None
        self._fit_valid = False
        self.frames_seen = 0
        self.frames_dropped = 0
        self.resets_seen = 0

    @property
    def rate(self) -> float:
        """Best current estimate of the true sample rate, in hertz."""
        return 1.0 / self._slope if self._slope > 0 else self.nominal_rate

    @property
    def skew_ppm(self) -> float:
        """Signed deviation of the estimated rate from nominal."""
        return (self.rate - self.nominal_rate) / self.nominal_rate * 1e6

    def _unwrap(self, raw_tick: int) -> tuple[int, bool]:
        """Extend a 16-bit tick to a monotonic counter.

        Returns ``(extended_tick, reset)``. A delta in the upper half of the
        modulus is read as backwards, which is either a reordered notification
        or a reboot depending on how far back it goes.
        """
        if self._extended_tick is None or self._last_raw_tick is None:
            return raw_tick, False

        delta = (raw_tick - self._last_raw_tick) % TICK_MODULUS
        if delta < TICK_MODULUS // 2:
            return self._extended_tick + delta, False

        backwards = TICK_MODULUS - delta
        if backwards > _RESET_GUARD:
            return raw_tick, True
        return self._extended_tick - backwards, False

    def observe(self, tick0: int, count: int, arrival: float) -> FrameTiming:
        """Fold one frame into the estimate and say when its samples happened.

        ``arrival`` is a host monotonic timestamp taken as close to the BLE
        callback as the transport can manage.
        """
        if count <= 0:
            raise ValueError("count must be positive")

        extended, is_reset = self._unwrap(tick0 % TICK_MODULUS)

        if is_reset:
            self.resets_seen += 1
            self._history.clear()
            self._fit_valid = False
            self._slope = self._nominal_period
            self._intercept = arrival - extended * self._slope
            self._extended_tick = extended
            self._last_raw_tick = tick0 % TICK_MODULUS
            self._expected_next = extended + count
            self.frames_seen += 1
            return FrameTiming(
                start_time=arrival,
                period=self._slope,
                dropped_before=0,
                reset=True,
                confident=False,
            )

        # A frame whose samples we have already delivered. Report it and change
        # nothing: rewinding the estimator on a late duplicate corrupts the fit.
        if self._expected_next is not None and extended + count <= self._expected_next:
            return FrameTiming(
                start_time=self._predict(extended),
                period=self._slope,
                dropped_before=0,
                stale=True,
                confident=self._fit_valid,
            )

        dropped = 0
        if self._expected_next is not None and extended > self._expected_next:
            dropped = extended - self._expected_next
            self.frames_dropped += 1

        self._history.append((extended, arrival))
        self._extended_tick = extended
        self._last_raw_tick = tick0 % TICK_MODULUS
        self._expected_next = extended + count
        self.frames_seen += 1

        self._refit(arrival, extended)

        return FrameTiming(
            start_time=self._predict(extended),
            period=self._slope,
            dropped_before=dropped,
            confident=self._fit_valid,
        )

    def _refit(self, arrival: float, extended: int) -> None:
        if len(self._history) < MIN_FRAMES_FOR_FIT:
            if self._intercept is None:
                self._intercept = arrival - extended * self._slope
            return

        ticks = np.fromiter((t for t, _ in self._history), dtype=np.float64)
        arrivals = np.fromiter((a for _, a in self._history), dtype=np.float64)

        # A window with no tick spread cannot define a slope.
        if ticks.max() - ticks.min() < 1.0:
            return

        slope, intercept = _fit_lower_envelope(ticks, arrivals)

        if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0:
            return

        # Compare rate deviation, not period deviation: the caller specifies a
        # tolerance on the rate and the two differ in sign.
        rate_ppm = ((1.0 / slope) - self.nominal_rate) / self.nominal_rate * 1e6
        if abs(rate_ppm) > self.max_skew_ppm:
            # Bad window -- a burst of uniform delay can masquerade as skew.
            # Keep whatever we had and wait for the window to turn over.
            return

        self._slope = slope
        self._intercept = intercept
        self._fit_valid = True

    def _predict(self, extended_tick: int) -> float:
        if self._intercept is None:
            return 0.0
        return self._slope * extended_tick + self._intercept
