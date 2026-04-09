"""Find strokes, characters and word breaks in a sample stream.

The tip force sensor is the primary signal and it is far more reliable than
inferring contact from motion, so this leans on it. Three practical problems get
handled here:

* **Baseline drift.** The force ADC wanders with temperature and with how the
  user grips the barrel. Absolute thresholds work on a bench and fail in a
  pocket, so the quiescent level is tracked and thresholds are relative to it.
* **Chatter.** A tip crossing a single threshold produces a burst of spurious
  pen-ups on rough paper. A Schmitt trigger with a real gap between the down and
  up thresholds costs nothing and removes the whole class.
* **Grouping.** Strokes are not characters. A lowercase i is two strokes, a
  handwritten t crossed after the fact may attach to a stroke three characters
  back, and the only thing separating a character gap from a word gap is a
  distribution with a lot of overlap in the middle.

The grouping thresholds are per-writer and the defaults here are a starting
point, not a calibration -- :class:`SegmenterConfig` is meant to be persisted per
user after a short enrolment.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .protocol import TIP_STATUS_SETTLING


@dataclass(frozen=True)
class SegmenterConfig:
    """Tunables. Times in seconds, forces in ADC counts above baseline."""

    down_threshold: float = 180.0
    up_threshold: float = 90.0
    min_stroke_s: float = 0.022
    min_gap_s: float = 0.012
    #: Strokes separated by more than this start a new character.
    char_gap_s: float = 0.32
    #: ...and by more than this, a new word.
    word_gap_s: float = 0.62
    #: Baseline follows the quiescent level with this time constant. Slow enough
    #: that a long held stroke does not get absorbed into the baseline.
    baseline_tau_s: float = 3.0

    def __post_init__(self) -> None:
        if self.up_threshold >= self.down_threshold:
            raise ValueError("up_threshold must sit below down_threshold for hysteresis")
        if self.word_gap_s <= self.char_gap_s:
            raise ValueError("word_gap_s must exceed char_gap_s")


@dataclass(frozen=True)
class Stroke:
    """One contiguous pen-down span, as indices into the sample buffer."""

    start: int
    end: int  # exclusive
    start_time: float
    end_time: float
    peak_force: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def n_samples(self) -> int:
        return self.end - self.start


@dataclass
class Segmentation:
    strokes: list[Stroke] = field(default_factory=list)
    #: Index into ``strokes`` where each character starts.
    char_starts: list[int] = field(default_factory=list)
    #: Index into ``strokes`` where each word starts.
    word_starts: list[int] = field(default_factory=list)

    def characters(self) -> list[list[Stroke]]:
        return _split_at(self.strokes, self.char_starts)

    def words(self) -> list[list[Stroke]]:
        return _split_at(self.strokes, self.word_starts)


def _split_at(items: list, starts: list[int]) -> list[list]:
    if not items:
        return []
    bounds = list(starts) + [len(items)]
    return [items[a:b] for a, b in zip(bounds, bounds[1:], strict=False) if b > a]


class TipBaseline:
    """Tracks the quiescent force level.

    Falls fast and rises slowly: the resting level is the *minimum* the signal
    returns to, so a drop is real information and a rise is usually the user
    pressing. Without the asymmetry a long stroke drags the baseline up behind it
    and the pen-up is missed.
    """

    def __init__(self, tau_s: float, initial: float = 0.0) -> None:
        self.tau_s = float(tau_s)
        self.value = float(initial)
        self._seeded = False

    def update(self, force: float, dt: float) -> float:
        if not self._seeded:
            self.value = float(force)
            self._seeded = True
            return self.value

        if force < self.value:
            # Track downward almost immediately.
            self.value = float(force)
        elif dt > 0.0:
            alpha = 1.0 - np.exp(-dt / self.tau_s)
            self.value += alpha * (force - self.value)
        return self.value


class StrokeSegmenter:
    """Streaming Schmitt trigger over tip force.

    Push samples in order; completed strokes come back from :meth:`push`. A
    stroke in progress is not reported until it ends, so the caller sees each
    stroke exactly once.
    """

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self.reset()

    def reset(self) -> None:
        self._baseline = TipBaseline(self.config.baseline_tau_s)
        self._down = False
        self._start_idx: int | None = None
        self._start_time = 0.0
        self._peak = 0.0
        self._last_time: float | None = None
        self._pending_up_time: float | None = None
        self.index = 0

    @property
    def contact(self) -> bool:
        """Whether the tip is currently on the page.

        Read by the plane estimator, which must only look at samples where the
        tip really was in the plane it is trying to find.
        """
        return self._down

    def push(
        self,
        force: float,
        time_s: float,
        status: int = 0,
    ) -> list[Stroke]:
        """Feed one sample. Returns strokes that completed on this sample."""
        cfg = self.config
        dt = 0.0 if self._last_time is None else max(0.0, time_s - self._last_time)
        self._last_time = time_s
        idx = self.index
        self.index += 1

        # The tip reports when its baseline has not settled after wake. Force is
        # meaningless until that clears, so hold everything and keep the
        # baseline tracker fed.
        if status & TIP_STATUS_SETTLING:
            self._baseline.update(force, dt)
            return []

        baseline = self._baseline.update(force, dt)
        excess = force - baseline

        out: list[Stroke] = []

        if not self._down:
            if excess >= cfg.down_threshold:
                # A short lift between two strokes is chatter, not a real gap.
                if (
                    self._pending_up_time is not None
                    and time_s - self._pending_up_time < cfg.min_gap_s
                    and self._start_idx is not None
                ):
                    self._down = True
                    self._pending_up_time = None
                else:
                    self._down = True
                    self._start_idx = idx
                    self._start_time = time_s
                    self._peak = excess
                    self._pending_up_time = None
        else:
            self._peak = max(self._peak, excess)
            if excess <= cfg.up_threshold:
                self._down = False
                self._pending_up_time = time_s
                if self._start_idx is not None:
                    duration = time_s - self._start_time
                    if duration >= cfg.min_stroke_s:
                        out.append(
                            Stroke(
                                start=self._start_idx,
                                end=idx,
                                start_time=self._start_time,
                                end_time=time_s,
                                peak_force=self._peak,
                            )
                        )
                    # Too short to be a stroke: a tap, or the tip bouncing.
                    self._start_idx = None

        return out

    def flush(self) -> list[Stroke]:
        """Close an in-progress stroke at the last sample seen.

        Called when the link drops or the session ends. A stroke the user was
        still drawing is worth keeping; the alternative is losing the last
        character of every session.
        """
        if not self._down or self._start_idx is None or self._last_time is None:
            return []
        duration = self._last_time - self._start_time
        self._down = False
        start = self._start_idx
        self._start_idx = None
        if duration < self.config.min_stroke_s:
            return []
        return [
            Stroke(
                start=start,
                end=self.index,
                start_time=self._start_time,
                end_time=self._last_time,
                peak_force=self._peak,
            )
        ]


def group_strokes(strokes: list[Stroke], config: SegmenterConfig | None = None) -> Segmentation:
    """Split a stroke list into characters and words on inter-stroke gaps.

    Gap-only grouping, deliberately. Spatial grouping needs reconstructed
    positions, which need the plane estimate, which is not available this early
    in the pipeline; the decoder re-splits characters later when it has geometry
    to work with. This gets the word breaks right, which is what the injector
    needs immediately.
    """
    cfg = config or SegmenterConfig()
    seg = Segmentation(strokes=list(strokes))
    if not strokes:
        return seg

    seg.char_starts = [0]
    seg.word_starts = [0]

    for i in range(1, len(strokes)):
        gap = strokes[i].start_time - strokes[i - 1].end_time
        if gap > cfg.char_gap_s:
            seg.char_starts.append(i)
        if gap > cfg.word_gap_s:
            seg.word_starts.append(i)

    return seg


def segment_session(
    force: np.ndarray,
    times: np.ndarray,
    status: np.ndarray | None = None,
    config: SegmenterConfig | None = None,
) -> Segmentation:
    """Batch convenience wrapper over :class:`StrokeSegmenter`."""
    force = np.asarray(force, dtype=np.float64).reshape(-1)
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if force.shape != times.shape:
        raise ValueError("force and times must be the same length")
    status_arr = (
        np.zeros(force.shape[0], dtype=np.int64)
        if status is None
        else np.asarray(status, dtype=np.int64).reshape(-1)
    )

    seg = StrokeSegmenter(config)
    strokes: list[Stroke] = []
    for f, t, s in zip(force, times, status_arr, strict=True):
        strokes.extend(seg.push(float(f), float(t), int(s)))
    strokes.extend(seg.flush())

    return group_strokes(strokes, seg.config)


def tighten_for_writer(config: SegmenterConfig, observed_gaps: np.ndarray) -> SegmenterConfig:
    """Re-derive the gap thresholds from one writer's observed inter-stroke gaps.

    Looks for the valley between the within-character and between-word modes.
    Bimodality is assumed rather than tested, which is the weak point: a writer
    who prints slowly and evenly has one mode and gets thresholds that are no
    better than the defaults. Falls back to the input config when there is not
    enough data to be worth acting on.
    """
    gaps = np.asarray(observed_gaps, dtype=np.float64)
    gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
    if gaps.shape[0] < 30:
        return config

    char_gap = float(np.quantile(gaps, 0.72))
    word_gap = float(np.quantile(gaps, 0.93))

    if not (0.0 < char_gap < word_gap):
        return config

    return replace(config, char_gap_s=char_gap, word_gap_s=word_gap)
