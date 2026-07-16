"""The driver proper: frames in, keystrokes out.

Stages, in order, all streaming:

1. :mod:`inkwell.timebase` turns device ticks into host time.
2. :mod:`inkwell.fusion` tracks orientation and removes gravity.
3. :mod:`inkwell.segment` finds strokes from tip force.
4. :mod:`inkwell.features` reconstructs each character's shape.
5. :mod:`inkwell.decode` matches shapes to letters and letters to words.
6. :mod:`inkwell.revise` turns each revised guess into keystrokes.

The partial word is retyped as it is refined, which is what makes the thing feel
responsive -- the user sees letters appear as they write rather than a word
landing after they stop. It also means most characters get typed more than once,
so the revision buffer's correctness is load-bearing rather than an edge case.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .decode import (
    CharacterMatcher,
    Lexicon,
    decode_segmented,
    decode_word,
    default_lexicon,
)
from .features import (
    MIN_STROKE_SAMPLES,
    character_paths,
    character_trajectory,
    plane_basis,
    rotate_in_plane,
)
from .fusion import OrientationFilter, estimate_writing_plane
from .inject.base import Injector, InjectorError
from .inject.buffer import BufferInjector
from .protocol import ProtocolError, parse_frame
from .revise import Action, RevisionBuffer
from .segment import SegmenterConfig, Stroke, StrokeSegmenter
from .templates import TemplateSet
from .timebase import TimebaseEstimator

#: Samples retained for reconstruction. At 200 Hz this is a generous few
#: seconds, comfortably more than the longest plausible character.
SAMPLE_HISTORY = 2048

#: Plane estimation needs motion to work with; below this it falls back to
#: assuming the surface is level.
PLANE_MIN_SAMPLES = 256

#: Pen-down samples required before a plane estimate is attempted. Lower than
#: PLANE_MIN_SAMPLES because contact samples are a minority of a session -- a
#: writer spends a good share of it with the tip in the air.
PLANE_MIN_CONTACT_SAMPLES = 96

#: Rotations tried when the text direction is not yet known. There is no
#: magnetometer, so nothing observes which way along the page the writing runs,
#: and it has to be recovered from the letters themselves. This resolution only
#: bites on the first character of a session: after that the angle is tracked in
#: a narrow cone. 16 is 22.5 degrees a step, which acquires reliably; against the
#: simulator 8 and 24 give identical end-to-end output, so the extra steps are
#: acquisition insurance for real hardware, not accuracy on the bench.
DIRECTION_SEARCH_STEPS = 16

#: Once found, the direction is re-searched only within this cone, which is
#: cheap and lets it follow a page being turned or a wrist rotating.
DIRECTION_TRACK_RADIUS = 0.45

#: How strongly a newly found angle pulls the running estimate.
DIRECTION_TRACK_GAIN = 0.35


@dataclass
class PipelineStats:
    frames_ok: int = 0
    frames_bad: int = 0
    frames_stale: int = 0
    samples_dropped: int = 0
    strokes: int = 0
    characters: int = 0
    words: int = 0
    resegmented: int = 0
    injector_errors: int = 0


@dataclass
class Pipeline:
    """One pen, one text field.

    Not thread safe; feed it from a single reader loop.
    """

    templates: TemplateSet = field(default_factory=TemplateSet.builtin)
    lexicon: Lexicon = field(default_factory=default_lexicon)
    injector: Injector = field(default_factory=BufferInjector)
    segmenter_config: SegmenterConfig = field(default_factory=SegmenterConfig)
    top_k: int = 4
    #: Re-run each word through a joint segmentation-and-labelling search at the
    #: word boundary. **Off by default**, and the measurements in
    #: :meth:`_resegment_word` say why: it is a real gain for a writer who joins
    #: letters and a real loss for one who does not, and nothing in the signal
    #: reliably says which is in front of you.
    resegment: bool = False

    def __post_init__(self) -> None:
        self.timebase = TimebaseEstimator()
        self.fusion = OrientationFilter()
        self.segmenter = StrokeSegmenter(self.segmenter_config)
        self.matcher = CharacterMatcher(self.templates)
        self.revision = RevisionBuffer()
        self.stats = PipelineStats()

        self._times: deque[float] = deque(maxlen=SAMPLE_HISTORY)
        self._linear: deque[np.ndarray] = deque(maxlen=SAMPLE_HISTORY)
        self._contact: deque[bool] = deque(maxlen=SAMPLE_HISTORY)
        self._base_index = 0

        self._pending: list[Stroke] = []
        self._word_chars: list[list] = []
        self._word_strokes: list[Stroke] = []
        self._last_stroke_end: float | None = None
        self._plane_normal = np.array([0.0, 0.0, 1.0])
        self._text_angle: float | None = None

    # -- input ---------------------------------------------------------------

    def push_frame(self, payload: bytes, arrival: float) -> list[Action]:
        """Feed one raw notification. Returns the actions that were applied."""
        try:
            frame = parse_frame(payload)
        except ProtocolError:
            self.stats.frames_bad += 1
            return []

        timing = self.timebase.observe(frame.tick0, frame.count, arrival)
        if timing.stale:
            self.stats.frames_stale += 1
            return []

        if timing.dropped_before:
            self.stats.samples_dropped += timing.dropped_before
            # A gap means the next stroke boundary is untrustworthy, and any
            # stroke in progress spans a hole. Closing it here is better than
            # reconstructing across missing samples.
            self._pending.extend(self.segmenter.flush())

        self.stats.frames_ok += 1
        times = timing.sample_times(frame.count)

        completed: list[Stroke] = []
        for i in range(frame.count):
            dt = timing.period if (i or self._times) else 0.0
            self.fusion.update(frame.accel[i], frame.gyro[i], dt)

            self._times.append(float(times[i]))
            self._linear.append(self.fusion.linear_acceleration(frame.accel[i]))
            if len(self._times) == SAMPLE_HISTORY:
                self._base_index += 1

            completed.extend(
                self.segmenter.push(float(frame.tip[i]), float(times[i]), int(frame.tip_status[i]))
            )
            self._contact.append(self.segmenter.contact)

        self._refresh_plane()

        actions: list[Action] = []
        for stroke in completed:
            actions.extend(self._on_stroke(stroke, float(times[-1])))

        return actions

    def tick(self, now: float) -> list[Action]:
        """Advance time without new data, so pending characters can settle."""
        actions: list[Action] = []
        cfg = self.segmenter_config

        if self._pending and self._last_stroke_end is not None:
            if now - self._last_stroke_end > cfg.char_gap_s:
                actions.extend(self._close_character())
            if now - self._last_stroke_end > cfg.word_gap_s:
                actions.extend(self._close_word())

        self.revision.tick(now)
        return actions

    def flush(self, now: float) -> list[Action]:
        """End of session: close everything still open."""
        self._pending.extend(self.segmenter.flush())
        actions = self._close_character()
        actions.extend(self._close_word())
        self.revision.tick(now)
        return actions

    # -- internals -----------------------------------------------------------

    def _refresh_plane(self) -> None:
        """Re-estimate the writing surface from recent pen-down motion.

        Contact samples only. The estimator finds the plane the tip moves in and
        refuses when motion is too three-dimensional to have a plane at all --
        which is precisely what pen-up motion looks like, because the tip arcs
        off the page and back between strokes. Feeding it everything made it
        reject five windows out of six, and a rejected window leaves the
        previous normal standing, so the whole pipeline would quietly keep using
        a stale plane while appearing to track one.
        """
        if len(self._linear) < PLANE_MIN_SAMPLES:
            return

        linear = list(self._linear)
        contact = list(self._contact)
        window = [linear[i] for i in range(len(linear)) if i < len(contact) and contact[i]]
        if len(window) < PLANE_MIN_CONTACT_SAMPLES:
            return

        recent = np.array(window[-PLANE_MIN_SAMPLES:])
        normal = estimate_writing_plane(recent)
        if normal is not None:
            # SVD hands back an arbitrary sign, and a flipped normal mirrors
            # every letter. Anchor it physically instead: the page normal points
            # up out of the surface, away from gravity.
            if normal[2] < 0:
                normal = -normal
            self._plane_normal = normal

    def _on_stroke(self, stroke: Stroke, now: float) -> list[Action]:
        self.stats.strokes += 1
        actions: list[Action] = []

        if self._last_stroke_end is not None:
            gap = stroke.start_time - self._last_stroke_end
            if gap > self.segmenter_config.word_gap_s:
                actions.extend(self._close_character())
                actions.extend(self._close_word())
            elif gap > self.segmenter_config.char_gap_s:
                actions.extend(self._close_character())

        self._pending.append(stroke)
        self._last_stroke_end = stroke.end_time
        return actions

    def _character_window(
        self, strokes: list[Stroke]
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]] | None:
        """Samples spanning a whole character, with stroke spans relative to it.

        Returns None when any part of the character has aged out of the sample
        history, which means the reconstruction would be missing a piece and is
        better skipped than guessed at.
        """
        if not strokes:
            return None

        lo = strokes[0].start - self._base_index
        hi = strokes[-1].end - self._base_index
        if lo < 0 or hi > len(self._times) or hi - lo < MIN_STROKE_SAMPLES:
            return None

        times = np.array(list(self._times)[lo:hi])
        linear = np.array(list(self._linear)[lo:hi])
        spans = [
            (s.start - self._base_index - lo, s.end - self._base_index - lo) for s in strokes
        ]
        return linear, times, spans

    def _close_character(self) -> list[Action]:
        """Reconstruct, match, and revise the partial word."""
        if not self._pending:
            return []

        strokes, self._pending = self._pending, []

        window = self._character_window(strokes)
        if window is None:
            return []
        linear, times, spans = window

        candidates, angle = self._match_over_directions(linear, times, spans, len(strokes))
        if angle is not None:
            self._track_angle(angle)

        if not candidates:
            return []

        self.stats.characters += 1
        self._word_chars.append(candidates)
        self._word_strokes.extend(strokes)
        return self._propose_partial()

    def _match_over_directions(
        self,
        linear: np.ndarray,
        times: np.ndarray,
        spans: list[tuple[int, int]],
        n_strokes: int,
    ) -> tuple[list, float | None]:
        """Reconstruct under several text directions, keep the best match.

        With no magnetometer there is nothing that observes which way along the
        page the writing runs, so it is recovered from the letters: the angle
        whose reconstruction matches a prototype best is taken to be the right
        one. Once established it is tracked in a narrow cone rather than
        re-searched, both because it is cheap and because a writer's text
        direction is stable over a session even as their wrist moves.
        """
        base_1, base_2 = plane_basis(self._plane_normal)

        if self._text_angle is None:
            angles = np.linspace(0.0, 2 * np.pi, DIRECTION_SEARCH_STEPS, endpoint=False)
        else:
            angles = self._text_angle + np.linspace(
                -DIRECTION_TRACK_RADIUS, DIRECTION_TRACK_RADIUS, 5
            )

        best: list = []
        best_angle: float | None = None

        for angle in angles:
            e1, e2 = rotate_in_plane(base_1, base_2, float(angle))
            paths = character_trajectory(linear, times, spans, e1, e2)
            features = character_paths(paths)
            if features.shape[0] == 0:
                continue
            ranked = self.matcher.rank(features, n_strokes, top_k=self.top_k)
            if ranked and (not best or ranked[0].cost < best[0].cost):
                best, best_angle = ranked, float(angle)

        return best, best_angle

    def _track_angle(self, angle: float) -> None:
        if self._text_angle is None:
            self._text_angle = angle
            return
        # Shortest way round the circle, so tracking across the wrap is smooth.
        delta = (angle - self._text_angle + np.pi) % (2 * np.pi) - np.pi
        self._text_angle = (self._text_angle + DIRECTION_TRACK_GAIN * delta) % (2 * np.pi)

    def _propose_partial(self) -> list[Action]:
        hypotheses = decode_word(self._word_chars, self.lexicon)
        if not hypotheses:
            return []
        actions = self.revision.propose(hypotheses[0].text, self._now())
        return self._apply(actions)

    def _close_word(self) -> list[Action]:
        if not self._word_chars:
            return []

        actions: list[Action] = []

        # Last chance to change our mind about where the characters were, while
        # the word is still uncommitted and a revision is still free.
        if self.resegment:
            revised = self._resegment_word()
            if revised is not None:
                actions.extend(self._apply(self.revision.propose(revised, self._now())))

        self.stats.words += 1
        self._word_chars = []
        self._word_strokes = []
        actions.extend(self._apply(self.revision.append_committed(" ", self._now())))
        return actions

    def _resegment_word(self) -> str | None:
        """Re-decode the word letting the search choose character boundaries.

        Returns the revised text, or None to keep what streaming produced. The
        streaming pass grouped strokes on gaps alone, which is right for a
        writer who lifts cleanly between letters and wrong for one who joins
        them -- and a joined pair leaves a gap indistinguishable from the one
        inside a single letter, so no threshold separates the two cases.

        This does not currently pay for itself, which is why it is off by
        default. In-word character accuracy against the simulator:

        ============  =========  ==========  ==========
        templates     join rate  gap only    research
        ============  =========  ==========  ==========
        geometric     0.0             69%         42%
        geometric     0.4              4%         35%
        enrolled      0.0             96%         92%
        enrolled      0.4              4%         15%
        ============  =========  ==========  ==========

        Three things worth reading off that table. The search genuinely rescues
        a joining writer, several times over. It genuinely costs a clean one.
        And enrolment dwarfs both: replacing the geometric prototypes takes a
        clean writer from 69% to 96%, which is more than this search moves
        anything.

        The reason it is not simply switched on is that the cost minimum is not
        the accuracy maximum. The gap grouping *is* one of the partitions
        searched, so the search always finds something at least as cheap -- and
        cheaper is regularly wrong, because dynamic time warping against a
        26-prototype alphabet is not a discriminative enough scorer to choose
        between segmentations. A better matcher would likely make this a
        straight win, which is the same conclusion the rest of the decoder keeps
        arriving at.
        """
        strokes = self._word_strokes
        if len(strokes) < 2:
            return None

        window = self._character_window(strokes)
        if window is None:
            return None
        linear, times, spans = window

        e1, _ = plane_basis(self._plane_normal)
        angle = self._text_angle or 0.0
        basis_1, basis_2 = rotate_in_plane(*plane_basis(self._plane_normal), angle)
        del e1

        cache: dict[tuple[int, int], np.ndarray] = {}

        def build(i: int, j: int):
            key = (i, j)
            if key not in cache:
                paths = character_trajectory(
                    linear, times, spans[i:j], basis_1, basis_2, self._plane_normal
                )
                cache[key] = character_paths(paths)
            return cache[key]

        streamed = decode_word(self._word_chars, self.lexicon)

        # Only reach for the search when the gap reading looks wrong.
        #
        # It is tempting to argue that the gap grouping is one of the partitions
        # the search considers, so the search can only match or beat it. That is
        # true of the cost and false of the accuracy: the cost minimum is not
        # the accuracy maximum, and run unconditionally the search costs a clean
        # writer far more than it wins back from a joining one. Measured against
        # the simulator, as in-word character accuracy:
        #
        #     join rate   gap only   always research   only when suspect
        #     0.0             69%               15%                 69%
        #     0.4              4%               35%                 35%
        #
        # A word the gap reading already resolved to real vocabulary is left
        # alone. One that came out as non-vocabulary is where a joined pair
        # shows up, and is worth a second look.
        if streamed and streamed[0].in_lexicon:
            return None

        hypotheses = decode_segmented(build, len(strokes), self.matcher, self.lexicon)
        if not hypotheses:
            return None

        best = hypotheses[0]
        if not best.in_lexicon and streamed and best.cost >= streamed[0].cost:
            # Neither reading found a word and the search is not even cheaper;
            # changing the answer would be churn.
            return None

        if not streamed or best.text != streamed[0].text:
            self.stats.resegmented += 1
        return best.text

    def _apply(self, actions: list[Action]) -> list[Action]:
        if not actions:
            return []
        try:
            self.injector.apply(actions)
        except InjectorError:
            self.stats.injector_errors += 1
            # The field no longer matches our model of it, so give up the right
            # to rewrite what is there.
            self.revision.invalidate()
        return actions

    def _now(self) -> float:
        return self._times[-1] if self._times else 0.0

    @property
    def text(self) -> str:
        return self.revision.text


def run_session(frames, pipeline: Pipeline | None = None) -> Pipeline:
    """Drive a pipeline from an iterable of ``(payload, arrival)``."""
    pipeline = pipeline or Pipeline()
    last = 0.0
    for payload, arrival in frames:
        pipeline.push_frame(payload, arrival)
        last = arrival
    pipeline.flush(last)
    return pipeline
