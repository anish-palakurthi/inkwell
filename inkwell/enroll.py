"""Build a writer's own prototypes from a known phrase.

The shipped alphabet is geometry, not handwriting, and recognition against it is
mediocre for any real person. Enrolment replaces it: the user writes a phrase
the system already knows, and their actual strokes become the prototypes.

Knowing the target text is a large constraint, but it does not reduce the
problem to zipping two lists together. Segmentation is done on inter-stroke gaps
alone and gets the character count wrong routinely -- a writer who joins two
letters produces one group where the text says two, and one who pauses inside a
letter produces two where the text says one. Enrolling against a mis-aligned
label is worse than not enrolling at all, because the bad prototype then
outvotes the geometric one.

So the observed groups are aligned to the expected labels with a dynamic
program that can consume two groups for one label, and skip a label whose
evidence is missing. The bootstrap templates score the candidate pairings; they
are weak, but the target text narrows the search so far that weak scoring is
enough.

Allographs are kept rather than averaged. Most letters have more than one common
way of being written, and a mean of two shapes is a third shape that nobody
writes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .decode import dtw_distance
from .features import character_paths, character_trajectory, plane_basis
from .fusion import OrientationFilter, estimate_writing_plane
from .protocol import ProtocolError, parse_frame
from .segment import SegmenterConfig, StrokeSegmenter, group_strokes
from .templates import TemplateSet
from .timebase import TimebaseEstimator

#: Cost charged for consuming two observed groups as one label, and for
#: skipping an expected label. High enough that the aligner prefers a plain
#: one-to-one reading whenever that is defensible.
MERGE_PENALTY = 0.30
SKIP_PENALTY = 0.85

#: Most prototypes kept per label. Beyond a handful, extra allographs cost
#: matching time without adding coverage.
MAX_ALLOGRAPHS = 4

#: Two samples closer than this are the same allograph.
ALLOGRAPH_RADIUS = 0.22


@dataclass
class ObservedCharacter:
    """One segmentation group, ready to be scored against a label."""

    features: np.ndarray
    n_strokes: int


@dataclass
class Alignment:
    label: str
    features: np.ndarray
    n_strokes: int
    cost: float


def _score(observed: ObservedCharacter, label: str, templates: TemplateSet) -> float:
    """Cheapest distance from this group to any prototype of ``label``."""
    best = math.inf
    for template in templates.templates:
        if template.label != label:
            continue
        cost = dtw_distance(observed.features, template.features)
        best = min(best, cost)
    return best


def _merge(a: ObservedCharacter, b: ObservedCharacter) -> ObservedCharacter:
    return ObservedCharacter(
        features=np.vstack([a.features, b.features]),
        n_strokes=a.n_strokes + b.n_strokes,
    )


def align_characters(
    observed: list[ObservedCharacter],
    expected: str,
    templates: TemplateSet,
) -> list[Alignment]:
    """Map observed groups onto the letters of ``expected``.

    A Needleman-Wunsch style edit alignment over characters rather than over
    symbols, with three moves: take one group as one label, take two groups as
    one label, or accept that a label has no evidence and skip it. Splitting one
    group across two labels is *not* offered -- there is no principled place to
    cut a feature block, and a wrong cut trains two bad prototypes instead of
    one. Those labels get skipped instead and simply go un-enrolled.

    Returns one :class:`Alignment` per label that found evidence, in order.
    """
    labels = [c for c in expected.lower() if c.isalpha()]
    n, m = len(observed), len(labels)
    if n == 0 or m == 0:
        return []

    # cost[i][j] = best cost consuming i groups against j labels.
    cost = np.full((n + 1, m + 1), np.inf)
    back: dict[tuple[int, int], tuple[int, int, str]] = {}
    cost[0][0] = 0.0

    for j in range(1, m + 1):
        cost[0][j] = cost[0][j - 1] + SKIP_PENALTY
        back[(0, j)] = (0, j - 1, "skip")

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            label = labels[j - 1]

            take = cost[i - 1][j - 1] + _score(observed[i - 1], label, templates)
            if take < cost[i][j]:
                cost[i][j] = take
                back[(i, j)] = (i - 1, j - 1, "take")

            if i >= 2:
                merged = _merge(observed[i - 2], observed[i - 1])
                two = cost[i - 2][j - 1] + _score(merged, label, templates) + MERGE_PENALTY
                if two < cost[i][j]:
                    cost[i][j] = two
                    back[(i, j)] = (i - 2, j - 1, "merge")

            skip = cost[i][j - 1] + SKIP_PENALTY
            if skip < cost[i][j]:
                cost[i][j] = skip
                back[(i, j)] = (i, j - 1, "skip")

    # Walk the choices back from the corner.
    out: list[Alignment] = []
    i, j = n, m
    while (i, j) in back:
        pi, pj, move = back[(i, j)]
        label = labels[pj]
        if move == "take":
            group = observed[pi]
            out.append(Alignment(label, group.features, group.n_strokes, float(cost[i][j])))
        elif move == "merge":
            group = _merge(observed[pi], observed[pi + 1])
            out.append(Alignment(label, group.features, group.n_strokes, float(cost[i][j])))
        i, j = pi, pj

    out.reverse()
    return out


def cluster_allographs(
    samples: list[Alignment],
    max_keep: int = MAX_ALLOGRAPHS,
    radius: float = ALLOGRAPH_RADIUS,
) -> list[Alignment]:
    """Pick representative shapes for one label.

    Leader clustering on the pairwise distances, taking the most central sample
    as each cluster's representative. A medoid is an actual thing the writer
    wrote, which an average of several shapes is not.
    """
    if len(samples) <= 1:
        return list(samples)

    n = len(samples)
    distance = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            d = dtw_distance(samples[a].features, samples[b].features)
            if not math.isfinite(d):
                d = 1e6
            distance[a][b] = distance[b][a] = d

    remaining = set(range(n))
    kept: list[Alignment] = []

    while remaining and len(kept) < max_keep:
        # Most central of what is left.
        centre = min(remaining, key=lambda i: sum(distance[i][j] for j in remaining))
        kept.append(samples[centre])
        absorbed = {j for j in remaining if distance[centre][j] <= radius}
        remaining -= absorbed | {centre}

    return kept


def build_profile(
    alignments: list[Alignment],
    base: TemplateSet | None = None,
) -> TemplateSet:
    """Turn aligned samples into a template set.

    Letters the phrase did not cover keep their geometric prototype, so a short
    enrolment improves the alphabet rather than replacing most of it with
    nothing. That is also why ``base`` defaults to the builtin set: a profile
    that silently lost half the alphabet would be worse than no profile.
    """
    base = base if base is not None else TemplateSet.builtin()

    by_label: dict[str, list[Alignment]] = {}
    for item in alignments:
        by_label.setdefault(item.label, []).append(item)

    profile = TemplateSet()
    enrolled = set()

    for label, samples in by_label.items():
        for chosen in cluster_allographs(samples):
            profile.enrol(label, chosen.features, chosen.n_strokes)
            enrolled.add(label)

    for template in base.templates:
        if template.label not in enrolled:
            profile.templates.append(template)

    return profile


def observe_session(frames, config: SegmenterConfig | None = None) -> list[ObservedCharacter]:
    """Run the front half of the pipeline and return the character groups.

    Deliberately not reusing :class:`inkwell.pipeline.Pipeline`: that one
    decodes and injects as it goes, and enrolment wants the reconstructions
    before anything has been decided about them.
    """
    config = config or SegmenterConfig()
    timebase = TimebaseEstimator()
    fusion = OrientationFilter()
    segmenter = StrokeSegmenter(config)

    times: list[float] = []
    linear: list[np.ndarray] = []
    contact: list[bool] = []
    strokes = []

    for payload, arrival in frames:
        try:
            frame = parse_frame(payload)
        except ProtocolError:
            continue

        timing = timebase.observe(frame.tick0, frame.count, arrival)
        if timing.stale:
            continue
        sample_times = timing.sample_times(frame.count)

        for i in range(frame.count):
            fusion.update(frame.accel[i], frame.gyro[i], timing.period if times else 0.0)
            times.append(float(sample_times[i]))
            linear.append(fusion.linear_acceleration(frame.accel[i]))
            strokes.extend(
                segmenter.push(
                    float(frame.tip[i]), float(sample_times[i]), int(frame.tip_status[i])
                )
            )
            contact.append(segmenter.contact)

    strokes.extend(segmenter.flush())
    if not strokes:
        return []

    times_a = np.array(times)
    linear_a = np.array(linear)
    contact_a = np.array(contact)

    normal = np.array([0.0, 0.0, 1.0])
    if contact_a.any():
        estimated = estimate_writing_plane(linear_a[contact_a])
        if estimated is not None:
            normal = -estimated if estimated[2] < 0 else estimated

    e1, e2 = plane_basis(normal)
    grouped = group_strokes(strokes, config)

    out: list[ObservedCharacter] = []
    for group in grouped.characters():
        lo, hi = group[0].start, group[-1].end
        if hi - lo < 2 or hi > len(times_a):
            continue
        spans = [(s.start - lo, s.end - lo) for s in group]
        paths = character_trajectory(linear_a[lo:hi], times_a[lo:hi], spans, e1, e2, normal)
        features = character_paths(paths)
        if features.shape[0]:
            out.append(ObservedCharacter(features=features, n_strokes=len(group)))

    return out


#: Covers every letter at least once, in ordinary words rather than a pangram
#: nobody can write naturally.
ENROLMENT_PHRASE = "the quick brown fox jumps over a lazy dog"


def enroll(frames, expected: str, base: TemplateSet | None = None) -> TemplateSet:
    """End to end: frames plus the phrase that was written, out comes a profile."""
    base = base if base is not None else TemplateSet.builtin()
    observed = observe_session(frames)
    alignments = align_characters(observed, expected, base)
    return build_profile(alignments, base)
