import numpy as np
import pytest

from inkwell.enroll import (
    ENROLMENT_PHRASE,
    Alignment,
    ObservedCharacter,
    align_characters,
    build_profile,
    cluster_allographs,
    enroll,
    observe_session,
)
from inkwell.pipeline import Pipeline, run_session
from inkwell.synth import PenConfig, SyntheticPen
from inkwell.templates import TemplateSet


@pytest.fixture(scope="module")
def writer():
    """A consistent simulated hand, distinct from the library defaults."""
    return PenConfig(drop_rate=0.0, tilt_deg=55.0, stroke_base_s=0.18, wobble_deg=2.0)


@pytest.fixture(scope="module")
def profile(writer):
    return enroll(SyntheticPen(writer, seed=21).stream(ENROLMENT_PHRASE), ENROLMENT_PHRASE)


def test_enrolment_phrase_covers_the_alphabet():
    assert len({c for c in ENROLMENT_PHRASE if c.isalpha()}) == 26


def test_observe_session_finds_characters(writer):
    observed = observe_session(SyntheticPen(writer, seed=21).stream("hello"))
    assert len(observed) == 5
    assert all(o.features.shape[0] > 0 for o in observed)


def test_alignment_maps_groups_to_labels(writer):
    observed = observe_session(SyntheticPen(writer, seed=21).stream(ENROLMENT_PHRASE))
    aligned = align_characters(observed, ENROLMENT_PHRASE, TemplateSet.builtin())

    expected = [c for c in ENROLMENT_PHRASE if c.isalpha()]
    assert len(aligned) == len(expected)
    assert [a.label for a in aligned] == expected


def test_alignment_is_order_preserving(writer):
    observed = observe_session(SyntheticPen(writer, seed=7).stream("cat"))
    aligned = align_characters(observed, "cat", TemplateSet.builtin())
    assert [a.label for a in aligned] == ["c", "a", "t"]


def test_alignment_skips_labels_with_no_evidence():
    """Fewer groups than letters must not shift every later label by one."""
    templates = TemplateSet.builtin()
    o_template = next(t for t in templates.templates if t.label == "o")
    observed = [ObservedCharacter(o_template.features, o_template.n_strokes)]

    aligned = align_characters(observed, "xoy", templates)

    assert len(aligned) <= 1
    if aligned:
        assert aligned[0].label == "o"


def test_alignment_of_nothing_is_empty():
    assert align_characters([], "abc", TemplateSet.builtin()) == []
    assert align_characters([ObservedCharacter(np.zeros((4, 4)), 1)], "", TemplateSet.builtin()) == []


def test_clustering_keeps_one_sample_as_is():
    sample = Alignment("a", np.zeros((10, 4)), 1, 0.0)
    assert cluster_allographs([sample]) == [sample]


def test_clustering_collapses_near_duplicates():
    base = np.random.default_rng(0).normal(size=(20, 4))
    samples = [Alignment("a", base + np.random.default_rng(i).normal(0, 0.001, base.shape), 1, 0.0)
               for i in range(5)]

    assert len(cluster_allographs(samples)) == 1


def test_clustering_keeps_genuinely_different_shapes():
    rng = np.random.default_rng(1)
    samples = [Alignment("a", rng.normal(size=(20, 4)) * 5, 1, 0.0) for _ in range(4)]

    assert len(cluster_allographs(samples)) > 1


def test_clustering_respects_the_cap():
    rng = np.random.default_rng(2)
    samples = [Alignment("a", rng.normal(size=(20, 4)) * 5, 1, 0.0) for _ in range(12)]

    assert len(cluster_allographs(samples, max_keep=3)) <= 3


def test_profile_keeps_geometry_for_uncovered_letters():
    """A short phrase must improve the alphabet, not delete most of it."""
    templates = TemplateSet.builtin()
    a_template = next(t for t in templates.templates if t.label == "a")
    aligned = [Alignment("a", a_template.features, a_template.n_strokes, 0.0)]

    profile = build_profile(aligned, templates)

    assert profile.labels == templates.labels  # still 26
    assert len(profile) >= len(templates) - 1


def test_enrolment_covers_the_alphabet(profile):
    assert len(profile.labels) == 26


def test_enrolment_improves_recognition_for_that_writer(writer, profile):
    """The point of the whole module, measured on a held-out session.

    Enrolment is scored on a different noise seed from the one it trained on,
    so this is not the profile recognising its own input.
    """
    def accuracy(templates):
        hits = total = 0
        for text in ("hello world", "the cat", "look at me"):
            decoded = run_session(
                SyntheticPen(writer, seed=33).stream(text), Pipeline(templates=templates)
            ).text
            expected = text.replace(" ", "")
            got = decoded.replace(" ", "").ljust(len(expected))
            for a, b in zip(expected, got, strict=False):
                total += 1
                hits += a == b
        return hits / total

    geometric = accuracy(TemplateSet.builtin())
    enrolled = accuracy(profile)

    assert enrolled > geometric + 0.10


def test_profile_round_trips_through_disk(tmp_path, profile):
    path = tmp_path / "writer.json"
    profile.save(path)
    loaded = TemplateSet.load(path)

    assert len(loaded) == len(profile)
    assert loaded.labels == profile.labels
    np.testing.assert_allclose(loaded.templates[0].features, profile.templates[0].features)


def test_alignment_cost_is_per_character_not_cumulative(writer):
    """Regression: the walk-back stored the running DP total.

    Every later character then looked worse than the one before it purely
    because it came later, the coverage report flagged the whole alphabet as
    weak, and the adaptive gate would have rejected everything.
    """
    observed = observe_session(SyntheticPen(writer, seed=21).stream(ENROLMENT_PHRASE))
    aligned = align_characters(observed, ENROLMENT_PHRASE, TemplateSet.builtin())

    costs = [a.cost for a in aligned]
    assert all(c >= 0 for c in costs)
    # A cumulative total would be monotonically nondecreasing across 33 letters.
    assert not all(b >= a for a, b in zip(costs, costs[1:], strict=False))
    assert max(costs) < 3.0


def test_coverage_report_identifies_letters(writer):
    from inkwell.enroll import enroll_with_report

    profile, report = enroll_with_report(
        SyntheticPen(writer, seed=21).stream(ENROLMENT_PHRASE), ENROLMENT_PHRASE
    )

    assert report.covered == 26
    assert len(report.coverage) == 26
    # Some letters come out better than others, or the report says nothing.
    costs = [c.mean_cost for c in report.coverage if c.samples]
    assert max(costs) > min(costs)
    assert "letters enrolled" in report.summary()


def test_coverage_report_flags_uncovered_letters():
    from inkwell.enroll import report_coverage

    profile = TemplateSet.builtin()
    aligned = [Alignment("a", np.zeros((10, 4)), 1, 0.1)]
    report = report_coverage(aligned, profile)

    assert report.covered == 1
    assert "b" in report.weak_labels
    assert "a" not in report.weak_labels


def test_adaptive_profile_requires_both_gates():
    """Learning from your own output reinforces your own errors."""
    from inkwell.enroll import AdaptiveProfile

    templates = TemplateSet.builtin()
    adaptive = AdaptiveProfile(templates)
    features = np.random.default_rng(0).normal(size=(48, 4)) * 3

    # Confident but the word was not a real word.
    assert not adaptive.offer("a", features, 1, cost=0.05, word_in_lexicon=False)
    # Real word but the shape did not match well.
    assert not adaptive.offer("a", features, 1, cost=0.9, word_in_lexicon=True)
    # Both.
    assert adaptive.offer("a", features, 1, cost=0.05, word_in_lexicon=True)
    assert adaptive.accepted == 1
    assert adaptive.rejected == 2


def test_adaptive_profile_rejects_near_duplicates():
    from inkwell.enroll import AdaptiveProfile

    templates = TemplateSet.builtin()
    adaptive = AdaptiveProfile(templates)
    existing = next(t for t in templates.templates if t.label == "o")

    assert not adaptive.offer(
        "o", existing.features.copy(), existing.n_strokes, cost=0.01, word_in_lexicon=True
    )


def test_adaptive_profile_respects_the_cap():
    from inkwell.enroll import AdaptiveProfile

    rng = np.random.default_rng(3)
    templates = TemplateSet()
    adaptive = AdaptiveProfile(templates, max_prototypes=3)

    accepted = sum(
        adaptive.offer("a", rng.normal(size=(48, 4)) * 5, 1, cost=0.01, word_in_lexicon=True)
        for _ in range(10)
    )
    assert accepted <= 3
    assert sum(1 for t in templates.templates if t.label == "a") <= 3
