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
