import math

import numpy as np
import pytest

from inkwell.decode import (
    CharacterMatcher,
    CharCandidate,
    Lexicon,
    decode_word,
    default_lexicon,
    dtw_distance,
)
from inkwell.templates import TemplateSet


def test_dtw_of_identical_sequences_is_zero():
    seq = np.random.default_rng(0).normal(size=(30, 4))
    assert dtw_distance(seq, seq) == pytest.approx(0.0, abs=1e-9)


def test_dtw_tolerates_time_warping():
    """Same shape, different speed, should stay close."""
    base = np.stack([np.linspace(0, 1, 40), np.zeros(40), np.ones(40), np.zeros(40)], axis=1)
    stretched_idx = (np.linspace(0, 1, 40) ** 1.7 * 39).astype(int)
    warped = base[stretched_idx]

    assert dtw_distance(base, warped) < 0.05


def test_dtw_separates_different_shapes():
    line = np.stack([np.linspace(0, 1, 40), np.zeros(40)], axis=1)
    curve = np.stack([np.linspace(0, 1, 40), np.sin(np.linspace(0, np.pi, 40))], axis=1)

    same = dtw_distance(line, line)
    different = dtw_distance(line, curve)
    assert different > same + 0.1


def test_dtw_of_empty_is_infinite():
    assert dtw_distance(np.zeros((0, 4)), np.ones((5, 4))) == math.inf


def test_matcher_recognises_its_own_templates_under_noise(rng):
    templates = TemplateSet.builtin()
    matcher = CharacterMatcher(templates)

    hits = 0
    for template in templates.templates:
        noisy = template.features + rng.normal(0, 0.03, template.features.shape)
        ranked = matcher.rank(noisy, template.n_strokes, top_k=1)
        hits += bool(ranked and ranked[0].label == template.label)

    assert hits >= 24  # out of 26


def test_matcher_falls_back_when_stroke_count_matches_nothing():
    templates = TemplateSet.builtin()
    matcher = CharacterMatcher(templates)
    o_template = next(t for t in templates.templates if t.label == "o")

    # No prototype has 9 strokes; it must still return something.
    ranked = matcher.rank(o_template.features, n_strokes=9, top_k=3)
    assert ranked


def test_matcher_empty_features_give_no_candidates():
    matcher = CharacterMatcher(TemplateSet.builtin())
    assert matcher.rank(np.zeros((0, 4)), 1) == []


def test_lexicon_membership():
    lex = Lexicon(["the", "cat", "cats"])
    assert len(lex) == 3

    node = lex
    for ch in "cat":
        node = node.walk(ch)
        assert node is not None
    assert node.is_word

    assert node.walk("s").is_word  # "cats"
    assert lex.walk("x") is None


def _candidates(*rows):
    """Each row is (label, cost) pairs for one character position."""
    return [[CharCandidate(label=lab, cost=cost) for lab, cost in row] for row in rows]


def test_decode_prefers_a_lexicon_word_over_a_non_word():
    lex = Lexicon(["cat"])
    candidates = _candidates(
        [("c", 0.1), ("o", 0.12)],
        [("a", 0.1), ("o", 0.11)],
        [("t", 0.1), ("l", 0.12)],
    )

    best = decode_word(candidates, lex)[0]
    assert best.text == "cat"
    assert best.in_lexicon


def test_decode_still_emits_out_of_vocabulary_words():
    """People write names and identifiers; a decoder that cannot is useless."""
    lex = Lexicon(["cat"])
    # Strong, unambiguous evidence for a non-word.
    candidates = _candidates(
        [("x", 0.01)],
        [("y", 0.01)],
        [("z", 0.01)],
    )

    best = decode_word(candidates, lex)[0]
    assert best.text == "xyz"
    assert not best.in_lexicon


def test_decode_lets_evidence_override_the_lexicon():
    lex = Lexicon(["cat", "cot"])
    # 'a' clearly beats 'o' at the middle position.
    candidates = _candidates(
        [("c", 0.05)],
        [("a", 0.05), ("o", 0.9)],
        [("t", 0.05)],
    )

    assert decode_word(candidates, lex)[0].text == "cat"


def test_decode_of_nothing_is_empty():
    assert decode_word([]) == []


def test_default_lexicon_has_common_words():
    lex = default_lexicon()
    for word in ("the", "and", "you", "work"):
        node = lex
        for ch in word:
            node = node.walk(ch)
        assert node.is_word


def test_beam_width_is_respected():
    lex = Lexicon([])
    # Many candidates per position; the beam must not blow up.
    rows = [[("a", 0.1), ("b", 0.2), ("c", 0.3), ("d", 0.4)] for _ in range(6)]
    results = decode_word(_candidates(*rows), lex, beam_width=5)
    assert len(results) <= 5


def _feature_builder(labels, templates):
    """build_features over a synthetic stroke sequence of known characters."""
    blocks = []
    for label in labels:
        template = next(t for t in templates.templates if t.label == label)
        blocks.append((template.features, template.n_strokes))

    # Lay the characters out as a flat stroke sequence.
    spans = []
    at = 0
    for _, n in blocks:
        spans.append((at, at + n))
        at += n
    total = at

    def build(i, j):
        chosen = [b for b, (lo, hi) in zip(blocks, spans, strict=True) if lo >= i and hi <= j]
        if not chosen:
            return np.zeros((0, 4))
        return np.vstack([f for f, _ in chosen])

    return build, total


def test_segmented_decode_recovers_a_word():
    from inkwell.decode import decode_segmented

    templates = TemplateSet.builtin()
    matcher = CharacterMatcher(templates)
    build, total = _feature_builder("cat", templates)

    results = decode_segmented(build, total, matcher, Lexicon(["cat"]))

    assert results
    assert results[0].text == "cat"
    assert results[0].in_lexicon


def test_segmented_decode_of_nothing_is_empty():
    from inkwell.decode import decode_segmented

    matcher = CharacterMatcher(TemplateSet.builtin())
    assert decode_segmented(lambda i, j: np.zeros((0, 4)), 0, matcher) == []


def test_segmented_decode_charges_per_stroke_not_per_character():
    """Otherwise the search collapses every word to the coarsest split.

    A flat per-character cost means a segmentation pays one term per character,
    so emitting fewer characters is cheaper regardless of fit, and the search
    walks straight to the merge that swallows the most strokes.
    """
    from inkwell.decode import decode_segmented

    templates = TemplateSet.builtin()
    matcher = CharacterMatcher(templates)
    build, total = _feature_builder("lll", templates)

    results = decode_segmented(build, total, matcher, Lexicon([]))

    assert results
    # Three one-stroke l's must not be read as one character.
    assert len(results[0].text) > 1
