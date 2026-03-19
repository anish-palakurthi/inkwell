import numpy as np
import pytest

from inkwell.protocol import TIP_STATUS_SETTLING
from inkwell.segment import (
    SegmenterConfig,
    StrokeSegmenter,
    TipBaseline,
    group_strokes,
    segment_session,
    tighten_for_writer,
)

RATE = 200.0


def make_session(spans, total=6.0, baseline=500.0, drift=0.0, press=400.0, noise=0.0, seed=0):
    n = int(total * RATE)
    times = np.arange(n) / RATE
    force = np.full(n, baseline) + np.linspace(0, drift, n)
    if noise:
        force = force + np.random.default_rng(seed).normal(0, noise, n)
    for start, stop in spans:
        force[int(start * RATE) : int(stop * RATE)] += press
    return force, times


def test_finds_strokes_at_the_right_times():
    force, times = make_session([(0.5, 0.7), (1.5, 1.8)])
    seg = segment_session(force, times)

    assert len(seg.strokes) == 2
    assert seg.strokes[0].start_time == pytest.approx(0.5, abs=0.02)
    assert seg.strokes[0].end_time == pytest.approx(0.7, abs=0.02)
    assert seg.strokes[1].duration == pytest.approx(0.3, abs=0.03)


def test_survives_a_drifting_baseline():
    """Absolute thresholds work on a bench and fail in a pocket."""
    force, times = make_session([(0.5, 0.7), (3.0, 3.2), (5.0, 5.2)], drift=300.0)
    seg = segment_session(force, times)

    assert len(seg.strokes) == 3


def test_survives_noise():
    force, times = make_session([(0.5, 0.7), (2.0, 2.3)], noise=15.0)
    seg = segment_session(force, times)

    assert len(seg.strokes) == 2


def test_taps_below_the_minimum_duration_are_discarded():
    force, times = make_session([(0.5, 0.505), (1.0, 1.2)])
    seg = segment_session(force, times)

    assert len(seg.strokes) == 1
    assert seg.strokes[0].duration == pytest.approx(0.2, abs=0.02)


def test_hysteresis_rejects_chatter():
    """A tip on rough paper crosses one threshold repeatedly; two do not."""
    n = int(3.0 * RATE)
    times = np.arange(n) / RATE
    force = np.full(n, 500.0)
    lo, hi = int(0.5 * RATE), int(1.5 * RATE)
    force[lo:hi] += 400.0
    # Ride the boundary: dips that clear the down threshold but not the up one.
    force[lo:hi:7] -= 190.0

    seg = segment_session(force, times)
    assert len(seg.strokes) == 1


def test_settling_status_suppresses_detection():
    force, times = make_session([(0.2, 0.4), (1.5, 1.7)])
    status = np.where(times < 1.0, TIP_STATUS_SETTLING, 0)

    seg = segment_session(force, times, status)

    assert len(seg.strokes) == 1
    assert seg.strokes[0].start_time > 1.0


def test_flush_keeps_a_stroke_still_in_progress():
    """Otherwise every session loses its final character."""
    force, times = make_session([(5.5, 6.0)], total=6.0)
    seg = segment_session(force, times)

    assert len(seg.strokes) == 1


def test_grouping_splits_characters_and_words():
    cfg = SegmenterConfig()
    force, times = make_session(
        [(0.5, 0.7), (0.75, 0.95), (1.5, 1.7), (3.0, 3.2)], total=5.0
    )
    seg = segment_session(force, times, config=cfg)

    assert len(seg.strokes) == 4
    # Gaps: 0.05 (same char), 0.55 (new char, same word), 1.3 (new word).
    assert len(seg.characters()) == 3
    assert len(seg.words()) == 2


def test_grouping_of_nothing_is_empty():
    seg = group_strokes([])
    assert seg.strokes == [] and seg.characters() == [] and seg.words() == []


def test_config_rejects_inverted_hysteresis():
    with pytest.raises(ValueError, match="hysteresis"):
        SegmenterConfig(down_threshold=50.0, up_threshold=90.0)


def test_config_rejects_word_gap_below_char_gap():
    with pytest.raises(ValueError, match="word_gap"):
        SegmenterConfig(char_gap_s=0.5, word_gap_s=0.3)


def test_baseline_falls_fast_and_rises_slowly():
    baseline = TipBaseline(tau_s=3.0)
    baseline.update(500.0, 0.0)

    baseline.update(300.0, 0.005)
    assert baseline.value == pytest.approx(300.0)

    baseline.update(900.0, 0.005)
    assert baseline.value < 305.0


def test_streaming_and_batch_agree():
    force, times = make_session([(0.5, 0.7), (1.5, 1.9), (2.4, 2.6)])

    streamed = StrokeSegmenter()
    out = []
    for f, t in zip(force, times, strict=True):
        out.extend(streamed.push(float(f), float(t)))
    out.extend(streamed.flush())

    assert [(s.start, s.end) for s in out] == [
        (s.start, s.end) for s in segment_session(force, times).strokes
    ]


def test_writer_calibration_needs_enough_data():
    cfg = SegmenterConfig()
    assert tighten_for_writer(cfg, np.array([0.1, 0.2])) is cfg


def test_writer_calibration_separates_two_modes(rng):
    gaps = np.concatenate([rng.normal(0.12, 0.02, 200), rng.normal(0.8, 0.08, 60)])
    tuned = tighten_for_writer(SegmenterConfig(), gaps)

    assert tuned.char_gap_s < tuned.word_gap_s
    assert 0.1 < tuned.char_gap_s < 0.9
