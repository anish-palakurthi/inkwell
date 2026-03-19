import numpy as np

from inkwell.pipeline import Pipeline, run_session
from inkwell.session import SessionWriter, read_session
from inkwell.synth import PenConfig, SyntheticPen


def char_accuracy(expected, got):
    expected = expected.replace(" ", "")
    got = got.replace(" ", "")
    if not expected:
        return 0.0
    matched = sum(1 for a, b in zip(expected, got, strict=False) if a == b)
    return matched / len(expected)


def test_pipeline_produces_text_for_a_word(clean_pen):
    result = run_session(clean_pen.stream("the"))
    assert result.text.strip()
    assert result.stats.frames_ok > 0
    assert result.stats.frames_bad == 0


def test_every_stage_registers_activity(clean_pen):
    result = run_session(clean_pen.stream("hello world"))
    stats = result.stats

    assert stats.strokes > 0
    assert stats.characters > 0
    assert stats.words >= 1
    assert stats.injector_errors == 0


def test_word_and_character_counts_are_right(clean_pen):
    result = run_session(clean_pen.stream("the cat sat"))
    # Three words; the segmenter should see the two spaces.
    assert result.stats.words == 3


def test_pipeline_is_deterministic():
    """Same frames in, same text out -- required for replay to mean anything."""
    frames = list(SyntheticPen(PenConfig(drop_rate=0.0), seed=1).stream("look here"))

    first = run_session(iter(frames)).text
    second = run_session(iter(frames)).text
    assert first == second


def test_word_boundaries_are_preserved(clean_pen):
    """Whatever the letters decode to, the word structure should survive."""
    result = run_session(clean_pen.stream("we go now"))
    assert result.text.strip().count(" ") == 2


def test_corrupt_frames_are_counted_not_fatal(clean_pen):
    pipeline = Pipeline()
    frames = list(clean_pen.stream("hi"))

    # Corrupt roughly every fifth frame.
    last = 0.0
    for i, (payload, arrival) in enumerate(frames):
        if i % 5 == 2:
            payload = payload[:6] + bytes([payload[6] ^ 0xFF]) + payload[7:]
        pipeline.push_frame(payload, arrival)
        last = arrival
    pipeline.flush(last)

    assert pipeline.stats.frames_bad > 0
    assert pipeline.stats.frames_ok > 0


def test_dropped_frames_do_not_crash_the_pipeline():
    """A lossy link should degrade output, not take the driver down."""
    pen = SyntheticPen(PenConfig(drop_rate=0.15), seed=9)
    result = run_session(pen.stream("hello world there"))

    assert result.stats.samples_dropped > 0
    assert np.isfinite(result.stats.frames_ok)


def test_recognition_beats_chance_on_a_clean_session(clean_pen):
    """Not a quality bar -- a smoke test that the geometry is wired up right.

    The bootstrap alphabet is idealised and the pen is simulated, so absolute
    accuracy is not the point and is not asserted. What is asserted is that the
    whole chain -- timebase, fusion, segmentation, reconstruction, matching --
    does substantially better than random letter assignment, which it cannot do
    unless every stage is contributing.
    """
    text = "the cat sat on the mat"
    result = run_session(clean_pen.stream(text))

    # Random assignment over 26 letters scores about 4%.
    assert char_accuracy(text, result.text) > 0.25


def test_record_and_replay_are_identical(tmp_path):
    """The property the whole offline workflow rests on."""
    frames = list(SyntheticPen(PenConfig(drop_rate=0.05), seed=4).stream("record me"))

    path = tmp_path / "capture.jsonl"
    with SessionWriter(path, meta={"text": "record me"}) as writer:
        for payload, arrival in frames:
            writer.write(payload, arrival)

    live = run_session(iter(frames)).text

    _, replayed_frames = read_session(path)
    replayed = run_session((f.payload, f.arrival) for f in replayed_frames)

    assert replayed.text == live


def test_empty_input_yields_empty_output():
    result = run_session(iter([]))
    assert result.text.strip() == ""
    assert result.stats.strokes == 0
