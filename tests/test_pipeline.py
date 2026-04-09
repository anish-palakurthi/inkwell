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


def test_plane_is_estimated_from_pen_down_samples_only():
    """Regression: pen-up arcs made the plane estimator refuse every window.

    The estimator looks for the plane the tip moves in and refuses when the
    motion is too three-dimensional to have one. Pen-up motion is exactly that
    -- the tip arcs off the page between strokes -- so feeding it every sample
    made it reject almost everything, and a rejection leaves the previous normal
    standing. The pipeline went on using a stale plane while looking like it was
    tracking one, which on a tilted surface shears every letter.
    """
    import numpy as np

    from inkwell.fusion import OrientationFilter, estimate_writing_plane
    from inkwell.protocol import parse_frame
    from inkwell.segment import StrokeSegmenter
    from inkwell.timebase import TimebaseEstimator

    pen = SyntheticPen(PenConfig(drop_rate=0.0), seed=3)
    timebase = TimebaseEstimator()
    fusion = OrientationFilter()
    segmenter = StrokeSegmenter()

    linear, contact = [], []
    for payload, arrival in pen.stream("hello world"):
        frame = parse_frame(payload)
        timing = timebase.observe(frame.tick0, frame.count, arrival)
        times = timing.sample_times(frame.count)
        for i in range(frame.count):
            fusion.update(frame.accel[i], frame.gyro[i], timing.period if linear else 0.0)
            linear.append(fusion.linear_acceleration(frame.accel[i]))
            segmenter.push(float(frame.tip[i]), float(times[i]), int(frame.tip_status[i]))
            contact.append(segmenter.contact)

    linear = np.array(linear)
    contact = np.array(contact)

    # Some of the session is genuinely pen-up, or this test proves nothing.
    assert 0.2 < contact.mean() < 0.9

    # Mixing pen-up motion in defeats the estimator...
    assert estimate_writing_plane(linear[-256:]) is None

    # ...and restricting to contact recovers the surface.
    normal = estimate_writing_plane(linear[contact][-256:])
    assert normal is not None
    if normal[2] < 0:
        normal = -normal
    assert np.degrees(np.arccos(abs(float(np.dot(normal, [0, 0, 1.0]))))) < 10.0


def test_hop_reconstruction_recovers_the_lift():
    """The out-of-plane axis is the only physics check available on a hop."""
    import numpy as np

    from inkwell.features import plane_basis, reconstruct_hop
    from inkwell.fusion import OrientationFilter
    from inkwell.protocol import parse_frame
    from inkwell.segment import segment_session
    from inkwell.timebase import TimebaseEstimator

    pen = SyntheticPen(PenConfig(drop_rate=0.0), seed=3)
    timebase = TimebaseEstimator()
    fusion = OrientationFilter()
    times_l, linear_l, force_l, status_l = [], [], [], []

    for payload, arrival in pen.stream("it is"):
        frame = parse_frame(payload)
        timing = timebase.observe(frame.tick0, frame.count, arrival)
        times = timing.sample_times(frame.count)
        for i in range(frame.count):
            fusion.update(frame.accel[i], frame.gyro[i], timing.period if times_l else 0.0)
            times_l.append(times[i])
            linear_l.append(fusion.linear_acceleration(frame.accel[i]))
            force_l.append(frame.tip[i])
            status_l.append(frame.tip_status[i])

    times_a = np.array(times_l)
    linear_a = np.array(linear_l)
    seg = segment_session(np.array(force_l), times_a, np.array(status_l))

    normal = np.array([0.0, 0.0, 1.0])
    e1, e2 = plane_basis(normal, np.array([1.0, 0.0, 0.0]))

    confirmed = []
    for a, b in zip(seg.strokes, seg.strokes[1:], strict=False):
        if b.start - a.end < 4:
            continue
        hop = reconstruct_hop(linear_a[a.end : b.start], times_a[a.end : b.start], e1, e2, normal)
        assert hop.valid, hop.reason
        if hop.confirmed:
            confirmed.append(hop)

    # The long between-character hops should confirm, at a believable height.
    assert confirmed
    for hop in confirmed:
        assert 0.0005 < hop.lift < 0.030


def test_impossible_hops_are_rejected():
    """A drift excursion must not silently deform the character."""
    import numpy as np

    from inkwell.features import plane_basis, reconstruct_hop

    normal = np.array([0.0, 0.0, 1.0])
    e1, e2 = plane_basis(normal, np.array([1.0, 0.0, 0.0]))

    # A constant acceleration would not do here: the zero-velocity anchoring
    # removes one exactly. This is a genuine rest-to-rest move, just an
    # enormous one -- 15 cm of travel between two strokes of one character.
    duration = 0.3
    times = np.linspace(0, duration, 60)
    velocity = 1.0 * np.sin(np.pi * times / duration) ** 2
    accel = np.zeros((60, 3))
    accel[:, 0] = np.gradient(velocity, times)

    hop = reconstruct_hop(accel, times, e1, e2, normal)
    assert not hop.valid
    assert "travel" in hop.reason
