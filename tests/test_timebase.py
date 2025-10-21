import numpy as np
import pytest

from inkwell.timebase import MIN_FRAMES_FOR_FIT, TimebaseEstimator


def _feed(est, n_frames, true_rate, count=12, start=1000.0, rng=None, jitter=0.006):
    """Push n_frames of well-formed traffic. Returns the last FrameTiming."""
    tick = 0
    timing = None
    for _ in range(n_frames):
        produced = start + tick / true_rate
        arrival = produced + 0.004 + (rng.exponential(jitter) if rng is not None else 0.0)
        timing = est.observe(tick % 65536, count, arrival)
        tick += count
    return timing


def test_recovers_crystal_skew_without_bias():
    """The estimate is noisy but centred, which is the property that matters.

    A single run lands within roughly +/- 35 ppm of the truth and that spread
    does not shrink with more traffic, because the fit window is capped and
    simply slides. Averaged over seeds it sits on the true value. Thirty-odd ppm
    is a nanosecond across a stroke, so the noise is irrelevant to segmentation;
    what would be a real defect is a systematic offset, and that is what this
    pins down.
    """
    estimates = []
    for seed in range(24):
        est = TimebaseEstimator()
        _feed(est, 300, 200.0 * (1 + 42e-6), rng=np.random.default_rng(seed))
        estimates.append(est.skew_ppm)

    assert np.mean(estimates) == pytest.approx(42.0, abs=8.0)
    assert np.std(estimates) < 30.0
    assert max(abs(e - 42.0) for e in estimates) < 60.0


def test_rate_estimate_stays_near_nominal(rng):
    est = TimebaseEstimator()
    _feed(est, 300, 200.0 * (1 + 42e-6), rng=rng)

    assert est.rate == pytest.approx(200.0, rel=1e-3)


def test_one_sided_delay_does_not_bias_the_rate(rng):
    """The whole reason for fitting the lower envelope rather than the cloud."""
    est = TimebaseEstimator()
    # Heavy, strictly positive delay. An ordinary least-squares fit is dragged
    # by this; the envelope fit should not be.
    _feed(est, 400, 200.0, rng=rng, jitter=0.05)

    assert abs(est.skew_ppm) < 120.0


def test_is_not_confident_before_it_has_evidence():
    est = TimebaseEstimator()
    timing = _feed(est, MIN_FRAMES_FOR_FIT - 2, 200.0)

    assert not timing.confident
    assert est.rate == pytest.approx(200.0)


def test_becomes_confident_with_enough_frames(rng):
    est = TimebaseEstimator()
    timing = _feed(est, 60, 200.0, rng=rng)

    assert timing.confident


def test_tick_wrap_is_continuous(rng):
    est = TimebaseEstimator()
    tick = 65536 - 60
    last_time = None
    start = 500.0

    for i in range(20):
        arrival = start + i * 12 / 200.0
        timing = est.observe(tick % 65536, 12, arrival)
        if last_time is not None:
            # A mishandled wrap shows up as the timeline jumping backwards by
            # five minutes, which is the whole failure this guards.
            assert timing.start_time > last_time
        last_time = timing.start_time
        tick += 12

    assert est.resets_seen == 0


def test_dropped_frames_are_reported_not_smoothed():
    est = TimebaseEstimator()
    est.observe(0, 12, 1000.0)
    # Skip 36 ticks of traffic.
    timing = est.observe(48, 12, 1000.24)

    assert timing.dropped_before == 36
    assert est.frames_dropped == 1


def test_no_drop_reported_for_contiguous_frames():
    est = TimebaseEstimator()
    est.observe(0, 12, 1000.0)
    timing = est.observe(12, 12, 1000.06)

    assert timing.dropped_before == 0


def test_device_reboot_resets_the_estimate(rng):
    est = TimebaseEstimator()
    _feed(est, 60, 200.0, rng=rng)

    # Counter restarts near zero, far enough back to be a reboot rather than a
    # late notification.
    timing = est.observe(3, 12, 2000.0)

    assert timing.reset
    assert est.resets_seen == 1
    assert not timing.confident


def test_late_notification_is_flagged_stale_and_changes_nothing(rng):
    est = TimebaseEstimator()
    _feed(est, 40, 200.0, rng=rng)
    rate_before = est.rate

    # 40 frames of 12 puts us at tick 480. Re-offering tick 444 is inside the
    # reorder tolerance, so it is a late notification rather than a reboot.
    stale = est.observe(444, 12, 1005.0)

    assert stale.stale
    assert stale.dropped_before == 0
    assert est.rate == rate_before


def test_sample_times_are_evenly_spaced():
    est = TimebaseEstimator()
    timing = est.observe(0, 12, 1000.0)
    times = timing.sample_times(12)

    assert times.shape == (12,)
    np.testing.assert_allclose(np.diff(times), timing.period)


def test_absurd_skew_is_rejected_as_a_bad_window():
    est = TimebaseEstimator(max_skew_ppm=50.0)
    # A rate 5% off nominal is not a crystal, it is a broken window.
    _feed(est, 80, 210.0)

    assert abs(est.skew_ppm) <= 50.0


def test_zero_count_is_rejected():
    est = TimebaseEstimator()
    with pytest.raises(ValueError):
        est.observe(0, 0, 1000.0)
