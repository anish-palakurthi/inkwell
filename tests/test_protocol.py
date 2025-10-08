import numpy as np
import pytest

from inkwell.protocol import (
    ACCEL_FS_G,
    FLAG_BUTTON,
    FLAG_CHARGING,
    MAX_SAMPLES_PER_FRAME,
    PROTOCOL_VERSION,
    TIP_STATUS_SETTLING,
    ProtocolError,
    build_frame,
    crc8,
    frame_size,
    parse_frame,
)


def _sample_block(n, rng):
    return (
        rng.normal(0, 0.5, (n, 3)),
        rng.normal(0, 40.0, (n, 3)),
        rng.integers(0, 4096, n),
    )


def test_roundtrip_preserves_fields(rng):
    accel, gyro, tip = _sample_block(12, rng)
    payload = build_frame(1234, accel, gyro, tip, battery=77, flags=FLAG_BUTTON | FLAG_CHARGING)
    frame = parse_frame(payload)

    assert frame.count == 12
    assert frame.tick0 == 1234
    assert frame.battery == 77
    assert frame.button and frame.charging
    assert frame.version == PROTOCOL_VERSION
    np.testing.assert_array_equal(frame.tip, tip)


def test_roundtrip_is_accurate_to_one_lsb(rng):
    accel, gyro, tip = _sample_block(8, rng)
    frame = parse_frame(build_frame(0, accel, gyro, tip))

    # Quantisation is one LSB of the full-scale range, nothing worse.
    assert np.max(np.abs(frame.accel - accel)) < ACCEL_FS_G / 32768 * 1.01
    assert np.max(np.abs(frame.gyro - gyro)) < 2000.0 / 32768 * 1.01


def test_frame_size_matches_declaration(rng):
    for n in (1, 5, MAX_SAMPLES_PER_FRAME):
        accel, gyro, tip = _sample_block(n, rng)
        assert len(build_frame(0, accel, gyro, tip)) == frame_size(n)


def test_tick_wraps_rather_than_overflowing(rng):
    accel, gyro, tip = _sample_block(2, rng)
    assert parse_frame(build_frame(65536 + 5, accel, gyro, tip)).tick0 == 5


def test_tip_status_survives_the_packing(rng):
    accel, gyro, tip = _sample_block(4, rng)
    status = np.array([TIP_STATUS_SETTLING, 0, TIP_STATUS_SETTLING, 0])
    frame = parse_frame(build_frame(0, accel, gyro, tip, tip_status=status))

    np.testing.assert_array_equal(frame.tip_status, status)
    np.testing.assert_array_equal(frame.tip, tip)
    assert frame.tip_settling


def test_saturated_readings_clip_instead_of_wrapping(rng):
    _, gyro, tip = _sample_block(3, rng)
    accel = np.full((3, 3), 500.0)  # far past full scale
    frame = parse_frame(build_frame(0, accel, gyro, tip))

    # The wrong behaviour here is a sign flip, which reads as the pen suddenly
    # accelerating hard in the opposite direction.
    assert np.all(frame.accel > 0)
    assert np.all(frame.accel <= ACCEL_FS_G)


def test_crc_detects_a_single_flipped_bit(rng):
    accel, gyro, tip = _sample_block(6, rng)
    payload = bytearray(build_frame(0, accel, gyro, tip))
    payload[10] ^= 0x01

    with pytest.raises(ProtocolError, match="crc"):
        parse_frame(bytes(payload))


def test_crc8_is_stable():
    assert crc8(b"") == 0
    assert crc8(b"123456789") == 0xF4


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b[:4], "too short"),
        (lambda b: bytes([0x00]) + b[1:], "magic"),
        (lambda b: b[:-1], "declares"),
    ],
)
def test_malformed_frames_raise_protocol_error(mutate, message, rng):
    accel, gyro, tip = _sample_block(4, rng)
    payload = build_frame(0, accel, gyro, tip)

    with pytest.raises(ProtocolError, match=message):
        parse_frame(mutate(payload))


def test_unsupported_version_is_rejected(rng):
    accel, gyro, tip = _sample_block(2, rng)
    payload = build_frame(0, accel, gyro, tip, version=PROTOCOL_VERSION + 1)

    with pytest.raises(ProtocolError, match="version"):
        parse_frame(payload)


def test_oversized_frame_is_rejected(rng):
    accel, gyro, tip = _sample_block(MAX_SAMPLES_PER_FRAME + 1, rng)
    with pytest.raises(ValueError):
        build_frame(0, accel, gyro, tip)
