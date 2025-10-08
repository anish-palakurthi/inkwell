"""Wire format for the stylus BLE notify characteristic.

The pen streams from a 6-axis IMU plus a tip force sensor. Everything is packed
into whatever fits one notification at the negotiated MTU, so a frame carries a
short header and then as many whole samples as will fit.

Frame layout, little-endian throughout::

    offset  size  field
    0       1     magic_version   high nibble 0xA, low nibble protocol version
    1       1     flags           see FLAG_* below
    2       2     tick0           device tick of the first sample, wraps at 2**16
    4       1     battery         percent, 0..100
    5       1     count           samples in this frame
    6       14*n  samples
    6+14n   1     crc8            CRC-8/ATM over bytes 0 .. 6+14n-1

One sample, 14 bytes::

    int16 ax, ay, az    accelerometer, full scale +/- 16 g
    int16 gx, gy, gz    gyroscope, full scale +/- 2000 deg/s
    uint16 tip          low 12 bits force ADC, high 4 bits sensor status

Samples inside a frame are always consecutive ticks. The device never emits a
frame with an internal gap; when it drops data under load it drops whole frames,
which is what :mod:`inkwell.timebase` reconstructs against.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0xA
PROTOCOL_VERSION = 3

HEADER_SIZE = 6
SAMPLE_SIZE = 14
CRC_SIZE = 1

#: Nominal sample rate. The device crystal is not disciplined, so treat this as
#: a starting guess rather than the truth -- see :mod:`inkwell.timebase`.
NOMINAL_RATE_HZ = 200.0

FLAG_BUTTON = 0x01
FLAG_CHARGING = 0x02
FLAG_LOW_POWER = 0x04

ACCEL_FS_G = 16.0
GYRO_FS_DPS = 2000.0
_INT16_FS = 32768.0

ACCEL_SCALE = ACCEL_FS_G / _INT16_FS
GYRO_SCALE = GYRO_FS_DPS / _INT16_FS

TIP_ADC_MASK = 0x0FFF
TIP_STATUS_SHIFT = 12

#: Tip sensor reports this in the status nibble when its baseline is still
#: settling after wake. Force readings are not trustworthy until it clears.
TIP_STATUS_SETTLING = 0x1

TICK_MODULUS = 1 << 16

MAX_SAMPLES_PER_FRAME = 16


class ProtocolError(ValueError):
    """A frame could not be parsed. Carries enough context to log usefully."""


def _crc8_table() -> bytes:
    table = bytearray(256)
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table[i] = crc
    return bytes(table)


_CRC8 = _crc8_table()


def crc8(data: bytes) -> int:
    """CRC-8/ATM over ``data``. Matches the polynomial the firmware uses."""
    crc = 0
    for byte in data:
        crc = _CRC8[crc ^ byte]
    return crc


@dataclass(frozen=True)
class Frame:
    """One decoded notification.

    Arrays are all length ``count``. ``accel`` is in g and ``gyro`` in degrees
    per second, both in the pen body frame. ``tip`` is the raw ADC count; it is
    deliberately not converted to newtons here because the transfer curve is a
    per-unit calibration that lives above this layer.
    """

    version: int
    flags: int
    tick0: int
    battery: int
    accel: np.ndarray  # (n, 3) float64, g
    gyro: np.ndarray  # (n, 3) float64, deg/s
    tip: np.ndarray  # (n,) int32, ADC counts
    tip_status: np.ndarray  # (n,) int32

    @property
    def count(self) -> int:
        return int(self.tip.shape[0])

    @property
    def button(self) -> bool:
        return bool(self.flags & FLAG_BUTTON)

    @property
    def charging(self) -> bool:
        return bool(self.flags & FLAG_CHARGING)

    @property
    def tip_settling(self) -> bool:
        """True when any sample in the frame has the settling bit set."""
        return bool(np.any(self.tip_status & TIP_STATUS_SETTLING))


def frame_size(count: int) -> int:
    return HEADER_SIZE + SAMPLE_SIZE * count + CRC_SIZE


def parse_frame(buf: bytes) -> Frame:
    """Decode one notification payload.

    Raises :class:`ProtocolError` on anything malformed. Callers are expected to
    count these rather than crash: a corrupt notification is a normal event on a
    congested link, and the recovery is to wait for the next one.
    """
    if len(buf) < HEADER_SIZE + CRC_SIZE:
        raise ProtocolError(f"frame too short: {len(buf)} bytes")

    magic_version, flags, tick0, battery, count = struct.unpack_from("<BBHBB", buf, 0)

    if (magic_version >> 4) != MAGIC:
        raise ProtocolError(f"bad magic nibble 0x{magic_version >> 4:x}")
    version = magic_version & 0x0F
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if count == 0:
        raise ProtocolError("frame declares zero samples")
    if count > MAX_SAMPLES_PER_FRAME:
        raise ProtocolError(f"frame declares {count} samples, over cap")

    expected = frame_size(count)
    if len(buf) != expected:
        raise ProtocolError(f"frame declares {count} samples ({expected} bytes), got {len(buf)}")

    if crc8(buf[:-1]) != buf[-1]:
        raise ProtocolError("crc mismatch")

    if battery > 100:
        raise ProtocolError(f"battery out of range: {battery}")

    raw = np.frombuffer(buf, dtype="<i2", count=count * 7, offset=HEADER_SIZE)
    raw = raw.reshape(count, 7)

    accel = raw[:, 0:3].astype(np.float64) * ACCEL_SCALE
    gyro = raw[:, 3:6].astype(np.float64) * GYRO_SCALE
    tip_word = raw[:, 6].astype(np.int32) & 0xFFFF
    tip = tip_word & TIP_ADC_MASK
    tip_status = tip_word >> TIP_STATUS_SHIFT

    return Frame(
        version=version,
        flags=flags,
        tick0=tick0,
        battery=battery,
        accel=accel,
        gyro=gyro,
        tip=tip,
        tip_status=tip_status,
    )


def build_frame(
    tick0: int,
    accel: np.ndarray,
    gyro: np.ndarray,
    tip: np.ndarray,
    *,
    battery: int = 100,
    flags: int = 0,
    tip_status: np.ndarray | None = None,
    version: int = PROTOCOL_VERSION,
) -> bytes:
    """Encode a frame. Used by the synthetic source and by the protocol tests.

    Values are clipped to full scale rather than raising, matching what the
    firmware does with a saturated sensor reading.
    """
    accel = np.atleast_2d(np.asarray(accel, dtype=np.float64))
    gyro = np.atleast_2d(np.asarray(gyro, dtype=np.float64))
    tip = np.asarray(tip, dtype=np.int64).reshape(-1)
    count = tip.shape[0]

    if accel.shape != (count, 3) or gyro.shape != (count, 3):
        raise ValueError(f"accel/gyro must be ({count}, 3)")
    if count == 0 or count > MAX_SAMPLES_PER_FRAME:
        raise ValueError(f"count {count} outside 1..{MAX_SAMPLES_PER_FRAME}")

    status = (
        np.zeros(count, dtype=np.int64)
        if tip_status is None
        else np.asarray(tip_status, dtype=np.int64).reshape(-1)
    )

    raw = np.empty((count, 7), dtype="<i2")
    raw[:, 0:3] = np.clip(np.rint(accel / ACCEL_SCALE), -32768, 32767)
    raw[:, 3:6] = np.clip(np.rint(gyro / GYRO_SCALE), -32768, 32767)
    word = (np.clip(tip, 0, TIP_ADC_MASK) | (status << TIP_STATUS_SHIFT)) & 0xFFFF
    # Reinterpret the unsigned 16-bit word as int16 so it round-trips bit-exact.
    raw[:, 6] = word.astype(np.uint16).astype("<u2").view("<i2")

    header = struct.pack(
        "<BBHBB",
        (MAGIC << 4) | (version & 0x0F),
        flags & 0xFF,
        tick0 % TICK_MODULUS,
        battery,
        count,
    )
    body = header + raw.tobytes()
    return body + bytes([crc8(body)])
