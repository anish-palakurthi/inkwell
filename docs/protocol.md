# Wire protocol

The pen exposes one GATT service with a single notify characteristic. Every
notification is one frame. The firmware packs as many whole samples as fit the
negotiated MTU and never splits a sample across frames.

## Frame

All fields little-endian.

| offset | size   | field         | notes                                  |
|-------:|-------:|---------------|----------------------------------------|
| 0      | 1      | magic/version | high nibble `0xA`, low nibble version  |
| 1      | 1      | flags         | see below                              |
| 2      | 2      | tick0         | device tick of first sample, wraps 2¹⁶ |
| 4      | 1      | battery       | percent, 0–100                         |
| 5      | 1      | count         | samples in frame, 1–16                 |
| 6      | 14·n   | samples       |                                        |
| 6+14n  | 1      | crc8          | CRC-8/ATM over all preceding bytes     |

Flags: `0x01` button held, `0x02` charging, `0x04` low power.

## Sample (14 bytes)

| type    | field      | scale                        |
|---------|------------|------------------------------|
| int16×3 | ax, ay, az | ±16 g full scale             |
| int16×3 | gx, gy, gz | ±2000 °/s full scale         |
| uint16  | tip        | low 12 bits force ADC; high 4 bits status |

Tip status bit `0x1` means the force baseline is still settling after wake;
readings are not trustworthy until it clears.

## Timing

The device counts samples on an undisciplined crystal at a nominal 200 Hz. The
tick is the sample index, not a wall clock. Frames arrive in order; under load
the device drops whole frames rather than emitting a frame with an internal gap,
which is what the tick discontinuity between consecutive frames reveals. See
[`timebase.py`](../inkwell/timebase.py) for how host time is recovered from this.
