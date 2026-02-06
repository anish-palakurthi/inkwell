# inkwell

Handwriting input for an inertial stylus. The pen streams motion from a 6-axis
IMU and a tip force sensor over Bluetooth Low Energy; inkwell reconstructs what
was written and types it into whichever application has focus, so you can
handwrite into any text field the way you would use a Bluetooth keyboard.

It is a driver, not an app. There is no window and no canvas — the output is
keystrokes.

## How it works

The signal path is a sequence of stages, each of which corrects the one before
it. The hard part is not any single stage; it is that a naive version of the
obvious pipeline (integrate acceleration twice, get position) drifts uselessly
within a second. Everything here is built around that fact.

```
BLE frames
   │  protocol.py      decode wire format, check CRC
   ▼
   │  timebase.py      device ticks → host time, recovering crystal skew
   ▼
   │  fusion.py        orientation from gyro + gravity; remove gravity
   ▼
   │  segment.py       tip force → strokes, characters, words
   ▼
   │  features.py      per-stroke reconstruction, anchored at rest
   ▼
   │  decode.py        shape → letter (DTW), letters → word (lexicon beam)
   ▼
   │  revise.py        streaming revisions → backspace/insert keystrokes
   ▼
   inject/            type into the focused application
```

Two design decisions are worth calling out because they shape everything else:

- **Drift is beaten with boundary conditions, not with better integration.**
  The tip is at rest at pen-down and pen-up, so each stroke is integrated on its
  own and corrected to land at zero velocity. Integration never runs long enough
  for drift to dominate. See [`features.py`](inkwell/features.py).

- **There is no magnetometer, so heading is unobservable.** Nothing measures
  which way along the page the text runs; the decoder recovers it by
  reconstructing under several directions and keeping the one that matches a
  prototype best, then tracks it. See [`pipeline.py`](inkwell/pipeline.py).

## Recorded sessions

Every stage is a guess that gets revised, so the transport records raw frames
with their arrival timestamps and the whole pipeline can be re-run offline from
a recording. Same bytes in, same text out. This is how the decoder is worked on
without hardware, and it is what the tests drive.

```
inkwell --stats simulate "hello world" --record capture.jsonl   # no hardware
inkwell --stats replay capture.jsonl                            # re-run it
inkwell --inject auto live --record session.jsonl               # a real pen
```

## Recognition quality

The shipped alphabet is a set of geometric letter prototypes, not samples of
anyone's handwriting, so out-of-the-box accuracy is modest and is meant to be
replaced by per-user enrolment ([`templates.py`](inkwell/templates.py) has
`enrol`). The reconstruction itself is good — a single stroke comes back to a
few percent of its size — and the ceiling on the whole system is the DTW matcher,
which a trained sequence model would beat given data to fit one. This is a
deliberate scope choice: DTW needs no training data and enrolling a user is just
storing their strokes.

## Install

```
pip install -e .            # core, numpy only
pip install -e '.[ble]'     # add the Bluetooth transport (bleak)
pip install -e '.[dev]'     # add pytest
```

Injection backends: macOS needs `pyobjc-framework-Quartz` and Accessibility
permission; X11 needs `xdotool`. Wayland has no global injection path and is not
supported. On any unsupported platform the driver still runs and recognises —
it just types into an in-memory buffer instead of a real field.

## Tests

```
pytest
```

No hardware required; the suite drives a simulated pen that emits the same
protocol frames as the real device.

## Status

Working end to end against the simulator and against captured sessions. The open
problems are honest ones: recovering the true offset between a character's
strokes through the air (currently approximated), replacing DTW with a trained
model, and per-writer enrolment as a first-class flow rather than an API call.
