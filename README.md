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
   │  features.py      per-stroke reconstruction, anchored at rest;
   │                   pen-up hops recovered against the return-to-page constraint
   ▼
   │  decode.py        shape → letter (DTW), letters → word (lexicon beam)
   ▼
   │  revise.py        streaming revisions → backspace/insert keystrokes
   ▼
   inject/            type into the focused application

enroll.py            builds a writer's own prototypes from a known phrase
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

- **A pen-up hop has one more constraint than a stroke.** The tip leaves the
  page and lands back on it, so its displacement along the surface normal is
  zero at both ends — the only place a recovered hop can be checked against
  physics rather than against a prototype. See [`features.py`](inkwell/features.py).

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

Two simulator captures are checked in under [`tests/fixtures/`](tests/fixtures/)
so replay and enrolment do not depend on generating a session first. They are
labelled `meta.source = simulate`. Live BLE recordings are not in this
repository; write those under `captures/` (gitignored).

## Recognition quality

The shipped alphabet is geometric letter prototypes, not samples of anyone's
handwriting, and it is the ceiling on out-of-the-box accuracy. Enrolment is the
fix and it is worth doing: the writer produces a known phrase once and their own
strokes become the prototypes.

Measured on a simulated hand, scored on a held-out session with a different
noise seed than the profile trained on:

| alphabet   | isolated letters | in-word characters |
|------------|-----------------:|-------------------:|
| geometric  |            10/26 |                69% |
| enrolled   |            23/26 |                96% |

```
inkwell enroll --session phrase.jsonl --out writer.json
inkwell --templates writer.json live
```

The report tells you which letters came out badly and are worth rewriting.

The reconstruction itself is good — a single stroke comes back to a few percent
of its size. The remaining ceiling is the DTW matcher, which a trained sequence
model would beat given data to fit one. DTW is a deliberate scope choice: it
needs no training data, and enrolling a writer is just storing their strokes.

## Install

```
pip install -e .            # core, numpy only
pip install -e '.[ble]'     # add the Bluetooth transport (bleak)
pip install -e '.[dev]'     # pytest, pytest-cov, ruff
```

Injection backends: macOS needs `pyobjc-framework-Quartz` and Accessibility
permission; X11 needs `xdotool`. Wayland has no global injection path and is not
supported. On any unsupported platform the driver still runs and recognises —
it just types into an in-memory buffer instead of a real field.

## Tests

```
pytest
ruff check inkwell tests
```

No hardware required; the suite drives a simulated pen that emits the same
protocol frames as the real device. Coverage is collected by default.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and patches are welcome.
A recorded session — simulator or hardware — is the most useful attachment.

## Status

Working end to end against the simulator and against the checked-in simulator
captures in `tests/fixtures/`. Recognition numbers above are from a simulated
hand, not from a physical writer. GitHub Actions runs the suite on Python
3.10–3.12.

Open problems, in rough order of how much they would buy:

- **Replace DTW with a trained sequence model.** This is the accuracy ceiling.
  It needs captured data from real writers, which is also what would make the
  numbers above mean something about hands rather than about a simulator.
- **Short pen-up hops are not recoverable.** A 45 ms hop carries about nine
  samples, which is not enough to reconstruct; the offset is used anyway because
  a biased estimate beats a constant, but it is not confirmed against the
  out-of-plane axis the way a longer hop is.
- **Writers who join letters are badly served.** Segmentation splits on
  inter-stroke gaps, and the pause between two joined letters is
  indistinguishable from one inside a single letter. A joint
  segmentation-and-labelling search exists (`Pipeline(resegment=True)`) and is
  off by default: it rescues a joining writer several times over and costs a
  clean one about as much, because DTW against 26 prototypes is not
  discriminative enough to choose between segmentations. A better matcher would
  likely make it a straight win — see the table in `pipeline._resegment_word`.
- **Wayland has no injection path.** Not solvable from here.
