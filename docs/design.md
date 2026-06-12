# Design notes

Why the pipeline is shaped the way it is, and what was measured rather than
assumed. The short version: almost every stage exists because a simpler version
of it was tried and produced a number that was wrong in a specific way.

## Drift is beaten with boundary conditions

Double-integrating an accelerometer is hopeless over any real duration. Bias
integrates to a quadratic and the reconstructed position is metres off within
seconds. No amount of filtering fixes this, because the error is not noise.

Handwriting supplies the constraint for free: the tip is momentarily at rest
when it touches down and again when it lifts. So integration never runs longer
than one stroke, and each stroke is corrected so its velocity lands at zero.
Measured against a reconstructed rest-to-rest stroke, as normalized RMS shape
error:

| method | error |
|---|---:|
| naive double integration | 0.194 |
| zero-velocity anchoring | 0.082 |

A more aggressive drift correction was tried and abandoned. Subtracting a
low-order polynomial from the acceleration looked principled — a sub-hertz
wobble across 200 ms is nearly a quadratic — but handwriting has real energy in
that band, so the fit absorbs the writing along with the drift:

| detrend added to anchoring | error |
|---|---:|
| degree 0 | 0.082 |
| degree 1 | 0.425 |
| degree 2 | 0.280 |
| degree 3 | 0.528 |

Degree 0 changes nothing because the anchoring already removes the mean exactly:
a rest-to-rest stroke has zero mean acceleration by definition. Nothing above
degree 0 has a comparable justification. `remove_slow_drift` is kept, documented,
and off.

## What the simulator is for, and how it lied

The simulated pen is not a toy. It is how the decoder is worked on when the
hardware is elsewhere, and it drives every test. But it is only useful to the
extent that it is honest, and twice it was not:

1. **It teleported between letters.** Holding position during a pause and then
   jumping to the next letter put a discontinuity into the trajectory, and its
   second derivative was an unbounded spike — around 50 m/s², roughly ten times
   anything a hand produces. The pen now flies between letters. Peak
   acceleration is now about 5 m/s².

2. **It slid rather than lifted.** Pen-up motion was purely in-plane, so the
   out-of-plane axis carried no information. Adding the lift arc immediately
   exposed a real bug: the plane estimator refuses when motion is too
   three-dimensional to lie in a plane, which is exactly what pen-up motion is.
   Fed every sample it rejected five windows out of six, and a rejection leaves
   the previous normal standing — so the pipeline used a stale plane while
   appearing to track one. It now estimates from contact samples only.

The general lesson: a simulator that is easier than reality hides the bugs that
reality will find, and the ones it hides are structural rather than numerical.

## Heading is unobservable

There is no magnetometer. Nothing on this hardware measures which way along the
page the text runs, and it cannot be derived from gravity because the page is
flat. The first attempt used the principal axis of in-plane acceleration, which
is wrong in an instructive way: over a whole word the letter shapes average out
and it does approximate the text direction, but over a *single character* it is
a property of that letter — the long axis of an `l`, the sweep of a `c` — so
every character arrived rotated by its own arbitrary angle, which DTW on
position cannot absorb.

The pipeline reconstructs under several candidate directions and keeps whichever
matches a prototype best, then tracks the winner in a narrow cone. Only the
first character of a session pays the full search. Against the simulator, 8
search steps and 24 give identical output; 16 is kept as acquisition insurance
for real hardware.

## Revisions into a field we cannot read

A streaming recogniser changes its mind, which is fine when it owns the display
and awful when it has already typed into someone else's application. The only
edit primitive is backspace-and-retype, and there is no way to read back what is
actually in the field.

The buffer keeps a committed prefix that is never rewritten and an uncommitted
tail that may be. The invariant that matters: never emit more backspaces than
the tail is long. Breaking it eats the user's own text, which is the one failure
that makes a tool like this unusable rather than merely inaccurate.

Commit points are word boundaries, cursor moves, focus changes, and idleness.
Idleness, not age — timing from when the tail was first written committed a slow
word halfway through and appended the rest instead of revising it.

## Enrolment, and why it cannot just zip

Knowing the target phrase is a large constraint but does not reduce alignment to
pairing two lists. Segmentation splits on inter-stroke gaps and gets the
character count wrong routinely. Enrolling against a shifted label is worse than
not enrolling, because the bad prototype then outvotes the geometric one it
replaced.

Groups are aligned to labels with a dynamic program offering three moves: take
one group as one label, take two as one, or skip a label whose evidence is
missing. Splitting one group across two labels is deliberately not offered —
there is no principled place to cut a feature block, and a wrong cut trains two
bad prototypes instead of one.

Allographs are clustered rather than averaged, keeping a medoid per cluster.
The mean of two shapes is a third shape nobody writes.

## Learning from your own output

`AdaptiveProfile` gates twice, and both gates are load-bearing. A low matching
cost alone is not enough, because confidently-wrong is exactly what a bad
prototype produces — that is the feedback loop feeding itself. Lexicon
confirmation alone is not enough either, because a word can be right while one
letter was carried by the other four.

The failure mode this guards against is silent: accuracy drifts down across a
session while every individual decision looks locally reasonable.
