# Changelog

## 0.4.1 — 2026-08-12

Joint segmentation-and-labelling search, off by default. It helps a joining
writer and costs a clean one about as much, so it stays opt-in until the
matcher is stronger than DTW.

## 0.4.0 — 2026-06-14

Writer enrolment from a known phrase, a quality report on the resulting
prototypes, and adaptation from confident live decodes. Design notes record
what was measured rather than assumed.

## 0.3.0 — 2026-03-23

CI on Python 3.10–3.12, ruff, coverage, and a dependency audit. Lint findings
from turning that on are fixed.

## 0.2.0 — 2026-02-08

End-to-end pipeline: reconstruction, DTW decode, revision, and injection.
Sessions can be recorded and replayed without hardware. Wire protocol is
documented.

## 0.1.0 — 2025-10-31

Sensing stack only: BLE frame decode, host-time recovery, and orientation
fusion. Enough to start recording a pen, not enough to type.
