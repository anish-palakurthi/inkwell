"""Bootstrap character prototypes.

These are geometric idealisations of printed lowercase letters, not samples from
anybody's handwriting. They exist so the decoder does something sensible out of
the box and so the pipeline is testable end to end without hardware. Recognition
against them is mediocre for any real writer.

The intended path is enrolment: a user writes a known pangram once, the strokes
are captured, and their own prototypes replace these. :func:`TemplateSet.enrol`
does that, and a stored set is what should ship in a user profile.

Coordinates use a writing-line frame -- x to the right, y up, baseline at 0,
x-height 1.0, ascenders to 1.6, descenders to -0.5. Everything is normalized
before matching, so the absolute scale only matters for keeping the relative
proportions of letters honest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import RESAMPLE_POINTS, path_features, resample_path

X_HEIGHT = 1.0
ASCENDER = 1.6
DESCENDER = -0.5


def line(p0: tuple[float, float], p1: tuple[float, float], n: int = 12) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.array(p0) * (1 - t) + np.array(p1) * t


def arc(
    center: tuple[float, float],
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    n: int = 24,
) -> np.ndarray:
    theta = np.radians(np.linspace(start_deg, end_deg, n))
    return np.stack([center[0] + rx * np.cos(theta), center[1] + ry * np.sin(theta)], axis=1)


def _join(*parts: np.ndarray) -> np.ndarray:
    """Concatenate polyline pieces into one stroke, dropping repeated joints."""
    out = [parts[0]]
    for part in parts[1:]:
        if np.allclose(out[-1][-1], part[0], atol=1e-9):
            out.append(part[1:])
        else:
            out.append(part)
    return np.vstack(out)


# Each entry is a list of strokes, in the order a right-handed writer makes them.
_ALPHABET: dict[str, list[np.ndarray]] = {
    "a": [arc((0.32, 0.5), 0.32, 0.5, 0, 360), line((0.64, 1.0), (0.64, 0.0))],
    "b": [line((0.0, ASCENDER), (0.0, 0.0)), arc((0.34, 0.5), 0.34, 0.5, 180, -180)],
    "c": [arc((0.36, 0.5), 0.36, 0.5, 60, 300)],
    "d": [arc((0.34, 0.5), 0.34, 0.5, 0, 360), line((0.68, ASCENDER), (0.68, 0.0))],
    "e": [_join(line((0.0, 0.5), (0.68, 0.5)), arc((0.34, 0.5), 0.34, 0.5, 0, 290))],
    "f": [
        _join(arc((0.42, 1.3), 0.28, 0.3, 0, 150), line((0.14, 1.3), (0.14, 0.0))),
        line((0.0, 0.9), (0.44, 0.9)),
    ],
    "g": [
        arc((0.34, 0.5), 0.34, 0.5, 0, 360),
        _join(line((0.68, 1.0), (0.68, -0.2)), arc((0.36, -0.2), 0.32, 0.3, 0, -160)),
    ],
    "h": [
        line((0.0, ASCENDER), (0.0, 0.0)),
        _join(arc((0.34, 0.62), 0.34, 0.38, 180, 0), line((0.68, 0.62), (0.68, 0.0))),
    ],
    "i": [line((0.1, X_HEIGHT), (0.1, 0.0)), arc((0.1, 1.3), 0.05, 0.05, 0, 360, n=8)],
    "j": [
        _join(line((0.3, X_HEIGHT), (0.3, -0.2)), arc((0.06, -0.2), 0.24, 0.3, 0, -170)),
        arc((0.3, 1.3), 0.05, 0.05, 0, 360, n=8),
    ],
    "k": [
        line((0.0, ASCENDER), (0.0, 0.0)),
        line((0.6, X_HEIGHT), (0.0, 0.36)),
        line((0.18, 0.52), (0.62, 0.0)),
    ],
    "l": [line((0.1, ASCENDER), (0.1, 0.0))],
    "m": [
        line((0.0, X_HEIGHT), (0.0, 0.0)),
        _join(arc((0.26, 0.68), 0.26, 0.32, 180, 0), line((0.52, 0.68), (0.52, 0.0))),
        _join(arc((0.78, 0.68), 0.26, 0.32, 180, 0), line((1.04, 0.68), (1.04, 0.0))),
    ],
    "n": [
        line((0.0, X_HEIGHT), (0.0, 0.0)),
        _join(arc((0.34, 0.66), 0.34, 0.34, 180, 0), line((0.68, 0.66), (0.68, 0.0))),
    ],
    "o": [arc((0.36, 0.5), 0.36, 0.5, 0, 360)],
    "p": [
        line((0.0, X_HEIGHT), (0.0, DESCENDER)),
        arc((0.34, 0.5), 0.34, 0.5, 180, -180),
    ],
    "q": [
        arc((0.34, 0.5), 0.34, 0.5, 0, 360),
        line((0.68, X_HEIGHT), (0.68, DESCENDER)),
    ],
    "r": [
        line((0.0, X_HEIGHT), (0.0, 0.0)),
        arc((0.3, 0.7), 0.3, 0.3, 180, 20),
    ],
    "s": [
        _join(
            arc((0.32, 0.76), 0.28, 0.24, 40, 250),
            arc((0.32, 0.26), 0.28, 0.26, 80, -140),
        )
    ],
    "t": [line((0.24, ASCENDER), (0.24, 0.0)), line((0.0, X_HEIGHT), (0.5, X_HEIGHT))],
    "u": [
        _join(line((0.0, X_HEIGHT), (0.0, 0.3)), arc((0.34, 0.3), 0.34, 0.3, 180, 360)),
        line((0.68, X_HEIGHT), (0.68, 0.0)),
    ],
    "v": [_join(line((0.0, X_HEIGHT), (0.32, 0.0)), line((0.32, 0.0), (0.64, X_HEIGHT)))],
    "w": [
        _join(
            line((0.0, X_HEIGHT), (0.24, 0.0)),
            line((0.24, 0.0), (0.48, 0.7)),
            line((0.48, 0.7), (0.72, 0.0)),
            line((0.72, 0.0), (0.96, X_HEIGHT)),
        )
    ],
    "x": [line((0.0, X_HEIGHT), (0.6, 0.0)), line((0.6, X_HEIGHT), (0.0, 0.0))],
    "y": [
        line((0.0, X_HEIGHT), (0.34, 0.0)),
        _join(line((0.68, X_HEIGHT), (0.34, 0.0)), line((0.34, 0.0), (0.16, DESCENDER))),
    ],
    "z": [
        _join(
            line((0.0, X_HEIGHT), (0.6, X_HEIGHT)),
            line((0.6, X_HEIGHT), (0.0, 0.0)),
            line((0.0, 0.0), (0.6, 0.0)),
        )
    ],
}


@dataclass(frozen=True)
class Template:
    label: str
    features: np.ndarray  # (n_strokes * RESAMPLE_POINTS, 4)
    n_strokes: int


def _build_features(strokes: list[np.ndarray], n: int = RESAMPLE_POINTS) -> np.ndarray:
    """Normalize a character's strokes jointly, matching :func:`character_paths`."""
    combined = np.vstack(strokes)
    centroid = combined.mean(axis=0)
    extent = float(np.max(np.abs(combined - centroid)))
    if extent < 1e-12:
        extent = 1.0

    blocks = []
    for stroke in strokes:
        scaled = (stroke - centroid) / extent
        blocks.append(path_features(resample_path(scaled, n)))
    return np.vstack(blocks)


class TemplateSet:
    """A collection of prototypes, keyed by label.

    Several prototypes per label are supported and expected -- most letters have
    more than one common way of being written, and forcing them into one average
    prototype produces a shape nobody actually writes.
    """

    def __init__(self, templates: list[Template] | None = None) -> None:
        self.templates: list[Template] = list(templates or [])

    def __len__(self) -> int:
        return len(self.templates)

    @property
    def labels(self) -> set[str]:
        return {t.label for t in self.templates}

    def by_stroke_count(self, n_strokes: int, tolerance: int = 1) -> list[Template]:
        """Prototypes with a plausible stroke count.

        A cheap prefilter before the expensive matching. The tolerance is not
        zero because writers merge and split strokes constantly -- a fast t is
        one stroke, a careful one is two.
        """
        return [t for t in self.templates if abs(t.n_strokes - n_strokes) <= tolerance]

    def add(self, label: str, strokes: list[np.ndarray]) -> None:
        self.templates.append(
            Template(label=label, features=_build_features(strokes), n_strokes=len(strokes))
        )

    def enrol(self, label: str, features: np.ndarray, n_strokes: int) -> None:
        """Add a prototype from captured handwriting rather than from geometry."""
        self.templates.append(
            Template(label=label, features=np.asarray(features, dtype=np.float64), n_strokes=n_strokes)
        )

    def save(self, path: str | Path) -> None:
        payload = [
            {"label": t.label, "n_strokes": t.n_strokes, "features": t.features.tolist()}
            for t in self.templates
        ]
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> "TemplateSet":
        payload = json.loads(Path(path).read_text())
        return cls(
            [
                Template(
                    label=item["label"],
                    features=np.array(item["features"], dtype=np.float64),
                    n_strokes=int(item["n_strokes"]),
                )
                for item in payload
            ]
        )

    @classmethod
    def builtin(cls) -> "TemplateSet":
        """The geometric alphabet above."""
        ts = cls()
        for label, strokes in _ALPHABET.items():
            ts.add(label, strokes)
        return ts
