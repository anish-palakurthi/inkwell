"""Recorded sessions: capture once, replay forever.

Every stage of this driver is a guess that gets revised, and the only way to
tell whether a change helped is to run it against the same input as before. So
the transport records raw frames with their arrival timestamps, and everything
downstream can be re-run offline from the recording.

The format is deliberately dumb -- newline-delimited JSON with hex frame bodies.
It compresses well, it can be inspected with a text editor when something is
badly wrong, and appending to it cannot corrupt what is already on disk if the
process dies mid-session.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import Frame, parse_frame

FORMAT_VERSION = 2


@dataclass(frozen=True)
class RecordedFrame:
    payload: bytes
    arrival: float


class SessionWriter:
    """Appends frames to a recording. Use as a context manager."""

    def __init__(self, path: str | Path, meta: dict | None = None) -> None:
        self.path = Path(path)
        self._meta = dict(meta or {})
        self._fh = None
        self.frames_written = 0

    def __enter__(self) -> SessionWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        header = {"format": FORMAT_VERSION, "meta": self._meta}
        self._fh.write(json.dumps(header) + "\n")
        return self

    def write(self, payload: bytes, arrival: float) -> None:
        if self._fh is None:
            raise RuntimeError("SessionWriter used outside its context manager")
        self._fh.write(json.dumps({"t": arrival, "d": payload.hex()}) + "\n")
        self.frames_written += 1

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None


def read_session(path: str | Path) -> tuple[dict, Iterator[RecordedFrame]]:
    """Return the header and a lazy iterator over frames.

    Malformed lines are skipped rather than fatal. A recording truncated by a
    crash is still worth most of its length, and losing a whole capture to one
    partial final line would be a bad trade.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        first = fh.readline()
        if not first:
            raise ValueError(f"{path} is empty")
        header = json.loads(first)

    if header.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported session format {header.get('format')!r}")

    def frames() -> Iterator[RecordedFrame]:
        with path.open("r", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    yield RecordedFrame(payload=bytes.fromhex(record["d"]), arrival=float(record["t"]))
                except (ValueError, KeyError):
                    continue

    return header.get("meta", {}), frames()


def decode_session(path: str | Path) -> tuple[list[Frame], np.ndarray]:
    """Parse a whole recording into frames plus their arrival times.

    Convenience for offline work; the streaming path does not materialise the
    session like this.
    """
    _, frames = read_session(path)
    parsed: list[Frame] = []
    arrivals: list[float] = []
    for record in frames:
        try:
            parsed.append(parse_frame(record.payload))
            arrivals.append(record.arrival)
        except ValueError:
            continue
    return parsed, np.array(arrivals, dtype=np.float64)
