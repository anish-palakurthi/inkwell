import json

import numpy as np
import pytest

from inkwell.protocol import build_frame
from inkwell.session import (
    FORMAT_VERSION,
    SessionWriter,
    decode_session,
    read_session,
)


def _payload(tick, rng):
    return build_frame(
        tick,
        rng.normal(0, 0.5, (10, 3)),
        rng.normal(0, 40, (10, 3)),
        rng.integers(0, 4096, 10),
    )


def test_write_then_read_roundtrips(tmp_path, rng):
    path = tmp_path / "s.jsonl"
    payloads = [_payload(i * 10, rng) for i in range(5)]

    with SessionWriter(path, meta={"text": "hi"}) as writer:
        for i, payload in enumerate(payloads):
            writer.write(payload, arrival=1000.0 + i)

    meta, frames = read_session(path)
    assert meta == {"text": "hi"}

    read = list(frames)
    assert [f.payload for f in read] == payloads
    assert [f.arrival for f in read] == [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]


def test_header_records_the_format_version(tmp_path, rng):
    path = tmp_path / "s.jsonl"
    with SessionWriter(path) as writer:
        writer.write(_payload(0, rng), 1000.0)

    header = json.loads(path.read_text().splitlines()[0])
    assert header["format"] == FORMAT_VERSION


def test_decode_session_parses_frames(tmp_path, rng):
    path = tmp_path / "s.jsonl"
    with SessionWriter(path) as writer:
        for i in range(4):
            writer.write(_payload(i * 10, rng), 1000.0 + i)

    frames, arrivals = decode_session(path)
    assert len(frames) == 4
    assert arrivals.shape == (4,)
    assert all(f.count == 10 for f in frames)


def test_truncated_final_line_is_skipped_not_fatal(tmp_path, rng):
    """A crash mid-write must not cost the whole recording."""
    path = tmp_path / "s.jsonl"
    with SessionWriter(path) as writer:
        writer.write(_payload(0, rng), 1000.0)
        writer.write(_payload(10, rng), 1001.0)

    with path.open("a") as fh:
        fh.write('{"t": 1002.0, "d": "not-valid-he')  # torn off

    _, frames = read_session(path)
    assert len(list(frames)) == 2


def test_corrupt_frame_line_is_skipped(tmp_path, rng):
    path = tmp_path / "s.jsonl"
    with SessionWriter(path) as writer:
        writer.write(_payload(0, rng), 1000.0)

    with path.open("a") as fh:
        fh.write('{"t": 1.0}\n')  # no payload field
        fh.write("\n")

    _, frames = read_session(path)
    assert len(list(frames)) == 1


def test_empty_file_is_an_error(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        read_session(path)


def test_unsupported_format_is_rejected(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"format": 999}) + "\n")
    with pytest.raises(ValueError, match="format"):
        read_session(path)


def test_writer_outside_context_raises(tmp_path, rng):
    writer = SessionWriter(tmp_path / "s.jsonl")
    with pytest.raises(RuntimeError):
        writer.write(_payload(0, rng), 1000.0)
