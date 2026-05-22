"""Command line entry point.

Three subcommands:

``live``      connect to a pen over BLE and type into the focused application
``replay``    re-run a recorded session through the pipeline
``simulate``  generate a session from text, with no hardware involved

``simulate`` is not a toy -- it is how the decoder gets worked on when the
hardware is on somebody else's desk, and it is what the tests drive.
"""

from __future__ import annotations

import argparse
import sys
import time

from .enroll import ENROLMENT_PHRASE, enroll_with_report
from .inject import open_injector
from .pipeline import Pipeline, run_session
from .session import SessionWriter, read_session
from .synth import PenConfig, SyntheticPen
from .templates import TemplateSet


def _build_pipeline(args) -> Pipeline:
    templates = TemplateSet.load(args.templates) if args.templates else TemplateSet.builtin()
    injector = open_injector(args.inject)
    return Pipeline(templates=templates, injector=injector)


def cmd_simulate(args) -> int:
    pen = SyntheticPen(PenConfig(drop_rate=args.drop_rate), seed=args.seed)
    frames = list(pen.stream(args.text))

    if args.record:
        with SessionWriter(args.record, meta={"source": "simulate", "text": args.text}) as writer:
            for payload, arrival in frames:
                writer.write(payload, arrival)
        print(f"recorded {len(frames)} frames to {args.record}", file=sys.stderr)

    pipeline = run_session(frames, _build_pipeline(args))
    print(pipeline.text.strip())

    if args.stats:
        print(f"  {pipeline.stats}", file=sys.stderr)
        expected = args.text.replace(" ", "")
        got = pipeline.text.strip().replace(" ", "")
        matched = sum(1 for a, b in zip(expected, got, strict=False) if a == b)
        denominator = max(len(expected), 1)
        print(f"  character accuracy: {matched}/{len(expected)} ({matched / denominator:.0%})", file=sys.stderr)
    return 0


def cmd_replay(args) -> int:
    meta, frames = read_session(args.path)
    if args.stats:
        print(f"  session meta: {meta}", file=sys.stderr)

    pipeline = _build_pipeline(args)
    last = 0.0
    for record in frames:
        pipeline.push_frame(record.payload, record.arrival)
        last = record.arrival
    pipeline.flush(last)

    print(pipeline.text.strip())
    if args.stats:
        print(f"  {pipeline.stats}", file=sys.stderr)
    return 0


def cmd_enroll(args) -> int:
    """Build a writer profile from a session of known text."""
    phrase = args.phrase or ENROLMENT_PHRASE

    if args.session:
        _, records = read_session(args.session)
        frames = ((r.payload, r.arrival) for r in records)
    else:
        pen = SyntheticPen(PenConfig(drop_rate=0.0), seed=args.seed)
        frames = pen.stream(phrase)
        print("no session given; enrolling against the simulator", file=sys.stderr)

    profile, report = enroll_with_report(frames, phrase)
    profile.save(args.out)

    print(f"wrote {len(profile)} prototypes to {args.out}", file=sys.stderr)
    print(f"  {report.summary()}", file=sys.stderr)
    if report.weak_labels:
        print(
            "  rewrite the phrase to improve these, or write words containing them",
            file=sys.stderr,
        )
    print(args.out)
    return 0


def cmd_live(args) -> int:
    try:
        from .transport import BleTransport
    except ImportError as exc:
        print(f"BLE support unavailable: {exc}", file=sys.stderr)
        print("install the extra with: pip install 'inkwell[ble]'", file=sys.stderr)
        return 2

    pipeline = _build_pipeline(args)
    writer = None

    try:
        if args.record:
            writer = SessionWriter(args.record, meta={"source": "live", "address": args.address})
            writer.__enter__()

        transport = BleTransport(address=args.address)
        print("connected; write on the pen. ctrl-c to stop.", file=sys.stderr)

        for payload, arrival in transport.stream():
            if writer is not None:
                writer.write(payload, arrival)
            pipeline.push_frame(payload, arrival)
            pipeline.tick(time.monotonic())
    except KeyboardInterrupt:
        print("", file=sys.stderr)
    finally:
        pipeline.flush(time.monotonic())
        if writer is not None:
            writer.__exit__(None, None, None)

    if args.stats:
        print(f"  {pipeline.stats}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Shared options live on a parent parser so they work on either side of the
    # subcommand. argparse otherwise only accepts them before it, which is not
    # where anyone types them.
    common = argparse.ArgumentParser(add_help=False)
    # default=SUPPRESS so that a flag given before the subcommand is not clobbered
    # by the subparser re-applying its own default. Fallbacks are filled in after
    # parsing. Without this, "inkwell --stats simulate ..." silently loses --stats.
    common.add_argument("--templates", default=argparse.SUPPRESS, help="path to a saved template set")
    common.add_argument(
        "--inject",
        default=argparse.SUPPRESS,
        help="injector backend: buffer, auto, macos, xdo (default buffer, which types nowhere)",
    )
    common.add_argument(
        "--stats",
        action="store_true",
        default=argparse.SUPPRESS,
        help="print pipeline counters to stderr",
    )

    parser = argparse.ArgumentParser(prog="inkwell", description=__doc__, parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", parents=[common], help="generate and decode a session from text")
    sim.add_argument("text")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--drop-rate", type=float, default=0.015)
    sim.add_argument("--record", help="also write the generated frames to this path")
    sim.set_defaults(func=cmd_simulate)

    rep = sub.add_parser("replay", parents=[common], help="decode a recorded session")
    rep.add_argument("path")
    rep.set_defaults(func=cmd_replay)

    enr = sub.add_parser(
        "enroll", parents=[common], help="build a writer profile from known text"
    )
    enr.add_argument("--out", required=True, help="where to write the profile")
    enr.add_argument("--session", help="a recorded session of the phrase being written")
    enr.add_argument("--phrase", help=f"text that was written (default: {ENROLMENT_PHRASE!r})")
    enr.add_argument("--seed", type=int, default=0, help="simulator seed when no session is given")
    enr.set_defaults(func=cmd_enroll)

    live = sub.add_parser("live", parents=[common], help="connect to a pen and type")
    live.add_argument("--address", help="BLE address; discovered if omitted")
    live.add_argument("--record", help="save the session while decoding it")
    live.set_defaults(func=cmd_live)

    args = parser.parse_args(argv)

    # Fill the defaults SUPPRESS left out, whichever side of the subcommand the
    # flags were given on.
    args.templates = getattr(args, "templates", None)
    args.inject = getattr(args, "inject", "buffer")
    args.stats = getattr(args, "stats", False)

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
