from pathlib import Path

from inkwell.enroll import ENROLMENT_PHRASE, enroll_with_report
from inkwell.pipeline import Pipeline, run_session
from inkwell.session import read_session
from inkwell.templates import TemplateSet

FIXTURES = Path(__file__).parent / "fixtures"


def test_hello_world_fixture_is_a_simulator_capture():
    meta, frames = read_session(FIXTURES / "hello-world.jsonl")
    assert meta["source"] == "simulate"
    assert meta["text"] == "hello world"
    pairs = [(record.payload, record.arrival) for record in frames]
    assert len(pairs) > 10
    pipeline = run_session(pairs, Pipeline(templates=TemplateSet.builtin()))
    assert pipeline.stats.frames_ok == len(pairs)
    assert pipeline.stats.words >= 1


def test_enrol_fixture_builds_a_full_alphabet():
    meta, frames = read_session(FIXTURES / "enrol-pangram.jsonl")
    assert meta["source"] == "simulate"
    assert meta["text"] == ENROLMENT_PHRASE
    pairs = ((record.payload, record.arrival) for record in frames)
    profile, report = enroll_with_report(pairs, ENROLMENT_PHRASE)
    assert len(profile) == 26
    assert report.covered >= 20
