import pytest

from inkwell.inject.buffer import BufferInjector
from inkwell.revise import (
    Backspace,
    Insert,
    RevisionBuffer,
    actions_to_keystrokes,
    common_prefix_len,
)


def apply(actions, injector):
    injector.apply(actions)
    return injector.buffer


def test_common_prefix():
    assert common_prefix_len("cat", "car") == 2
    assert common_prefix_len("", "x") == 0
    assert common_prefix_len("same", "same") == 4


def test_first_proposal_just_inserts():
    buf = RevisionBuffer()
    actions = buf.propose("hel", now=0.0)

    assert actions == [Insert("hel")]
    assert buf.text == "hel"


def test_extending_a_word_only_types_the_new_part():
    buf = RevisionBuffer()
    buf.propose("hel", now=0.0)
    actions = buf.propose("hell", now=0.1)

    # Not "backspace 3, retype hell" -- just the new 'l'.
    assert actions == [Insert("l")]
    assert buf.text == "hell"


def test_revising_a_word_backspaces_only_the_divergent_suffix():
    buf = RevisionBuffer()
    buf.propose("helo", now=0.0)
    actions = buf.propose("hello", now=0.1)

    # Shares "hel", so at most it rewrites from the first difference.
    reconstructed = BufferInjector(initial="helo")
    apply(actions, reconstructed)
    assert reconstructed.buffer == "hello"
    # And it did not touch the shared prefix.
    total_backspaces = sum(a.count for a in actions if isinstance(a, Backspace))
    assert total_backspaces <= 1


def test_never_backspaces_past_the_uncommitted_tail():
    """The one invariant that makes this safe to point at someone's text field."""
    buf = RevisionBuffer()
    buf.propose("hello", now=0.0)
    buf.append_committed(" ", now=0.1)  # commit "hello"
    buf.propose("wor", now=0.2)

    actions = buf.propose("xyz", now=0.3)
    total_backspaces = sum(a.count for a in actions if isinstance(a, Backspace))

    # May rewrite "wor" (3 chars) but never reach into committed "hello ".
    assert total_backspaces <= 3
    assert buf.committed.startswith("hello ")


def test_committed_text_is_never_rewritten():
    buf = RevisionBuffer()
    buf.propose("cat", now=0.0)
    buf.append_committed(" ", now=0.1)

    # A later proposal is a fresh tail; it cannot alter "cat ".
    buf.propose("dog", now=0.2)
    assert buf.text.startswith("cat ")


def test_word_boundary_commits_the_word():
    buf = RevisionBuffer()
    buf.propose("the", now=0.0)
    buf.append_committed(" ", now=0.1)

    assert buf.committed == "the "
    assert buf.tail == ""


def test_idle_timeout_commits_the_tail():
    buf = RevisionBuffer(commit_timeout_s=1.0)
    buf.propose("wor", now=0.0)
    buf.tick(now=2.0)

    assert buf.committed == "wor"


def test_timeout_measures_idleness_not_age():
    """A word slower to write than the timeout must still be revised as one unit.

    Regression: timing from when the tail was first written committed a slow
    word halfway through, and the rest was appended rather than revising it.
    """
    buf = RevisionBuffer(commit_timeout_s=1.0)
    buf.propose("w", now=0.0)
    buf.propose("wo", now=0.6)
    buf.propose("wor", now=1.2)  # each within 1.0 of the previous change
    buf.propose("word", now=1.8)

    assert buf.committed == ""
    assert buf.tail == "word"


def test_end_to_end_revisions_land_the_right_text():
    """Simulate a decoder changing its mind, and check the field ends correct."""
    buf = RevisionBuffer()
    injector = BufferInjector()

    stream = ["h", "he", "hel", "helo", "hell", "hello"]
    for i, guess in enumerate(stream):
        injector.apply(buf.propose(guess, now=i * 0.1))
    injector.apply(buf.append_committed(" ", now=1.0))

    for i, guess in enumerate(["w", "wo", "wor", "worl", "world"]):
        injector.apply(buf.propose(guess, now=2.0 + i * 0.1))

    assert injector.buffer == "hello world"


def test_oversized_tail_is_committed_rather_than_held():
    buf = RevisionBuffer(max_tail=8)
    actions = buf.propose("a" * 20, now=0.0)

    assert actions == [Insert("a" * 20)]
    # It is now committed, so a later proposal cannot rewrite it.
    assert buf.tail == ""


def test_invalidate_freezes_the_tail():
    """Cursor or focus moved; backspacing now would eat the user's own text."""
    buf = RevisionBuffer()
    buf.propose("wor", now=0.0)
    buf.invalidate()

    actions = buf.propose("word", now=0.1)
    total_backspaces = sum(a.count for a in actions if isinstance(a, Backspace))
    assert total_backspaces == 0


def test_backspace_count_cannot_be_negative():
    with pytest.raises(ValueError):
        Backspace(-1)


def test_keystroke_rendering():
    actions = [Backspace(2), Insert("lo")]
    assert actions_to_keystrokes(actions) == "<2lo"
