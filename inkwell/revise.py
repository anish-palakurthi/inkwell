"""Turn decoder revisions into keystrokes against a text field we cannot read.

A streaming recogniser changes its mind. That is fine when it owns the display
and awful when it has already typed into somebody else's application, because
the only edit primitive available is backspace-and-retype and there is no way to
read back what is actually in the field.

Everything here exists to bound the damage from that. The buffer tracks a
*committed* prefix that will never be rewritten and an *uncommitted* tail that
may be. Text commits when the user moves on -- a word boundary, a timeout, a
cursor move, a focus change -- and after that the decoder can revise its opinion
all it likes without touching what is on screen.

The invariant that matters: never emit more backspaces than the length of the
uncommitted tail. Breaking it eats the user's own text, which is the one failure
mode that makes a tool like this unusable rather than merely inaccurate.

Known limitation: an application that autocorrects underneath us desynchronises
the tail, and we cannot detect it without reading the field. The mitigation is
to commit aggressively -- a short tail bounds how wrong the model of the field
can get. Applications that rewrite committed text are simply not supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Commit the tail after this long with no change to it. Idleness, not age:
#: an earlier version timed from when the tail was first written, which meant a
#: word that took longer than the timeout to finish committed halfway through
#: and the second half was appended to it rather than revising it.
DEFAULT_COMMIT_TIMEOUT_S = 2.5

#: Hard cap on the uncommitted tail. A decoder that somehow accumulates more
#: than this without committing is malfunctioning, and the safe response is to
#: stop being willing to rewrite it.
MAX_TAIL_CHARS = 64


@dataclass(frozen=True)
class Backspace:
    count: int

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("backspace count cannot be negative")


@dataclass(frozen=True)
class Insert:
    text: str


Action = Backspace | Insert


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class RevisionBuffer:
    """Models what we believe is in the target field, and how to change it."""

    commit_timeout_s: float = DEFAULT_COMMIT_TIMEOUT_S
    max_tail: int = MAX_TAIL_CHARS

    committed: str = ""
    tail: str = ""
    _last_change: float | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        """Everything we believe we have typed."""
        return self.committed + self.tail

    def propose(self, new_tail: str, now: float) -> list[Action]:
        """Revise the uncommitted tail to ``new_tail``.

        Returns the keystrokes to send. The common prefix is preserved so that a
        decoder refining the end of a word does not retype the start of it --
        which matters both for speed and because every retyped character is
        another chance for the field to autocorrect it.
        """
        self._maybe_timeout(now)

        if len(new_tail) > self.max_tail:
            # Too much to safely hold as revisable. Commit what we have and
            # treat the remainder as a fresh, unrevisable insertion.
            self.commit()
            self.committed += new_tail
            return [Insert(new_tail)]

        keep = common_prefix_len(self.tail, new_tail)
        removed = len(self.tail) - keep
        added = new_tail[keep:]

        actions: list[Action] = []
        if removed:
            actions.append(Backspace(removed))
        if added:
            actions.append(Insert(added))

        changed = bool(actions)
        self.tail = new_tail
        if not self.tail:
            self._last_change = None
        elif changed or self._last_change is None:
            self._last_change = now

        return actions

    def append_committed(self, text: str, now: float) -> list[Action]:
        """Insert text that is not up for revision, such as a space.

        Committing first is what makes a word boundary a commit point: once the
        space is typed, the word before it is frozen.
        """
        self.commit()
        self.committed += text
        self._last_change = None
        return [Insert(text)] if text else []

    def commit(self) -> None:
        """Freeze the tail. Nothing after this can rewrite it."""
        self.committed += self.tail
        self.tail = ""
        self._last_change = None

    def invalidate(self) -> None:
        """The field is no longer where we left it -- cursor or focus moved.

        The tail is not gone, but it is no longer *ours*: backspacing now would
        delete whatever the cursor is next to. Freeze it and carry on appending.
        """
        self.commit()

    def _maybe_timeout(self, now: float) -> None:
        if (
            self._last_change is not None
            and self.commit_timeout_s > 0
            and now - self._last_change >= self.commit_timeout_s
        ):
            self.commit()

    def tick(self, now: float) -> None:
        """Give the buffer a chance to time out without proposing anything."""
        self._maybe_timeout(now)


def actions_to_keystrokes(actions: list[Action]) -> str:
    """Flatten to a debug string. ``<N` denotes N backspaces."""
    out = []
    for action in actions:
        if isinstance(action, Backspace):
            out.append(f"<{action.count}")
        else:
            out.append(action.text)
    return "".join(out)
