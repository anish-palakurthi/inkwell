"""In-memory injector.

The reference implementation, and what the tests assert against. It is also the
honest fallback on an unsupported platform.
"""

from __future__ import annotations

from .base import Injector


class BufferInjector(Injector):
    def __init__(self, initial: str = "") -> None:
        self.buffer = initial
        self.keystrokes = 0

    def type_text(self, text: str) -> None:
        self.buffer += text
        self.keystrokes += len(text)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        # Clamp rather than raise: the real backends cannot delete past the
        # start of a field either, they just silently do nothing.
        count = min(count, len(self.buffer))
        self.buffer = self.buffer[:-count] if count else self.buffer
        self.keystrokes += count
