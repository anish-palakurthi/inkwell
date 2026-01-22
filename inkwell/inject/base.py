"""Injector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..revise import Action, Backspace, Insert


class InjectorError(RuntimeError):
    """A backend is unavailable or refused an operation."""


class Injector(ABC):
    """Sends keystrokes to the focused application.

    Backends are expected to be slow and occasionally to fail -- these are
    system calls into a window server. Callers should treat an exception as
    "this keystroke did not happen" and invalidate their revision buffer, since
    a partial edit leaves the field in a state the buffer no longer models.
    """

    @abstractmethod
    def type_text(self, text: str) -> None: ...

    @abstractmethod
    def backspace(self, count: int) -> None: ...

    def apply(self, actions: list[Action]) -> None:
        for action in actions:
            if isinstance(action, Backspace):
                if action.count:
                    self.backspace(action.count)
            elif isinstance(action, Insert):
                if action.text:
                    self.type_text(action.text)
            else:
                raise InjectorError(f"unknown action {action!r}")

    def close(self) -> None:
        return None

    def __enter__(self) -> "Injector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
