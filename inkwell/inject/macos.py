"""macOS backend, via Quartz event taps.

Needs Accessibility permission for the host process; without it the calls
silently succeed and nothing appears, which is a genuinely unpleasant failure
mode to debug. :meth:`QuartzInjector.check_permission` exists so the CLI can say
so at startup rather than leaving the user tapping at a dead pen.
"""

from __future__ import annotations

from .base import Injector, InjectorError

#: Sent as a unicode string on a keydown with no keycode, which is how you type
#: arbitrary text without mapping it onto the current keyboard layout.
_NO_KEYCODE = 0
_BACKSPACE_KEYCODE = 51

#: Quartz rejects unicode payloads past this in one event on some releases.
_MAX_CHUNK = 20


class QuartzInjector(Injector):
    def __init__(self) -> None:
        try:
            import Quartz  # noqa: F401
        except ImportError as exc:  # pragma: no cover - platform dependent
            raise InjectorError(
                "pyobjc is required for the macOS backend: pip install pyobjc-framework-Quartz"
            ) from exc

        import Quartz

        self._q = Quartz
        self._source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
        if self._source is None:  # pragma: no cover - platform dependent
            raise InjectorError("could not create a Quartz event source")

    def check_permission(self) -> bool:  # pragma: no cover - platform dependent
        """True when the host process may post events.

        Accessibility permission is per-binary, so this is False the first time
        a user runs the CLI from a new terminal and stays False until they grant
        it in System Settings.
        """
        try:
            return bool(self._q.AXIsProcessTrusted())
        except AttributeError:
            return True

    def _post(self, event) -> None:  # pragma: no cover - platform dependent
        self._q.CGEventPost(self._q.kCGHIDEventTap, event)

    def type_text(self, text: str) -> None:  # pragma: no cover - platform dependent
        for start in range(0, len(text), _MAX_CHUNK):
            chunk = text[start : start + _MAX_CHUNK]
            for down in (True, False):
                event = self._q.CGEventCreateKeyboardEvent(self._source, _NO_KEYCODE, down)
                self._q.CGEventKeyboardSetUnicodeString(event, len(chunk), chunk)
                self._post(event)

    def backspace(self, count: int) -> None:  # pragma: no cover - platform dependent
        for _ in range(max(0, count)):
            for down in (True, False):
                event = self._q.CGEventCreateKeyboardEvent(self._source, _BACKSPACE_KEYCODE, down)
                self._post(event)
