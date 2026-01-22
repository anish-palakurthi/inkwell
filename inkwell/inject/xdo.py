"""X11 backend, shelling out to xdotool.

Calling libxdo through ctypes would avoid a process per keystroke, but xdotool
is what is actually installed on the machines this has been run on, and the
per-call cost is invisible next to handwriting speed. Wayland is not supported:
there is no equivalent global injection path, and the honest answer is that this
backend does not work there.
"""

from __future__ import annotations

import os
import shutil
import subprocess

from .base import Injector, InjectorError

_TIMEOUT_S = 5.0


class XdoInjector(Injector):
    def __init__(self, binary: str = "xdotool") -> None:
        path = shutil.which(binary)
        if path is None:
            raise InjectorError(f"{binary} not found on PATH")
        if not os.environ.get("DISPLAY"):
            raise InjectorError("no DISPLAY set; the X11 backend needs an X session")
        self._binary = path

    def _run(self, *args: str) -> None:
        try:
            subprocess.run(
                [self._binary, *args],
                check=True,
                timeout=_TIMEOUT_S,
                capture_output=True,
            )
        except subprocess.CalledProcessError as exc:
            raise InjectorError(f"xdotool failed: {exc.stderr.decode(errors='replace')}") from exc
        except subprocess.TimeoutExpired as exc:
            raise InjectorError("xdotool timed out") from exc

    def type_text(self, text: str) -> None:
        if text:
            # --clearmodifiers stops a held shift from mangling the payload.
            self._run("type", "--clearmodifiers", "--delay", "0", text)

    def backspace(self, count: int) -> None:
        if count > 0:
            self._run("key", "--clearmodifiers", "--repeat", str(count), "BackSpace")
