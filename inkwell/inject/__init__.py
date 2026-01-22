"""Platform backends that put text into whatever application has focus."""

from .base import Injector, InjectorError
from .buffer import BufferInjector

__all__ = ["Injector", "InjectorError", "BufferInjector", "open_injector"]


def open_injector(name: str = "auto"):
    """Pick a backend.

    ``auto`` resolves per platform and falls back to the in-memory buffer, which
    means an unsupported platform degrades to a driver that recognises correctly
    and types nowhere, rather than refusing to start.
    """
    import sys

    if name == "buffer":
        return BufferInjector()

    if name in ("auto", "macos") and sys.platform == "darwin":
        from .macos import QuartzInjector

        try:
            return QuartzInjector()
        except InjectorError:
            if name == "macos":
                raise
            return BufferInjector()

    if name in ("auto", "xdo") and sys.platform.startswith("linux"):
        from .xdo import XdoInjector

        try:
            return XdoInjector()
        except InjectorError:
            if name == "xdo":
                raise
            return BufferInjector()

    if name != "auto":
        raise InjectorError(f"unknown injector backend: {name}")

    return BufferInjector()
