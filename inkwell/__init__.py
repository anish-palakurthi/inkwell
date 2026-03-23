"""Handwriting input driver for inertial stylus hardware.

Reads a motion stream from a pen, reconstructs what was written, and types it
into whatever application has focus.
"""

from .pipeline import Pipeline, run_session
from .protocol import Frame, parse_frame
from .synth import PenConfig, SyntheticPen
from .templates import TemplateSet

__version__ = "0.3.0"

__all__ = [
    "Pipeline",
    "run_session",
    "Frame",
    "parse_frame",
    "SyntheticPen",
    "PenConfig",
    "TemplateSet",
    "__version__",
]
