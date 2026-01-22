import pytest

from inkwell.inject import BufferInjector, open_injector
from inkwell.inject.base import Injector, InjectorError
from inkwell.revise import Backspace, Insert


def test_buffer_injector_types_and_deletes():
    inj = BufferInjector()
    inj.type_text("hello")
    inj.backspace(2)

    assert inj.buffer == "hel"
    assert inj.keystrokes == 7


def test_buffer_backspace_clamps_at_empty():
    inj = BufferInjector()
    inj.type_text("hi")
    inj.backspace(10)  # more than is there

    assert inj.buffer == ""


def test_apply_dispatches_actions():
    inj = BufferInjector(initial="cat")
    inj.apply([Backspace(2), Insert("ol")])

    assert inj.buffer == "col"


def test_apply_ignores_empty_actions():
    inj = BufferInjector(initial="x")
    inj.apply([Backspace(0), Insert("")])

    assert inj.buffer == "x"
    assert inj.keystrokes == 0


def test_apply_rejects_unknown_action():
    inj = BufferInjector()
    with pytest.raises(InjectorError):
        inj.apply([object()])


def test_open_injector_buffer_backend():
    assert isinstance(open_injector("buffer"), BufferInjector)


def test_open_injector_unknown_backend():
    with pytest.raises(InjectorError):
        open_injector("nonesuch")


def test_open_injector_auto_always_returns_something():
    """auto must degrade to the buffer rather than failing to start."""
    assert isinstance(open_injector("auto"), Injector)


def test_context_manager_closes():
    with BufferInjector() as inj:
        inj.type_text("x")
    assert inj.buffer == "x"
