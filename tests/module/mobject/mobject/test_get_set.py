from __future__ import annotations

import pytest

from manim.mobject.mobject import Mobject


def test_generic_set():
    m = Mobject()
    m.set(test=0)

    assert m.test == 0


def test_missing_getters_and_setters_are_not_synthesized():
    m = Mobject().set(test=0)
    assert not hasattr(m, "get_test")
    assert not hasattr(m, "set_test")


def test_nonexistent_attr():
    m = Mobject()

    with pytest.raises(AttributeError, match="object has no attribute"):
        m.test
