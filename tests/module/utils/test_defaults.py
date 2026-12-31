from __future__ import annotations

import pytest

from manim import (
    BLUE,
    RED,
    WHITE,
    Animation,
    Create,
    Mobject,
    Rotate,
    Square,
    Uncreate,
    VMobject,
)
from manim.utils.defaults import settable_defaults


@settable_defaults
class Base:
    def __init__(self, *args, first=1, second=2):
        self.args = args
        self.values = first, second


class WithInit(Base):
    def __init__(self, *, third=3, **kwargs):
        super().__init__(**kwargs)
        self.third = third


class WithoutInit(Base):
    pass


@pytest.fixture(autouse=True)
def restore():
    yield
    for cls in (Base, WithInit, WithoutInit, Mobject, Animation, Create, Uncreate):
        cls.set_default()


def test_sets_and_restores_defaults():
    init = Base.__init__
    Base.set_default(first=10)
    assert Base("a").values == (10, 2)
    assert Base("a").args == ("a",)
    assert Base(first=5).values == (5, 2)
    Base.set_default()
    assert Base().values == (1, 2)
    assert Base.__init__ is init


def test_later_calls_add_to_earlier_ones():
    Base.set_default(first=10)
    Base.set_default(second=20)
    assert Base().values == (10, 20)
    Base.set_default(first=100)
    assert Base().values == (100, 20)
    Base.set_default()
    assert Base().values == (1, 2)


def test_restoring_unchanged_defaults_does_nothing():
    for cls in (Base, WithInit, WithoutInit):
        cls.set_default()
        assert cls().values == (1, 2)


@pytest.mark.parametrize("subclass", [WithInit, WithoutInit])
def test_subclasses_follow_their_base_unless_they_have_own_defaults(subclass):
    Base.set_default(first=10)
    assert subclass().values == (10, 2)
    subclass.set_default(first=100)
    assert subclass().values == (100, 2)
    assert Base().values == (10, 2)
    subclass.set_default()
    assert subclass().values == (10, 2)
    Base.set_default()
    assert subclass().values == (1, 2)
    Base.set_default(second=20)
    assert subclass().values == (1, 20)


def test_defaults_of_own_arguments():
    WithInit.set_default(third=30)
    assert WithInit().third == 30
    assert WithInit(third=0).third == 0


def test_a_class_created_in_between_can_be_restored():
    Base.set_default(first=10)

    class Late(Base):
        pass

    assert Late().values == (10, 2)
    Base.set_default()
    assert Late().values == (1, 2)


@pytest.mark.parametrize("cls", [Mobject, Animation, Square, Rotate])
def test_mobjects_and_animations_have_the_method(cls):
    base = Mobject if issubclass(cls, Mobject) else Animation
    assert cls.set_default.__qualname__ == f"{base.__name__}.set_default"
    assert cls.set_default.__module__ == base.__module__


def test_mobject_itself():
    Mobject.set_default(color=RED)
    assert Mobject().color == RED
    assert Mobject(color=BLUE).color == BLUE
    Mobject.set_default()
    assert Mobject().color == WHITE


def test_mobject_subclasses():
    VMobject.set_default(fill_opacity=0.5)
    Square.set_default(color=RED)
    try:
        assert (Square().color, Square().fill_opacity) == (RED, 0.5)
    finally:
        VMobject.set_default()
        Square.set_default()
    assert (Square().color, Square().fill_opacity) == (WHITE, 0)


def test_animations():
    Uncreate.set_default(run_time=3)
    assert Uncreate(Square()).run_time == 3
    Uncreate.set_default()
    Create.set_default(run_time=2)
    assert Uncreate(Square()).run_time == 2
    Create.set_default()
    assert Uncreate(Square()).run_time == 1
