from __future__ import annotations

import numpy as np
import pytest

from manim import (
    RED,
    AddTextLetterByLetter,
    Circle,
    Cube,
    DrawBorderThenFill,
    Group,
    ImageMobject,
    Mobject,
    Sphere,
    Square,
    Text,
    VGroup,
)


def test_non_empty_text_creation():
    """Check if AddTextLetterByLetter works for non-empty text."""
    s = Text("Hello")
    anim = AddTextLetterByLetter(s)
    assert anim.mobject.text == "Hello"


def test_empty_text_creation():
    """Ensure ValueError is raised for empty text."""
    with pytest.raises(ValueError, match="does not seem to contain any characters"):
        AddTextLetterByLetter(Text(""))


def test_whitespace_text_creation():
    """Ensure ValueError is raised for whitespace-only text, assuming the whitespace characters have no points."""
    with pytest.raises(ValueError, match="does not seem to contain any characters"):
        AddTextLetterByLetter(Text("    "))


def test_run_time_for_non_empty_text(config):
    """Ensure the run_time is calculated correctly for non-empty text."""
    s = Text("Hello")
    run_time_per_char = 0.1
    expected_run_time = np.max((1 / config.frame_rate, run_time_per_char)) * len(s.text)
    anim = AddTextLetterByLetter(s, time_per_char=run_time_per_char)
    assert anim.run_time == expected_run_time


@pytest.mark.parametrize(
    "mobject",
    [Group(Square(), ImageMobject(np.zeros((2, 2, 4), np.uint8))), Mobject()],
    ids=["Group", "Mobject"],
)
def test_draw_border_then_fill_refuses_non_vectorized_mobjects(
    mobject: Mobject,
) -> None:
    with pytest.raises(TypeError, match="only works for vectorized Mobjects"):
        DrawBorderThenFill(mobject)


def test_draw_border_then_fill_takes_groups_of_paths_and_meshes() -> None:
    for group in (Group(Square(), Circle()), Group(Square(), Sphere()), Cube()):
        animation = DrawBorderThenFill(group)
        animation.begin()
        animation.interpolate(0.5)
        animation.finish()


def test_the_outline_of_a_group_has_no_fill() -> None:
    group = Group(Square().set_fill(RED, 1), Sphere().set_fill(RED, 1))
    animation = DrawBorderThenFill(group)
    animation.begin()
    assert [m.get_fill_opacity() for m in animation.outline] == [0, 0]


def test_draw_border_then_fill_takes_vectorized_groups() -> None:
    animation = DrawBorderThenFill(VGroup(Square(), Circle()))
    animation.begin()
    animation.interpolate(0.5)
