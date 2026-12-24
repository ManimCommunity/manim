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
    Rectangle,
    RemoveTextLetterByLetter,
    ShowIncreasingSubsets,
    ShowSubmobjectsOneByOne,
    Sphere,
    Square,
    Text,
    TypeWithCursor,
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
    outline = DrawBorderThenFill(group).outline
    assert [m.get_fill_opacity() for m in outline] == [0, 0]


def test_draw_border_then_fill_takes_vectorized_groups() -> None:
    animation = DrawBorderThenFill(VGroup(Square(), Circle()))
    animation.begin()
    animation.interpolate(0.5)


def opacities(mobjects):
    return [
        (round(mob.get_fill_opacity(), 6), round(mob.get_stroke_opacity(), 6))
        for mob in mobjects
    ]


def translucent_squares(n):
    return [Square().set_fill(opacity=0.2).set_stroke(opacity=0.5) for _ in range(n)]


def test_show_increasing_subsets_keeps_opacity():
    """Shown submobjects keep their own fill and stroke opacity (issue #3424)."""
    squares = VGroup(*translucent_squares(4))
    anim = ShowIncreasingSubsets(squares)
    anim.begin()
    anim.interpolate(0.5)
    assert opacities(squares) == [(0.2, 0.5)] * 2 + [(0, 0)] * 2
    anim.finish()
    assert opacities(squares) == [(0.2, 0.5)] * 4


def test_show_increasing_subsets_restores_opacity_attribute():
    """The fill_opacity attribute is restored too, as a number."""
    squares = VGroup(*translucent_squares(2))
    anim = ShowIncreasingSubsets(squares)
    anim.begin()
    anim.finish()
    assert [square.fill_opacity for square in squares] == [0.2, 0.2]


def test_show_increasing_subsets_with_overshooting_rate_function():
    """A rate function above 1 shows every submobject."""
    squares = VGroup(*translucent_squares(3))
    anim = ShowIncreasingSubsets(squares, rate_func=lambda t: 1.5)
    anim.begin()
    anim.interpolate(0.5)
    assert opacities(squares) == [(0.2, 0.5)] * 3


def test_remove_after_add_text_letter_by_letter_keeps_opacity():
    """Created before the first one ran, the second animation still knows the opacity."""
    text = Text("Hi", fill_opacity=0.5)
    add, remove = AddTextLetterByLetter(text), RemoveTextLetterByLetter(text)
    add.begin()
    add.finish()
    remove.begin()
    assert [round(letter.get_fill_opacity(), 6) for letter in text] == [0.5, 0.5]


def test_show_submobjects_one_by_one_keeps_opacity():
    """The shown submobject keeps its own fill and stroke opacity."""
    squares = translucent_squares(3)
    anim = ShowSubmobjectsOneByOne(squares)
    anim.begin()
    anim.interpolate(0.5)
    assert opacities(squares) == [(0, 0), (0.2, 0.5), (0, 0)]


def test_add_text_letter_by_letter_keeps_opacity():
    """Letters keep the opacity of the text."""
    text = Text("Hi", fill_opacity=0.5)
    anim = AddTextLetterByLetter(text)
    anim.begin()
    anim.finish()
    assert [round(letter.get_fill_opacity(), 6) for letter in text] == [0.5, 0.5]


def test_type_with_cursor_keeps_opacity():
    """Letters keep the opacity of the text when typed with a cursor."""
    text = Text("Hi", fill_opacity=0.5)
    letters = list(text)
    anim = TypeWithCursor(text, Rectangle(width=0.1, height=0.5))
    anim.begin()
    anim.finish()
    assert [round(letter.get_fill_opacity(), 6) for letter in letters] == [0.5, 0.5]


def test_show_increasing_subsets_preserves_nested_paints() -> None:
    square = Square().set_fill(opacity=[0.2, 0.6])
    square.set_stroke(opacity=0.3, background=True)
    sphere = Sphere().set_fill(opacity=0.4)
    group = Group(Group(square, sphere))
    animation = ShowIncreasingSubsets(group)
    animation.begin()
    animation.finish()
    np.testing.assert_allclose(square.get_fill_opacities(), [0.2, 0.6])
    assert square.get_stroke_opacity(background=True) == pytest.approx(0.3)
    assert sphere.get_fill_opacity() == pytest.approx(0.4)


def test_show_increasing_subsets_preserves_vertex_alpha() -> None:
    sphere = Sphere(resolution=(4, 4))
    colors = np.ones((len(sphere.points), 4))
    colors[:, 3] = np.linspace(0, 1, len(colors))
    sphere.set_vertex_colors(colors)
    outlines = np.ones((len(sphere.get_faces()), 4))
    outlines[:, 3] = np.linspace(1, 0, len(outlines))
    sphere.set_outline_colors(outlines)
    animation = ShowIncreasingSubsets(Group(sphere))
    animation.begin()
    animation.finish()
    np.testing.assert_allclose(sphere.rgbas, colors)
    np.testing.assert_allclose(sphere.stroke_rgbas, outlines)
