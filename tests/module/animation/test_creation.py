from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    RED,
    AddTextLetterByLetter,
    AnimatedBoundary,
    Circle,
    Create,
    Cube,
    DrawBorderThenFill,
    Group,
    ImageMobject,
    Mobject,
    PMobject,
    Sphere,
    SpiralIn,
    Square,
    Text,
    Uncreate,
    Unwrite,
    VGroup,
    VMobject,
    Write,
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


@pytest.mark.parametrize(
    "animation", [Create, Uncreate, DrawBorderThenFill, Write, Unwrite]
)
def test_drawing_an_empty_group_is_a_no_op(animation):
    for group in (Group(), Group(Group())):
        anim = animation(group)
        anim.begin()
        anim.interpolate(0.5)
        anim.finish()
        assert not group.family_members_with_points()


@pytest.mark.parametrize(
    "animation", [Create, DrawBorderThenFill, Write, AnimatedBoundary]
)
def test_drawing_checks_children_even_inside_a_path(animation):
    image = ImageMobject(np.zeros((2, 2, 4), np.uint8))
    path = Square().add(Group(Circle(), image))
    with pytest.raises(TypeError, match="ImageMobject"):
        animation(path)


def test_create_keeps_parts_aligned_when_a_cloud_temporarily_has_no_points():
    cloud = PMobject().add_points([[0, 0, 0], [1, 0, 0]])
    square = Square()
    group = Group(cloud, square)
    expected_cloud, expected_square = cloud.points.copy(), square.points.copy()
    anim = Create(group)
    anim.begin()
    assert not cloud.has_points()
    anim.interpolate(0.5)
    anim.finish()
    np.testing.assert_allclose(cloud.points, expected_cloud)
    np.testing.assert_allclose(square.points, expected_square)
    with pytest.raises(TypeError, match="PMobject"):
        Write(group)


def test_write_preserves_the_strokes_of_nested_parts():
    child = Circle(stroke_color=BLUE)
    parent = Square(stroke_color=RED).add(child)
    outline = Write(Group(parent)).outline
    assert outline[0].get_stroke_color() == RED
    assert outline[0].submobjects[0].get_stroke_color() == BLUE


def test_animated_boundary_is_a_composite_for_paths_and_meshes():
    group = Group(Square(), Sphere(resolution=(8, 4)))
    boundary = AnimatedBoundary(group)
    assert isinstance(boundary, VMobject)
    assert not isinstance(boundary, Group)
    boundary.update(0.5)
    boundary.update(0.5)
    assert len(boundary.family_members_with_points()) == 4


def test_spiral_in_fades_images_and_preserves_individual_opacities():
    image = ImageMobject(np.full((2, 2, 4), 255, np.uint8)).set_opacity(0.5)
    initial_alpha = image.pixel_array[..., 3].copy()
    square, circle = Square(fill_opacity=0.25), Circle(fill_opacity=0.75)
    anim = SpiralIn(Group(image, Group(square, circle)))
    anim.begin()
    assert not image.pixel_array[..., 3].any()
    anim.finish()
    np.testing.assert_array_equal(image.pixel_array[..., 3], initial_alpha)
    assert square.get_fill_opacity() == pytest.approx(0.25)
    assert circle.get_fill_opacity() == pytest.approx(0.75)
