"""Stylable: the styling of paths and meshes, written once, and groups that style
their Stylable members.
"""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    GREEN,
    RED,
    Circle,
    Cube,
    Dot3D,
    Group,
    ImageMobject,
    Sphere,
    Square,
    VGroup,
)
from manim.mobject.base.stylable import Stylable


def _image():
    return ImageMobject(np.full((4, 4, 4), 255, dtype=np.uint8))


def test_paths_and_meshes_take_a_style_through_one_rule():
    square, sphere = Square(), Sphere()
    for mob in (square, sphere):
        assert isinstance(mob, Stylable)
        mob.set_fill(RED, 0.5).set_stroke(BLUE, 3)
        assert mob.get_fill_color().to_hex() == RED.to_hex()
        assert mob.get_fill_opacity() == pytest.approx(0.5)
        assert mob.get_stroke_width() == 3


def test_family_reaches_stylable_mobjects_through_others():
    # A path inside a plain group inside a group is reached; the image is passed
    # over. A path's own submobjects follow it.
    inner = Circle()
    labelled = Square().add(Circle())
    group = Group(Group(inner, _image()), labelled)
    group.set_fill(GREEN, 1)
    assert inner.get_fill_color().to_hex() == GREEN.to_hex()
    assert labelled.submobjects[0].get_fill_color().to_hex() == GREEN.to_hex()
    labelled.set_fill(RED, 1, family=False)
    assert labelled.get_fill_color().to_hex() == RED.to_hex()
    assert labelled.submobjects[0].get_fill_color().to_hex() == GREEN.to_hex()


def test_match_style_pairs_submobjects_also_through_plain_groups():
    target = Group(Group(Circle(), Circle()), Sphere())
    source = Group(
        Group(Circle().set_fill(RED, 1), Circle().set_fill(BLUE, 1)),
        Square().set_fill(GREEN, 1),
    )
    target.match_style(source)
    first, second = target[0]
    assert first.get_fill_color().to_hex() == RED.to_hex()
    assert second.get_fill_color().to_hex() == BLUE.to_hex()
    assert target[1].fill_color.to_hex() == GREEN.to_hex()


def test_match_style_reaches_the_submobjects_of_a_path():
    target = Square().add(Circle())
    target.match_style(Square().set_fill(RED, 1).add(Circle().set_fill(BLUE, 1)))
    assert target.get_fill_color().to_hex() == RED.to_hex()
    assert target.submobjects[0].get_fill_color().to_hex() == BLUE.to_hex()


def test_match_style_without_family_takes_only_the_own_style():
    target = Square().add(Circle())
    target.match_style(
        Square().set_fill(RED, 1).add(Circle().set_fill(BLUE, 1)), family=False
    )
    assert target.get_fill_color().to_hex() == RED.to_hex()
    assert target.submobjects[0].get_fill_color().to_hex() != BLUE.to_hex()


def test_a_stylable_takes_the_style_of_a_plain_group():
    sphere = Sphere().match_style(Group(Square().set_fill(RED, 1)), family=False)
    assert sphere.fill_color.to_hex() == RED.to_hex()


def test_a_mesh_keeps_its_opacity_when_recolored():
    sphere = Sphere().set_fill(opacity=0.3)
    sphere.set_fill(RED)
    assert sphere.fill_opacity == pytest.approx(0.3)


def test_groups_style_their_members_and_raise_without_any():
    group = Group(Square(), Sphere(), _image())
    group.set_fill(RED, 0.4)
    assert group[0].get_fill_color().to_hex() == RED.to_hex()
    assert group[1].fill_color.to_hex() == RED.to_hex()
    with pytest.raises(TypeError, match="no members with a fill or an outline"):
        Group(_image()).set_fill(RED)
    Group().set_fill(RED)  # nothing to style, nothing wrong


def test_groups_scale_the_outlines_of_their_members():
    group = Group(Square().set_stroke(width=4), Sphere().set_stroke(width=2))
    group.scale(0.5, scale_stroke=True)
    assert group[0].get_stroke_width() == 2
    assert group[1].stroke_width == 1


def test_a_cube_is_a_group_of_faces_in_its_style():
    cube = Cube(fill_color=RED, fill_opacity=0.4, stroke_width=1)
    assert isinstance(cube, Group)
    assert {f.fill_color.to_hex() for f in cube} == {RED.to_hex()}
    assert {round(f.fill_opacity, 6) for f in cube} == {0.4}
    assert {f.stroke_width for f in cube} == {1}


def test_vector_groups_hold_paths_only():
    with pytest.raises(TypeError, match="Group instead"):
        VGroup(Square(), Dot3D())


def test_rotating_a_group_turns_the_gradients_of_its_paths():
    from manim import PI

    path = Square().set_fill([RED, BLUE], opacity=1)
    group = Group(path, Sphere())
    direction = path.fill.direction.copy()
    group.rotate(PI / 2)
    np.testing.assert_allclose(
        path.fill.direction, [-direction[1], direction[0], 0], atol=1e-9
    )


def test_fading_a_mesh_fades_its_outlines_and_keeps_its_vertex_alphas():
    face = Cube().set_stroke(RED, 2)[0]
    face.set_vertex_colors(np.array([[1, 0, 0, 1.0], [0, 1, 0, 0.5]] * 2))
    face.fade(0.5)
    np.testing.assert_allclose(np.array(face.rgbas)[:, 3], [0.5, 0.25] * 2)
    np.testing.assert_allclose(np.array(face.stroke_rgbas)[:, 3], 0.5)


def test_fading_a_path_fades_its_fill_and_both_outlines():
    square = Square().set_fill(RED, 1).set_stroke(BLUE, opacity=1)
    square.set_background_stroke(opacity=0.8)
    square.fade(0.5)
    assert square.get_fill_opacity() == 0.5
    assert square.get_stroke_opacity() == 0.5
    assert square.get_stroke_opacity(background=True) == pytest.approx(0.4)


def test_mesh_outline_widths_are_stored_as_non_negative_floats():
    sphere = Sphere(resolution=(4, 4))
    sphere.set_stroke(width=-1)
    assert sphere.stroke_width == 0.0
    sphere.set_stroke(width=np.int64(2))
    assert type(sphere.stroke_width) is float


def test_color_and_opacity_reach_every_member_of_a_family():
    image, nested = _image(), _image()
    outer = Sphere(resolution=(4, 4))
    inner = Sphere(resolution=(4, 4)).add(nested)
    outer.add(inner)
    group = Group(image, Square(), outer)
    group.set_opacity(0.3)
    for img in (image, nested):
        assert int(img.pixel_array[0, 0, 3]) == int(255 * 0.3)
    outer.set_color(RED)
    assert nested.pixel_array[0, 0, :3].tolist() == [252, 98, 85]
    outer.fade(0.5)
    assert int(nested.pixel_array[0, 0, 3]) == int(255 * 0.5)


def test_groups_report_the_style_match_style_takes():
    # The first member with points; without one, the first member.
    for members, color in (
        ([Square().set_fill(RED, 1).clear_points(), Square().set_fill(BLUE, 1)], BLUE),
        ([Square().set_fill(RED, 1).clear_points()], RED),
    ):
        group = Group(*members, _image())
        target = Square()
        target.match_style(group)
        assert group.get_fill_color() == target.get_fill_color() == color


def test_property_setters_reach_the_family():
    # Review of #5178 (GniLudio): fill_color reached the family, fill_opacity not.
    for name, value in (
        ("fill_opacity", 0.3),
        ("stroke_opacity", 0.4),
        ("background_stroke_opacity", 0.5),
    ):
        path = Square().add(Circle())
        setattr(path, name, value)
        assert getattr(path.submobjects[0], name) == pytest.approx(value)
    cylinder = __import__("manim").Cylinder()
    cylinder.fill_color = RED
    assert {m.fill_color.to_hex() for m in cylinder.submobjects} == {RED.to_hex()}
