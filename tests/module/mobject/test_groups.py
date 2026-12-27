"""Groups hold any mobjects and pass styles down to the members that have them;
a group is not a path, and its class never depends on its members.
"""

from __future__ import annotations


import numpy as np
import pytest

from manim import (
    BLUE,
    GREEN,
    ORIGIN,
    PI,
    RED,
    RIGHT,
    UP,
    Circle,
    Group,
    ImageMobject,
    Mobject,
    PMobject,
    Sphere,
    Square,
    Text,
    Torus,
    VGroup,
    VMobject,
)
from manim.appearance.material import PbrMaterial, UnlitMaterial


def _image():
    return ImageMobject(np.full((4, 4, 4), 255, dtype=np.uint8))


def _paths():
    return Group(Square(), Circle())


def _meshes():
    return Group(Sphere(radius=0.5, resolution=(8, 4)), Torus(resolution=(8, 4)))


def _mixed():
    return Group(Square(), Sphere(radius=0.5, resolution=(8, 4)), _image())


def _hex(color):
    return color.to_hex()


# --- One group --------------------------------------------------------------


def test_there_is_one_group_class():
    assert VGroup is Group
    for members in ([Square()], [Sphere()], [_image()], [Square(), Sphere()], []):
        assert type(Group(*members)) is Group


def test_a_group_is_not_a_path_and_says_so():
    group = _paths()
    assert not isinstance(group, VMobject)
    with pytest.raises(TypeError, match="not a path"):
        group.point_from_proportion(0.5)
    with pytest.raises(AttributeError, match="get_anchors"):
        group.get_anchors()


def test_adding_never_changes_what_a_group_can_do():
    group = Group(Square())
    group.add(Sphere(), _image(), Mobject(), PMobject())
    assert type(group) is Group
    group.set_fill(RED)  # still styles the members that have a fill
    assert _hex(group[0].get_fill_color()) == _hex(RED)
    assert _hex(group[1].fill_color) == _hex(RED)


@pytest.mark.parametrize(
    "build",
    [
        lambda: Group([Square(), Circle()]),
        lambda: Group(Square() for _ in range(3)),
        lambda: Group(Square(), [Circle(), Sphere()]),
    ],
    ids=["list", "generator", "mobject and list"],
)
def test_iterables_of_members_are_unpacked(build):
    assert all(isinstance(m, Mobject) for m in build().submobjects)


@pytest.mark.parametrize("value", [3, 2.5, "text", None, object()])
def test_groups_refuse_what_is_not_a_mobject_and_say_where(value):
    with pytest.raises(TypeError, match=r"Only mobjects can be added") as error:
        Group(Square(), value)
    assert repr(value) in str(error.value)
    assert "parameter 1" in str(error.value)


def test_a_group_cannot_contain_itself():
    group = _mixed()
    with pytest.raises(ValueError):
        group.add(group)


def test_subclasses_and_keyword_arguments():
    class Row(VGroup):
        def __init__(self, count: int = 2, **kwargs):
            super().__init__(*(Square() for _ in range(count)), **kwargs)

    row = Row(3, name="row", z_index=2)
    assert (len(row), row.name, row.z_index) == (3, "row", 2)
    assert type(row.copy()) is Row


@pytest.mark.parametrize("kw", ["color", "fill_color", "stroke_width", "material"])
def test_style_arguments_of_the_constructor_raise(kw):
    with pytest.raises(TypeError, match=r"call .set_"):
        Group(Square(), **{kw: RED})


def test_style_is_not_stored_on_the_handle():
    a, b = Square(), Circle(color=BLUE)
    handle = Group(a).set_color(RED)
    handle.add(b)
    assert b.get_color() == BLUE
    a.set_color(GREEN)
    assert handle.get_color() == handle.color == GREEN
    handle.remove(a)
    assert handle.color == BLUE
    handle.color = RED
    assert b.get_color() == RED


def test_family_styling_skips_unsupported_branches_and_visits_shared_members_once():
    class CountingSquare(Square):
        calls = 0

        def set_fill(self, *args, **kwargs):
            self.calls += 1
            return super().set_fill(*args, **kwargs)

    square = CountingSquare(fill_opacity=1)
    square.calls = 0
    group = Group(Group(_image()), Group(square), VMobject().add(square))
    group.set_fill(RED)
    assert square.calls == 1
    assert square.get_fill_color() == RED
    group.fade(0.5)
    assert square.get_fill_opacity() == pytest.approx(0.5)


def test_opacity_reaches_images_in_vector_composites():
    image = _image()
    Square().add(Group(image)).set_opacity(0.5)
    assert image.pixel_array[..., 3].max() == 127


# --- Container behavior ------------------------------------------------------


def test_groups_index_iterate_slice_and_measure_like_lists():
    a, b, c = Square(), Sphere(), _image()
    group = Group(a, b, c)
    assert len(group) == 3
    assert list(group) == [a, b, c]
    assert group[0] is a
    assert group[-1] is c
    assert list(group[1:]) == [b, c]
    assert type(group[1:]) is Group
    group[0] = Circle()
    assert isinstance(group[0], Circle)


def test_groups_are_members_unless_unpacked():
    row = Group[Square](Square(), Square())
    grid = Group[Group[Square]]().add(row)
    assert grid[0] is row
    assert list(Group().add(*row)) == row.submobjects
    with pytest.raises(ValueError, match="same member"):
        row[0] = row[1]
    with pytest.raises(ValueError, match="itself"):
        grid[0] = grid


def test_operators_add_and_remove_members():
    square, sphere = Square(), Sphere()
    group = Group(square)
    plus = group + sphere
    assert list(plus) == [square, sphere]
    assert list(group) == [square]
    assert list(plus - square) == [sphere]
    group += sphere
    group -= square
    assert list(group) == [sphere]


def test_repr_and_str():
    assert repr(Group(Square(), Sphere())) == "Group(Square, Sphere)"
    assert str(Group(Square())) == "Group of 1 submobject"


# --- Styles pass down -------------------------------------------------------


def test_styles_reach_every_member_that_has_them():
    group = _mixed()
    group.set_fill(RED, 0.5).set_stroke(BLUE, 3)
    square, sphere, image = group
    assert _hex(square.get_fill_color()) == _hex(RED)
    assert square.get_fill_opacity() == pytest.approx(0.5)
    assert square.get_stroke_width() == 3
    assert _hex(sphere.fill_color) == _hex(RED)
    assert sphere.stroke_width == 3
    group.set_opacity(0.3)
    assert square.get_fill_opacity() == pytest.approx(0.3)
    assert image.pixel_array[..., 3].max() == int(255 * 0.3)


def test_styles_reach_into_nested_groups_and_submobjects_of_paths():
    inner = Group(Square(), Sphere())
    labelled = Square().add(Text("a"))
    group = Group(inner, labelled, _image())
    group.set_fill(GREEN)
    for mob in (
        inner[0],
        labelled,
        *labelled.submobjects[0].family_members_with_points(),
    ):
        assert _hex(mob.get_fill_color()) == _hex(GREEN)
    assert _hex(inner[1].fill_color) == _hex(GREEN)


def test_a_path_with_an_image_in_its_family_styles_itself():
    path = Square().add(_image())
    path.set_fill(RED).set_stroke(BLUE).set_material(PbrMaterial())
    assert _hex(path.get_fill_color()) == _hex(RED)


def test_a_style_nothing_has_raises():
    with pytest.raises(TypeError, match=r"ImageMobject has no fill"):
        _image().set_fill(RED)
    with pytest.raises(TypeError, match=r"Group has no fill \(nor do its"):
        Group(_image(), Mobject()).set_fill(RED)
    with pytest.raises(TypeError, match="has no material"):
        _paths().set_material(UnlitMaterial(), family=False)


def test_empty_groups_and_groups_of_groups_style_without_error():
    Group().set_fill(RED).set_stroke(BLUE).set_opacity(0.5)
    Group(Group(), Group(Group())).set_fill(RED)


def test_getters_give_the_first_member_with_the_style():
    # The image cannot take a fill and outline via set_style.
    group = Group(_image(), Square().set_fill(RED, 1).set_stroke(BLUE, 7), Sphere())
    assert _hex(group.get_fill_color()) == _hex(RED)
    assert group.get_fill_opacity() == 1
    assert _hex(group.get_stroke_color()) == _hex(BLUE)
    assert group.get_stroke_width() == 7
    assert group.get_style()["stroke_width"] == 7
    assert Group(*group[1:]).get_style()["stroke_width"] == 7


def test_match_style_pairs_members():
    group = Group(Square(), Sphere(), _image())
    styles = [Circle().set_fill(c, 1) for c in (RED, BLUE, GREEN)]
    group.match_style(Group(*styles))
    assert _hex(group[0].get_fill_color()) == _hex(RED)
    assert _hex(group[1].fill_color) == _hex(BLUE)  # the image is skipped
    Square().match_style(group)  # takes the first member's style


def test_set_color_and_gradients_spread_over_members():
    group = Group(Square(), Sphere(), _image()).set_color(RED)
    assert {_hex(group[0].get_color()), _hex(group[1].fill_color)} == {_hex(RED)}
    paths = Group(Square(), Circle()).set_color_by_gradient(RED, BLUE)
    assert [_hex(m.get_color()) for m in paths] == [_hex(RED), _hex(BLUE)]


def test_material_and_depth_sorting_reach_paths_and_meshes():
    labelled = Square().add(Circle())
    group = Group(Group(labelled), Sphere(), _image())
    group.set_material(UnlitMaterial()).set_sort_by_depth(True)
    assert labelled.material == UnlitMaterial()
    assert group[1].material == UnlitMaterial()
    assert labelled.sort_by_depth
    assert labelled.submobjects[0].sort_by_depth
    # Called on a path itself, it reaches the path's submobjects too.
    alone = Square().add(Circle())
    alone.set_sort_by_depth(True)
    assert alone.submobjects[0].sort_by_depth


def test_scaling_strokes_reaches_every_member_with_an_outline():
    group = Group(Square().set_stroke(width=4), Group(Circle().set_stroke(width=0)))
    group.scale(0.5, scale_stroke=True)
    assert group[0].get_stroke_width() == 2
    assert group[1][0].get_stroke_width() == 0


def test_rotating_turns_gradients_of_paths_in_any_group():
    group = Group(Square().set_fill([RED, BLUE], opacity=1), Sphere())
    direction = group[0].fill.direction.copy()
    group.rotate(PI / 2)
    np.testing.assert_allclose(
        group[0].fill.direction, [-direction[1], direction[0], 0]
    )


def test_moving_a_group_moves_every_kind_of_member():
    def move(mobject):
        return (
            mobject.shift(UP)
            .scale(2, about_point=ORIGIN)
            .rotate(1.0, about_point=ORIGIN)
        )

    group = _mixed().arrange(RIGHT, buff=0.5)
    loose = [move(m.copy()) for m in group]
    move(group)
    for member, alone in zip(group, loose, strict=True):
        assert member.points.size > 0
        np.testing.assert_allclose(member.points, alone.points, atol=1e-9)


def test_bounding_boxes_use_path_anchors():
    # Handles lie off the curve: edges (get_top, arrange, next_to) of a path in a
    # group come from its anchors, as for the path alone.
    path = VMobject().set_points([[0, 0, 0], [0, 3, 0], [1, 3, 0], [1, 0, 0]])
    assert path.get_top()[1] == pytest.approx(0)
    assert Group(path).get_top()[1] == pytest.approx(0)
    assert Group(path, Square().shift(UP)).get_top()[1] == pytest.approx(2)
