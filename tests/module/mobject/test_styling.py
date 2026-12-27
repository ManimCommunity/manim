"""The styling of paths and meshes (their own methods, with the family walk of
``manim.mobject._styling``), and of the groups the library makes of them: solids,
polyhedron faces, graphs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from manim import (
    BLUE,
    GREEN,
    RED,
    Circle,
    Cube,
    Cylinder,
    Dodecahedron,
    Dot3D,
    Graph,
    Group,
    ImageMobject,
    Mobject,
    Sphere,
    Square,
    VGroup,
)


def _image():
    return ImageMobject(np.full((4, 4, 4), 255, dtype=np.uint8))


@pytest.mark.parametrize("make", [Square, Sphere], ids=["path", "mesh"])
def test_paths_and_meshes_have_the_same_styling_methods(
    make: Callable[[], Square | Sphere],
) -> None:
    mob = make().set_fill(RED, 0.5).set_stroke(BLUE, 3)
    assert mob.get_fill_color().to_hex() == RED.to_hex()
    assert mob.get_fill_opacity() == pytest.approx(0.5)
    assert mob.get_stroke_width() == 3
    mob.set_opacity(0.2).fade(0.5)
    assert mob.get_fill_opacity() == pytest.approx(0.1)


def test_mesh_styles_take_iterators_and_rgb_values() -> None:
    group = Group(Sphere(), Sphere())
    group.set_fill(iter([RED]), iter([0.4]))
    capped = Cylinder().set_fill(iter([RED]), iter([0.4]))
    assert capped.get_fill_color() == RED
    assert capped.get_fill_opacity() == pytest.approx(0.4)
    group.set_stroke((BLUE,), opacity=(0.7,))
    for mesh in group:
        assert mesh.get_fill_color() == RED
        assert mesh.get_fill_opacity() == pytest.approx(0.4)
        assert mesh.get_stroke_color() == BLUE
        assert mesh.get_stroke_opacity() == pytest.approx(0.7)
        mesh.set_fill(np.array([1.0, 0.0, 0.0]))
        assert mesh.get_fill_color().to_hex() == "#FF0000"


@pytest.mark.parametrize("count", [3, 4])
def test_mesh_distinguishes_packed_colors_from_channels(count: int) -> None:
    colors = [0xFF0000, 0x00FF00, 0x0000FF, 0xFFFFFF][:count]
    mesh = Sphere(resolution=(4, 4))
    mesh.set_fill(colors).set_stroke(np.array(colors))
    stops = ["#FF0000", "#00FF00", "#0000FF", "#FFFFFF"][:count]
    expected = Sphere(resolution=(4, 4)).set_fill(stops).set_stroke(stops)
    np.testing.assert_array_equal(mesh.rgbas, expected.rgbas)
    np.testing.assert_array_equal(mesh.stroke_rgbas, expected.stroke_rgbas)
    mesh.set_fill([0, 255, 0, 255][:count])
    assert mesh.get_fill_color().to_hex() == "#00FF00"


def test_vector_groups_accept_meshes_alongside_paths() -> None:
    group = VGroup(Square(), Dot3D()).set_fill(RED)
    assert all(member.get_fill_color() == RED for member in group)


def test_match_style_reaches_the_submobjects_of_a_path() -> None:
    target = Square().add(Circle())
    target.match_style(Square().set_fill(RED, 1).add(Circle().set_fill(BLUE, 1)))
    assert target.get_fill_color().to_hex() == RED.to_hex()
    assert target.submobjects[0].get_fill_color().to_hex() == BLUE.to_hex()


def test_match_style_without_family_takes_only_the_own_style() -> None:
    target = Square().add(Circle())
    target.match_style(
        Square().set_fill(RED, 1).add(Circle().set_fill(BLUE, 1)), family=False
    )
    assert target.get_fill_color().to_hex() == RED.to_hex()
    assert target.submobjects[0].get_fill_color().to_hex() != BLUE.to_hex()


def test_a_mesh_takes_the_style_of_a_path() -> None:
    sphere = Sphere().match_style(Square().set_fill(RED, 1))
    assert sphere.fill_color.to_hex() == RED.to_hex()


def test_a_mesh_keeps_its_opacity_when_recolored() -> None:
    sphere = Sphere().set_fill(opacity=0.3)
    sphere.set_fill(RED)
    assert sphere.fill_opacity == pytest.approx(0.3)


def test_fading_a_mesh_fades_its_outlines_and_keeps_its_vertex_alphas() -> None:
    face = Cube().set_stroke(RED, 2)[0]
    face.set_vertex_colors(np.array([[1, 0, 0, 1.0], [0, 1, 0, 0.5]] * 2))
    face.fade(0.5)
    np.testing.assert_allclose(np.array(face.rgbas)[:, 3], [0.5, 0.25] * 2)
    np.testing.assert_allclose(np.array(face.stroke_rgbas)[:, 3], 0.5)


def test_fading_a_path_fades_its_fill_and_both_outlines() -> None:
    square = Square().set_fill(RED, 1).set_stroke(BLUE, opacity=1)
    square.set_background_stroke(opacity=0.8)
    square.fade(0.5)
    assert square.get_fill_opacity() == 0.5
    assert square.get_stroke_opacity() == 0.5
    assert square.get_stroke_opacity(background=True) == pytest.approx(0.4)


def test_mesh_outline_widths_are_stored_as_non_negative_floats() -> None:
    sphere = Sphere(resolution=(4, 4))
    sphere.set_stroke(width=-1)
    assert sphere.stroke_width == 0.0
    sphere.set_stroke(width=np.int64(2))
    assert type(sphere.stroke_width) is float


def test_color_and_opacity_reach_every_member_of_a_family() -> None:
    nested = _image()
    outer = Sphere(resolution=(4, 4))
    inner = Sphere(resolution=(4, 4)).add(nested)
    outer.add(inner)
    outer.set_opacity(0.3)
    assert int(nested.pixel_array[0, 0, 3]) == int(255 * 0.3)
    outer.set_color(RED)
    assert nested.pixel_array[0, 0, :3].tolist() == [252, 98, 85]
    assert inner.fill_color.to_hex() == RED.to_hex()
    outer.fade(0.5)
    assert int(nested.pixel_array[0, 0, 3]) == int(255 * 0.5)


# Groups the library makes of paths and meshes style their parts.

SOLIDS = {
    "cube": lambda: Cube(),
    "dodecahedron": lambda: Dodecahedron(),
    "dodecahedron faces": lambda: Dodecahedron().faces,
}


@pytest.mark.parametrize("build", SOLIDS.values(), ids=SOLIDS)
def test_solids_style_their_faces(build: Callable[[], Group]) -> None:
    solid = build()
    faces = [m for m in solid.get_family() if isinstance(m, type(Cube()[0]))]
    solid.set_fill(RED, 0.4).set_stroke(BLUE, 2)
    assert {(f.fill_color.to_hex(), round(f.fill_opacity, 6)) for f in faces} == {
        (RED.to_hex(), 0.4)
    }
    assert {f.stroke_width for f in faces} == {2}
    assert solid.get_fill_color().to_hex() == RED.to_hex()
    solid.match_style(
        VGroup(*[Square().set_fill(GREEN, 0.3).set_stroke(width=2) for _ in faces])
    )
    assert {round(f.fill_opacity, 6) for f in faces} == {0.3}
    solid.set_opacity(0.5).fade(0.5)
    assert {round(f.fill_opacity, 6) for f in faces} == {0.25}
    solid.scale(2, scale_stroke=True)
    assert {f.stroke_width for f in faces} == {4}


def test_a_cube_styles_its_faces() -> None:
    cube = Cube(fill_color=RED, fill_opacity=0.4, stroke_width=1)
    assert not isinstance(cube, Group)
    assert {f.fill_color.to_hex() for f in cube} == {RED.to_hex()}
    assert {round(f.fill_opacity, 6) for f in cube} == {0.4}
    assert {f.stroke_width for f in cube} == {1}


def test_graphs_style_their_vertices_and_edges() -> None:
    graph = Graph([1, 2, 3], [(1, 2), (2, 3)], vertex_type=Dot3D)
    graph.set_color(RED)
    assert graph.vertices[1].fill_color.to_hex() == RED.to_hex()
    graph.set_fill(BLUE, 0.5)
    assert graph.vertices[2].fill_opacity == pytest.approx(0.5)
    assert graph.get_fill_color().to_hex() == BLUE.to_hex()


def test_groups_reach_members_through_nested_groups_and_pass_over_images() -> None:
    inner = Circle()
    labelled = Square().add(Circle())
    sphere = Sphere(resolution=(4, 4))
    image = _image()
    group = Group(Group(inner, image), labelled, sphere)
    group.set_fill(GREEN, 1).set_stroke(BLUE, 3)
    for mob in (inner, labelled, labelled.submobjects[0]):
        assert mob.get_fill_color().to_hex() == GREEN.to_hex()
        assert mob.get_stroke_width() == 3
    assert sphere.fill_color.to_hex() == GREEN.to_hex()
    assert image.pixel_array[0, 0].tolist() == [255, 255, 255, 255]
    with pytest.raises(TypeError, match="has no fill"):
        group.set_fill(RED, family=False)
    assert labelled.get_fill_color().to_hex() == GREEN.to_hex()
    assert labelled.submobjects[0].get_fill_color().to_hex() == GREEN.to_hex()


def test_match_style_pairs_submobjects_also_through_plain_groups() -> None:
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
    with pytest.raises(TypeError, match="match_style"):
        target.match_style(Square().set_fill(BLUE, 1), family=False)
    assert target[1].fill_color.to_hex() == GREEN.to_hex()


def test_a_mesh_takes_the_style_of_a_group() -> None:
    sphere = Sphere().match_style(Group(Square().set_fill(RED, 1)), family=False)
    assert sphere.fill_color.to_hex() == RED.to_hex()


def test_groups_scale_the_outlines_of_their_members() -> None:
    square = Square().set_stroke(width=4).set_background_stroke(width=6)
    group = Group(Group(square), Sphere().set_stroke(width=2))
    group.scale(0.5, scale_stroke=True)
    assert square.get_stroke_width() == 2
    assert square.get_stroke_width(background=True) == 3
    assert group[1].stroke_width == 1


def test_groups_report_the_style_of_their_first_member_with_points() -> None:
    for members, color in (
        ([Square().set_fill(RED, 1).clear_points(), Square().set_fill(BLUE, 1)], BLUE),
        ([Square().set_fill(RED, 1).clear_points()], RED),
    ):
        group = Group(_image(), *members)
        assert group.get_fill_color() == color
        assert Square().match_style(group).get_fill_color() == color


def test_groups_reach_paths_inside_plain_mobjects() -> None:
    circle = Circle()
    Group(Mobject().add(circle)).set_fill(RED, 1)
    assert circle.get_fill_color().to_hex() == RED.to_hex()


def test_match_style_passes_over_images() -> None:
    square, image = Square(), _image()
    Group(image, square).match_style(Group(Square(), Square().set_fill(RED, 1)))
    assert square.get_fill_color().to_hex() == RED.to_hex()
    assert image.pixel_array[0, 0].tolist() == [255, 255, 255, 255]


def test_groups_set_the_outlines_behind_the_fill_of_their_paths() -> None:
    square = Square()
    Group(square, Sphere(resolution=(4, 4))).set_stroke(RED, 5, background=True)
    assert square.get_stroke_width(background=True) == 5
    assert square.get_stroke_width() != 5


def test_meshes_scale_their_outlines_and_have_none_behind_the_fill() -> None:
    sphere = Sphere(resolution=(4, 4)).set_stroke(width=2)
    assert sphere.get_stroke_width(background=True) == 0
    sphere.scale(2, scale_stroke=True)
    assert sphere.get_stroke_width() == 4


def test_meshes_match_the_styles_of_their_submobjects() -> None:
    cylinder = Cylinder()
    cylinder.match_style(Square().set_fill(RED, 1))
    assert {m.fill_color.to_hex() for m in cylinder.get_family()} == {RED.to_hex()}


def test_groups_scale_outlines_next_to_point_clouds() -> None:
    # Review of #5175 (GniLudio): a point cloud has get_stroke_width but no
    # outline to scale; scaling it with scale_stroke raised.
    from manim import PointCloudDot

    square = Square().set_stroke(width=4)
    cloud = PointCloudDot()
    Group(cloud, square).scale(2, scale_stroke=True)
    assert square.get_stroke_width() == 8


def test_scale_stroke_does_not_infer_a_signature_from_a_method_name() -> None:
    class Custom(Mobject):
        def get_stroke_width(self) -> float:
            return 3

        def set_stroke(self, width: float) -> None:
            raise AssertionError("This setter is not a path styling method")

    square = Square().set_stroke(width=4).set_stroke(width=1, background=True)
    mesh = Sphere(resolution=(4, 4)).set_stroke(width=2)
    Group(Custom(), Group(square, mesh)).scale(-2, scale_stroke=True)
    assert square.get_stroke_width() == 8
    assert square.get_stroke_width(background=True) == 2
    assert mesh.get_stroke_width() == 4


def test_groups_without_members_to_style_raise() -> None:
    with pytest.raises(TypeError, match="has no"):
        Group(_image()).set_fill(RED)
    with pytest.raises(TypeError, match="has no"):
        Group(_image()).get_fill_color()
    Group().set_fill(RED)  # nothing to style, nothing wrong


def test_rotating_a_group_turns_the_gradients_of_its_paths() -> None:
    from manim import PI

    path = Square().set_fill([RED, BLUE], opacity=1)
    group = Group(path, Sphere())
    direction = path.fill.direction.copy()
    group.rotate(PI / 2)
    np.testing.assert_allclose(
        path.fill.direction, [-direction[1], direction[0], 0], atol=1e-9
    )


def test_property_setters_reach_the_family() -> None:
    # Review of #5178 (GniLudio): fill_color reached the family, fill_opacity not.
    for name, value in (
        ("fill_opacity", 0.3),
        ("stroke_opacity", 0.4),
        ("background_stroke_opacity", 0.5),
    ):
        path = Square().add(Circle())
        setattr(path, name, value)
        assert getattr(path.submobjects[0], name) == pytest.approx(value)
    cylinder = Cylinder()
    cylinder.fill_color = RED
    assert {m.fill_color.to_hex() for m in cylinder.submobjects} == {RED.to_hex()}


def test_set_material_reaches_paths_and_meshes_of_the_family_and_of_groups() -> None:
    # Review of #5174 (GniLudio): VMobject.set_material reached meshes, but
    # MeshMobject.set_material skipped paths.
    from manim.appearance import UnlitMaterial

    unlit = UnlitMaterial()
    # Paths and meshes may both have mixed families.
    path, nested = Square(), Circle()
    path.add(nested)
    path.set_material(unlit)
    assert path.material is nested.material is unlit
    mesh, inner_mesh, inner_path = (
        Sphere(resolution=(4, 4)),
        Sphere(resolution=(4, 4)),
        Circle(),
    )
    mesh.add(inner_mesh, inner_path)
    mesh.set_material(unlit)
    assert mesh.material is inner_mesh.material is inner_path.material is unlit
    square, sphere, image = Square(), Sphere(resolution=(4, 4)), _image()
    group = Group(Group(square, image), sphere)
    group.set_material(unlit)
    assert square.material is sphere.material is unlit
    assert "material" not in group.__dict__
    with pytest.raises(TypeError, match="has no"):
        Group(_image()).set_material(unlit)
