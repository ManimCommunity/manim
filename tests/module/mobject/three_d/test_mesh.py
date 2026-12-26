from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from manim import (
    BLUE,
    BLUE_D,
    DOWN,
    GREEN,
    LEFT,
    ORIGIN,
    PI,
    RED,
    RIGHT,
    UL,
    UP,
    WHITE,
    Arrow3D,
    Circle,
    Cone,
    Create,
    Cube,
    Cylinder,
    Dodecahedron,
    Dot3D,
    DrawBorderThenFill,
    FadeIn,
    Group,
    Indicate,
    Line3D,
    ManimColor,
    MeshMobject,
    PolygonFace,
    Prism,
    Sphere,
    Square,
    Surface,
    Tetrahedron,
    ThreeDAxes,
    Torus,
    Transform,
    VGroup,
    VMobject,
    Write,
)
from manim.appearance.material import PbrMaterial, UnlitMaterial
from manim.appearance.paint import LinearGradient
from manim.utils.space_ops import rotate_vector
from manim.utils.versioned_fields import field_version


def _saddle(resolution=(4, 3), **kwargs):
    return Surface(
        lambda u, v: [u, v, u * v],
        u_range=[-1, 1],
        v_range=[0, 3],
        resolution=resolution,
        **kwargs,
    )


def _uv_area(surface):
    corners = surface.points[surface.triangles][..., :2]
    (ux, uy), (vx, vy) = (
        (corners[:, 1] - corners[:, 0]).T,
        (corners[:, 2] - corners[:, 0]).T,
    )
    return (ux * vy - uy * vx) / 2


@pytest.mark.parametrize("flat", [False, True])
def test_surface_triangles_tile_the_parameter_domain(flat: bool) -> None:
    surface = _saddle(flat=flat)

    np.testing.assert_allclose(
        surface.points[:, 2], surface.points[:, 0] * surface.points[:, 1]
    )
    # Same orientation and no overlap: the areas add up to the domain's.
    assert (_uv_area(surface) > 0).all()
    assert _uv_area(surface).sum() == pytest.approx(2 * 3)
    assert len(surface.triangles) == 2 * 4 * 3


def test_checkerboard_alternates_between_neighbouring_quads() -> None:
    surface = _saddle().set_fill_by_checkerboard(RED, BLUE)

    # Four vertices per quad, quads in (u, v) order; all of a quad's are its color.
    colors = surface.rgbas[:, :3].reshape(4, 3, 4, 3)
    assert (colors == colors[:, :, :1]).all()
    is_red = np.isclose(colors[:, :, 0], RED.to_rgb()).all(axis=-1)
    np.testing.assert_array_equal(is_red, np.add.outer(range(4), range(3)) % 2 == 0)


def test_value_coloring_depends_on_the_grid_not_how_it_became_flat() -> None:
    axes = ThreeDAxes(x_range=[-2, 2])
    options = {"fill_opacity": 0.25, "stroke_opacity": 0.75}
    checkered = _saddle(**options).set_fill_by_checkerboard(RED, BLUE)
    flat = _saddle(flat=True, **options)
    for surface in (checkered, flat):
        surface.set_fill_by_value(axes, colors=[RED, WHITE], axis=0)
        assert np.all(surface.rgbas[:, 3] == 0.25)
        assert np.all(surface.stroke_rgbas[:, 3] == 0.75)
    np.testing.assert_array_equal(flat.rgbas, checkered.rgbas)
    np.testing.assert_array_equal(flat.stroke_rgbas, checkered.stroke_rgbas)


def test_checkerboard_recolors_a_flat_grid_without_rebuilding_it() -> None:
    surface = _saddle(resolution=(2, 2), flat=True)
    points = surface.points
    surface.set_fill_by_checkerboard(BLUE, GREEN, opacity=0.25)
    assert surface.points is points
    expected = [color.to_rgb() for color in (BLUE, GREEN, GREEN, BLUE)]
    np.testing.assert_array_equal(surface.rgbas[::4, :3], expected)
    assert np.all(surface.rgbas[:, 3] == 0.25)


def test_color_by_xyz_func_maps_values_onto_the_colorscale() -> None:
    surface = _saddle().set_color_by_xyz_func(lambda p: p[:, 2], [BLUE, WHITE], 0, 3)

    weights = np.clip(surface.points[:, 2] / 3, 0, 1)[:, None]
    expected = (1 - weights) * BLUE.to_rgb() + weights * WHITE.to_rgb()
    np.testing.assert_allclose(surface.rgbas[:, :3], expected, atol=1e-6)


def test_partial_surface_keeps_triangles_and_stops_at_the_given_proportion() -> None:
    surface = _saddle()
    partial = surface.copy().pointwise_become_partial(surface, 0, 0.5)

    np.testing.assert_array_equal(partial.triangles, surface.triangles)
    assert partial.points[:, 1].max() == pytest.approx(1.5)
    assert partial.points[:, 1].min() == pytest.approx(0)


def test_partial_surface_requires_a_parametric_surface() -> None:
    with pytest.raises(TypeError, match="Surface"):
        _saddle().pointwise_become_partial(Square(), 0, 0.5)


def test_surfaces_of_different_resolution_cannot_be_aligned() -> None:
    with pytest.raises(ValueError, match="same resolution"):
        _saddle().align_points(_saddle(resolution=(5, 3)))


def test_become_replaces_mesh_data_in_both_directions() -> None:
    surface = _saddle()
    original = surface.copy()
    smaller = _saddle(
        resolution=(2, 2),
        texture=np.ones((2, 2, 4), dtype=np.uint8),
        depth_test=False,
    ).set_fill_by_checkerboard(RED, BLUE)
    for target in (smaller, original):
        surface.become(target)
        assert surface.resolution == target.resolution
        assert surface.flat == target.flat
        assert surface.depth_test == target.depth_test
        np.testing.assert_array_equal(surface.points, target.points)
        np.testing.assert_array_equal(surface.triangles, target.triangles)
        np.testing.assert_array_equal(surface.rgbas, target.rgbas)
        np.testing.assert_array_equal(surface.texture, target.texture)
        np.testing.assert_array_equal(surface.uvs, target.uvs)
        assert len(surface.get_wireframe()) == len(target.get_wireframe())


def test_matching_points_cannot_leave_indices_out_of_bounds() -> None:
    surface = _saddle()
    points = surface.points
    with pytest.raises(ValueError, match="same resolution"):
        surface.match_points(_saddle(resolution=(2, 2)))
    assert surface.points is points


def test_redrawing_a_group_can_replace_its_mesh_topology() -> None:
    from manim import always_redraw

    resolution = 4

    def build() -> Group:
        surface = Sphere(resolution=resolution)
        if resolution == 2:
            surface.set_fill_by_checkerboard(RED, BLUE)
        return Group(
            surface.set_stroke(RED if resolution == 2 else BLUE, width=resolution)
        )

    group = always_redraw(build)
    sphere = group[0]
    resolution = 2
    group.update(0.1)
    target = build()[0]
    assert group[0] is sphere
    np.testing.assert_array_equal(sphere.rgbas, target.rgbas)
    np.testing.assert_array_equal(sphere.faces, target.faces)
    np.testing.assert_array_equal(sphere.triangles, target.triangles)
    np.testing.assert_array_equal(sphere.stroke_rgbas, target.stroke_rgbas)
    assert sphere.stroke_width == target.stroke_width


def test_wireframe_follows_the_parameter_lines() -> None:
    wireframe = _saddle().get_wireframe()

    assert len(wireframe) == (4 + 1) + (3 + 1)
    np.testing.assert_allclose(wireframe[0].get_start(), [-1, 0, 0])
    np.testing.assert_allclose(wireframe[0].get_end(), [-1, 3, -3])


def _moved_and_deformed(surface):
    surface.shift([0, 0, 3])
    # A change no placement can undo.
    points = np.array(surface.points)
    points[:, 2] += np.sin(points[:, 0])
    surface.points = points
    return surface


@pytest.mark.parametrize("textured", [False, True])
def test_checkerboard_keeps_the_points_of_a_moved_and_deformed_surface(
    textured: bool,
) -> None:
    texture = np.full((2, 2, 4), 255, dtype=np.uint8) if textured else None
    surface = _moved_and_deformed(_saddle(texture=texture))
    before = np.array(surface.points).reshape(5, 4, 3)
    uvs = np.array(surface.uvs)

    surface.set_fill_by_checkerboard(RED, BLUE)

    quads = surface.points.reshape(4, 3, 4, 3)
    np.testing.assert_array_equal(quads[:, :, 0], before[:-1, :-1])
    np.testing.assert_array_equal(quads[:, :, 1], before[1:, :-1])
    np.testing.assert_array_equal(quads[:, :, 2], before[:-1, 1:])
    np.testing.assert_array_equal(quads[:, :, 3], before[1:, 1:])
    if textured:
        # Every corner keeps the texture coordinates of its grid point.
        np.testing.assert_array_equal(
            surface.uvs.reshape(4, 3, 4, 2)[:, :, 0], uvs.reshape(5, 4, 2)[:-1, :-1]
        )


@pytest.mark.parametrize("flat", [False, True])
def test_wireframe_goes_through_the_current_points(flat: bool) -> None:
    surface = _moved_and_deformed(_saddle(flat=flat))

    wireframe = surface.get_wireframe()

    assert len(wireframe) == (4 + 1) + (3 + 1)
    np.testing.assert_allclose(wireframe[0].get_start(), [-1, 0, 3 + np.sin(-1)])
    np.testing.assert_allclose(wireframe[0].get_end(), [-1, 3, np.sin(-1)])
    np.testing.assert_allclose(wireframe[-1].get_start(), [-1, 3, np.sin(-1)])
    np.testing.assert_allclose(wireframe[-1].get_end(), [1, 3, 6 + np.sin(1)])


def test_wireframe_of_points_that_are_no_grid_raises() -> None:
    surface = _saddle()
    surface.points = surface.points[:-1]

    with pytest.raises(ValueError, match="resolution"):
        surface.get_wireframe()


def test_paths_and_meshes_cannot_be_transformed_into_each_other() -> None:
    with pytest.raises(ValueError, match="only into another vectorized mobject"):
        Transform(Square(), _saddle()).begin()
    with pytest.raises(ValueError, match="same triangles"):
        Transform(_saddle(), Square()).begin()


def test_interpolating_equal_colors_keeps_their_version() -> None:
    start = _saddle()
    end = start.copy().shift([1, 0, 0])
    mesh = start.copy()
    mesh.interpolate(start, end, 0.3)
    version = field_version(mesh, "_fill")
    assert version > 0

    mesh.interpolate(start, end, 0.6)

    assert field_version(mesh, "_fill") == version


def test_interpolating_equal_outlines_keeps_their_versions() -> None:
    start = _saddle(stroke_width=3.7)
    end = start.copy().shift([1, 0, 0])
    mesh = start.copy()
    mesh.interpolate(start, end, 0.2)
    versions = [field_version(mesh, name) for name in ("_stroke", "stroke_width")]
    assert all(versions)

    mesh.interpolate(start, end, 0.6)

    assert mesh.stroke_width == 3.7
    assert versions == [
        field_version(mesh, name) for name in ("_stroke", "stroke_width")
    ]


def _saddles(start_material, end_material):
    start, end = _saddle(), _saddle()
    start.material, end.material = start_material, end_material
    return start, end, start.copy()


def test_pbr_materials_interpolate_and_end_on_the_target() -> None:
    target = PbrMaterial(roughness=1.0, metallic=0.5, emissive=(0.2, 0, 0))
    start, end, moving = _saddles(PbrMaterial(roughness=0.2), target)

    moving.interpolate(start, end, 0.5)
    assert moving.material == PbrMaterial(
        roughness=0.6, metallic=0.25, emissive=(0.1, 0, 0)
    )

    moving.interpolate(start, end, 1)
    assert moving.material is target


@pytest.mark.parametrize(
    ("start_material", "end_material"),
    [(UnlitMaterial(), PbrMaterial()), (PbrMaterial(), UnlitMaterial())],
    ids=["unlit to pbr", "pbr to unlit"],
)
def test_lit_and_unlit_switch_when_the_progress_reaches_one(
    start_material: PbrMaterial | UnlitMaterial,
    end_material: PbrMaterial | UnlitMaterial,
) -> None:
    start, end, moving = _saddles(start_material, end_material)

    moving.interpolate(start, end, 0.99)
    assert moving.material == start_material
    moving.interpolate(start, end, 1)
    assert moving.material == end_material


def test_there_and_back_ends_on_the_start_material() -> None:
    from manim import Transform, there_and_back

    start, end, _ = _saddles(UnlitMaterial(), PbrMaterial())
    animation = Transform(start, end, rate_func=there_and_back)
    animation.begin()
    for alpha in (0.25, 0.5, 0.75, 1):
        animation.interpolate(alpha)
    assert start.material == UnlitMaterial()


def test_meshes_are_lit_by_default() -> None:
    assert _saddle().material == PbrMaterial()


@pytest.mark.parametrize(
    ("shape", "default"), [(Sphere, (24, 12)), (Torus, (24, 24)), (Dot3D, (8, 8))]
)
def test_surface_resolution_defaults(
    shape: Callable[..., Surface], default: tuple[int, int]
) -> None:
    assert inspect.signature(shape).parameters["resolution"].default == default
    assert shape().resolution == default
    assert shape(resolution=6).resolution == (6, 6)
    assert shape(resolution=(6, 4)).resolution == (6, 4)
    with pytest.raises(TypeError):
        shape(resolution=None)


@pytest.mark.parametrize("name", ["u_range", "v_range", "resolution"])
def test_parametric_surface_ranges_and_resolution_are_pairs(name: str) -> None:
    kwargs = {name: (0, 1, 2)}
    with pytest.raises(ValueError, match=f"{name} needs two values"):
        Surface(lambda u, v: np.array([u, v, 0]), **kwargs)
    surface = Surface(
        lambda u, v: np.array([u, v, 0]), u_range=[0, 2], resolution=[3, 4]
    )
    assert surface.u_range == (0, 2)
    assert surface.resolution == (3, 4)


def test_surface_func_is_a_method_that_copies_rebind() -> None:
    np.testing.assert_array_equal(_saddle().func(0.5, 2), [0.5, 2, 1])
    sphere = Sphere()
    assert "func" not in vars(sphere)
    larger = sphere.copy()
    larger.radius = 3
    larger.generate_points()
    assert larger.width == pytest.approx(6)
    assert sphere.width == pytest.approx(2)


@pytest.mark.parametrize("name", ["points", "triangles", "uvs"])
def test_surface_generates_its_own_grid(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        _saddle(**{name: np.zeros((3, 3))})


def test_surface_rejects_the_old_checkerboard_argument() -> None:
    with pytest.raises(TypeError, match="checkerboard_colors"):
        _saddle(checkerboard_colors=[RED, BLUE])
    # Don't interpret the former seventh argument as a stroke color.
    with pytest.raises(TypeError):
        Surface(lambda u, v: (u, v, 0), (0, 1), (0, 1), 2, RED, 1, False)


def test_surface_takes_its_style_by_keyword() -> None:
    with pytest.raises(TypeError, match="positional"):
        Surface(lambda u, v: (u, v, 0), (0, 2), (0, 3), (2, 3), RED)
    surface = Surface(
        lambda u, v: (u, v, 0),
        (0, 2),
        (0, 3),
        (2, 3),
        fill_color=RED,
        fill_opacity=0.25,
        stroke_color=BLUE,
        stroke_width=2,
        stroke_opacity=0.75,
        flat=True,
    )
    assert len(surface.points) == 4 * 2 * 3
    assert surface.fill_color == RED
    assert surface.fill_opacity == 0.25
    assert surface.stroke_color == BLUE
    assert surface.stroke_width == 2
    assert surface.stroke_opacity == 0.75


@pytest.mark.parametrize(
    "make",
    [
        Square,
        lambda **kwargs: PolygonFace(ORIGIN, RIGHT, UP, **kwargs),
        lambda **kwargs: _saddle(**kwargs),
        Sphere,
        Dot3D,
        Cone,
        Cylinder,
        Line3D,
        Arrow3D,
        lambda **kwargs: Arrow3D(**kwargs).cone,
        Torus,
        lambda **kwargs: Cube(**kwargs)[0],
        lambda **kwargs: Prism(**kwargs)[0],
        lambda **kwargs: Tetrahedron(faces_config=kwargs).faces[0],
    ],
    ids=[
        "Square",
        "PolygonFace",
        "Surface",
        "Sphere",
        "Dot3D",
        "Cone",
        "Cylinder",
        "Line3D",
        "Arrow3D",
        "Arrow3D-cone",
        "Torus",
        "Cube",
        "Prism",
        "Tetrahedron",
    ],
)
def test_fill_and_stroke_color_take_precedence_over_color(
    make: Callable[..., Any],
) -> None:
    def colors(**kwargs: Any) -> tuple[ManimColor, ManimColor]:
        mobject = make(**kwargs)
        return mobject.get_fill_color(), mobject.get_stroke_color()

    assert colors(color=RED) == (RED, RED)
    assert colors(color=RED, fill_color=GREEN) == (GREEN, RED)
    assert colors(color=RED, stroke_color=BLUE) == (RED, BLUE)
    assert colors(color=RED, fill_color=GREEN, stroke_color=BLUE) == (GREEN, BLUE)
    # Not lost to a default color of the class either.
    assert colors(fill_color=GREEN)[0] == GREEN
    assert colors(stroke_color=BLUE)[1] == BLUE


def test_surface_opacity_defaults_to_the_colors_alpha() -> None:
    # 0 is black, not a missing color.
    np.testing.assert_array_equal(_saddle(color=0).rgbas, [[0, 0, 0, 1]])
    rgba = np.array([1.0, 0.0, 0.0, 0.25])
    embedded = _saddle(color=rgba)
    assert embedded.fill_opacity == embedded.stroke_opacity == 0.25
    assert _saddle(fill_color=rgba, fill_opacity=0).fill_opacity == 0
    assert _saddle(color=rgba, fill_opacity=1).fill_opacity == 1


def test_cube_takes_the_opacity_of_its_strokes() -> None:
    cube = Cube(stroke_width=1, stroke_opacity=0.5)
    assert {face.get_stroke_opacity() for face in cube} == {0.5}


def test_checkered_surface_colors_faces_by_value_at_their_outlines_middle() -> None:
    axes = ThreeDAxes(x_range=[0, 4], y_range=[0, 4], z_range=[0, 4])
    surface = Surface(
        lambda u, v: axes.c2p(u, v, u * v / 4),
        u_range=[0, 4],
        v_range=[0, 4],
        resolution=4,
    ).set_fill_by_checkerboard(RED, BLUE)
    # Halfway around a face's outline, as get_midpoint of the face as a path.
    for corners, point in zip(
        surface.points[surface.get_faces()], surface._face_middles(), strict=True
    ):
        face = VMobject().set_points_as_corners([*corners, corners[0]])
        np.testing.assert_allclose(point, face.get_midpoint(), atol=1e-9)

    surface.set_fill_by_value(axes, [(RED, 0), (WHITE, 4)], axis=2)

    values = axes.point_to_coords(surface._face_middles())[:, 2] / 4
    expected = (1 - values[:, None]) * RED.to_rgb() + values[:, None] * WHITE.to_rgb()
    np.testing.assert_allclose(surface.rgbas[::4, :3], expected, atol=1e-9)
    # The outlines take the faces' colors, as the faces' strokes did.
    np.testing.assert_allclose(surface.stroke_rgbas[:, :3], expected, atol=1e-9)


def test_coloring_a_smooth_surface_by_value_keeps_where_it_was_moved() -> None:
    axes = ThreeDAxes(x_range=[0, 4], y_range=[0, 4], z_range=[0, 4])
    surface = Surface(
        lambda u, v: axes.c2p(u, v, u * v / 4),
        u_range=[0, 4],
        v_range=[0, 4],
        resolution=4,
    ).shift(2 * UP)
    center = surface.get_center()

    surface.set_fill_by_value(axes, [(RED, 0), (WHITE, 4)], axis=2)

    np.testing.assert_allclose(surface.get_center(), center)


def test_surfaces_are_smooth_and_without_outlines_unless_asked() -> None:
    smooth = Surface(lambda u, v: [u, v, 0], resolution=4)
    checkered = smooth.copy().set_fill_by_checkerboard()

    assert not smooth.flat
    assert len(smooth.points) == 5 * 5
    assert smooth.stroke_width == 0
    assert smooth.fill_color == ManimColor(BLUE_D)
    assert checkered.flat
    assert len(checkered.points) == 4 * 4 * 4
    for solid in (Sphere(), Torus(), Cylinder(), Cone(), Dot3D()):
        for part in _meshes(solid):
            assert not part.flat
            assert part.stroke_width == 0


def test_vector_groups_hold_paths_and_groups_hold_meshes() -> None:
    # Review of #5175 (GniLudio): meshes are not VGroup members; a Group holds them
    # and styles them, also next to paths.
    with pytest.raises(TypeError, match="Group instead"):
        VGroup(Square(), Sphere())
    group = Group(Square(), Sphere(), Dot3D())
    group.set_color(RED)
    assert group[1].fill_color == RED
    assert isinstance(Cube(), Group)
    assert not isinstance(Cube(), VMobject)


GROUPS_WITH_MESHES = {
    "cube": lambda: Cube(),
    "dodecahedron": lambda: Dodecahedron(),
    "dodecahedron faces": lambda: Dodecahedron().faces,
    "meshes": lambda: Group(Sphere(radius=0.5), Cylinder()),
    "meshes and paths": lambda: Group(Square(), Sphere(radius=0.5), Circle()),
}


def _styled(color, opacity):
    return VGroup(Square(), Circle()).set_fill(color, opacity).set_stroke(color, 3)


@pytest.mark.parametrize("build", GROUPS_WITH_MESHES.values(), ids=GROUPS_WITH_MESHES)
def test_every_styling_method_works_on_groups_with_meshes(
    build: Callable[[], Group],
) -> None:
    # Review of #5175: Cube().match_style(...) raised (it works on main).
    group = build()
    group.match_style(_styled(RED, 0.4))
    assert {
        (
            m.get_fill_color().to_hex(),
            round(float(m.get_fill_opacity()), 6),
            m.get_stroke_width(),
        )
        for m in group
    } == {(RED.to_hex(), 0.4, 3)}
    other = build().set_fill(BLUE, 0.7)
    group.match_style(other)
    assert {round(float(m.get_fill_opacity()), 6) for m in group} == {0.7}
    VGroup(Square(), Circle()).match_style(group)
    group.get_style()
    group.get_style(simple=True)
    group.set_style(fill_color=WHITE, stroke_width=2, background_stroke_width=1)
    group.set_fill(RED, 0.5).set_stroke(BLUE, 2, 0.5).set_color(WHITE)
    group.set_opacity(0.3).fade(0.5)
    group.scale(2, scale_stroke=True)
    group.get_fill_color(), group.get_stroke_color(), group.get_color()
    group.set_color_by_gradient(RED, BLUE)
    for animation in (Create, Write, DrawBorderThenFill, FadeIn, Indicate):
        played = animation(build())
        played.begin()
        played.interpolate(0.5)
        played.finish()


def test_a_mesh_takes_the_paints_of_a_style_and_colors_its_vertices_with_them() -> None:
    # Review of #5178 (GniLudio): meshes took the first stop of a gradient and the
    # mean of a color field. They keep the paints, as paths do, and sample them at
    # their vertices (fill) and face middles (outlines).
    gradient = Square().set_fill([RED, BLUE], 0.5).set_stroke([WHITE, BLUE], 2)
    sphere = Sphere(resolution=(8, 4)).match_style(gradient)
    assert sphere.fill == gradient.fill
    assert sphere.stroke == gradient.stroke
    assert sphere.stroke_width == 2
    # The colors run from near red to near blue across the vertices.
    red, blue = (np.array(ManimColor(c).to_rgb()) for c in (RED, BLUE))
    distances = np.linalg.norm(sphere.rgbas[:, None, :3] - [red, blue], axis=2)
    assert distances[:, 0].min() < 0.2
    assert distances[:, 1].min() < 0.2
    assert distances[:, 0].max() > 0.4  # not one color: the gradient is sampled
    np.testing.assert_allclose(sphere.rgbas[:, 3], 0.5)
    assert len(np.unique(sphere.stroke_rgbas[:, :3].round(6), axis=0)) > 2
    assert sphere.get_style()["fill"] == gradient.fill
    # A color field colors each vertex with the field's color where it is.
    from manim.appearance import ColorField

    field = ColorField.from_function(
        lambda p: (1.0, 0.0, 0.0) if p[0] < 0 else (0.0, 0.0, 1.0),
        (-2, 2),
        (-2, 2),
        (2, 1),
    )
    sphere.set_fill(field)
    left = sphere.points[:, 0] < -0.5
    right = sphere.points[:, 0] > 0.5
    # (Bilinear between the two texels: redder on the left, bluer on the right.)
    assert (sphere.rgbas[left, 0] > sphere.rgbas[left, 2]).all()
    assert (sphere.rgbas[right, 2] > sphere.rgbas[right, 0]).all()
    # set_style and a group's set_fill give meshes the same paints as paths.
    sphere = Sphere(resolution=(8, 4)).set_style(**gradient.get_style())
    assert sphere.fill == gradient.fill
    group = Group(Square(), Sphere(resolution=(8, 4)))
    group.set_fill([BLUE, RED]).set_stroke([RED, BLUE])
    # The colors are the group's; each keeps its own opacity (0 for a square).
    for name in ("fill", "stroke"):
        path, mesh = (getattr(mob, name) for mob in group)
        assert type(mesh) is type(path)
        np.testing.assert_allclose(mesh.rgbas[:, :3], path.rgbas[:, :3])


@pytest.mark.parametrize("fade", [0.0, 0.5, None])
def test_opacity_does_not_repaint_a_moved_mesh(fade: float | None) -> None:
    from manim import PI, LinearGradient

    gradient = LinearGradient([RED, BLUE], direction=RIGHT)
    mesh = _saddle().set_fill(gradient).set_stroke(gradient, width=2)
    vertices, outlines = mesh.rgbas, mesh.stroke_rgbas
    mesh.rotate(PI)
    if fade is None:
        mesh.set_opacity(0.3)
    else:
        mesh.fade(fade)
    for before, after in ((vertices, mesh.rgbas), (outlines, mesh.stroke_rgbas)):
        np.testing.assert_array_equal(after[:, :3], before[:, :3])
        np.testing.assert_allclose(after[:, 3], 0.3 if fade is None else 1 - fade)


def test_mesh_paint_and_sample_assignments_agree_with_the_drawing() -> None:
    from manim import SolidColor
    from manim.renderer.extract import Extractor

    mesh = _saddle(stroke_width=2)
    extractor = Extractor()
    before = extractor.extract([mesh])[0]
    mesh.fill = SolidColor(RED)
    filled = extractor.extract([mesh])[0]
    assert filled.versions["rgbas"] != before.versions["rgbas"]
    assert filled.versions["stroke"] == before.versions["stroke"]
    mesh.stroke = SolidColor(WHITE)
    node = extractor.extract([mesh])[0]
    assert node.versions["stroke"] != filled.versions["stroke"]
    assert node.versions["rgbas"] == filled.versions["rgbas"]
    assert mesh.get_color() == RED
    np.testing.assert_array_equal(node.payload.rgbas, mesh.fill.rgbas)
    np.testing.assert_array_equal(node.payload.stroke_rgbas, mesh.stroke.rgbas)
    mesh.rgbas = np.tile(BLUE.to_rgba(), (len(mesh.points), 1))
    mesh.stroke_rgbas = np.tile(RED.to_rgba(), (len(mesh.get_faces()), 1))
    mesh.fade(0.5)
    assert mesh.fill_color == BLUE
    assert mesh.stroke_color == RED


def test_opacity_stops_are_sampled_at_the_original_vertices() -> None:
    from manim import PI

    mesh = _saddle().set_fill(RED).set_stroke(WHITE)
    mesh.set_fill(opacity=[0, 1]).set_stroke(opacity=[1, 0])
    assert len(mesh.rgbas) == len(mesh.points)
    assert len(mesh.stroke_rgbas) == len(mesh.get_faces())
    expected = mesh.rgbas, mesh.stroke_rgbas
    mesh.rotate(PI).fade(1)
    mesh.set_fill(opacity=[0, 1]).set_stroke(opacity=[1, 0])
    np.testing.assert_allclose(mesh.rgbas, expected[0])
    np.testing.assert_allclose(mesh.stroke_rgbas, expected[1])


@pytest.mark.parametrize(
    "make",
    [
        lambda **style: Surface(lambda u, v: [u, v, u * v], resolution=4, **style),
        lambda **style: Sphere(resolution=8, **style),
        lambda **style: Cylinder(resolution=8, **style),
        lambda **style: PolygonFace(LEFT, DOWN, RIGHT, UP, **style),
    ],
    ids=["surface", "sphere", "cylinder with caps", "polygon"],
)
@pytest.mark.parametrize(
    ("colors", "opacities"),
    [(RED, [0, 1]), ([RED, WHITE], 0.5), ([RED, WHITE], [0, 1, 0.5])],
    ids=["opacities", "colors", "both"],
)
def test_constructors_of_meshes_take_the_stops_the_setters_take(
    make: Callable[..., MeshMobject], colors: Any, opacities: Any
) -> None:
    # The constructor gets its paints before there are vertices to sample them at.
    mesh = make(
        fill_color=colors,
        fill_opacity=opacities,
        stroke_color=colors,
        stroke_opacity=opacities,
        stroke_width=1,
    )
    expected = make(stroke_width=1).set_fill(colors, opacities)
    expected.set_stroke(colors, opacity=opacities, family=False)
    assert len(mesh.rgbas) == len(mesh.points)
    assert len(mesh.stroke_rgbas) == len(mesh.get_faces())
    np.testing.assert_allclose(mesh.stroke_rgbas, expected.stroke_rgbas)
    for part, expected_part in zip(_meshes(mesh), _meshes(expected), strict=True):
        assert part.fill == expected_part.fill
        np.testing.assert_allclose(part.rgbas, expected_part.rgbas, atol=1e-12)


@pytest.mark.parametrize("stops", [list, tuple, iter])
def test_several_colors_apply_to_fill_and_outlines(
    stops: Callable[[list[ManimColor]], Any],
) -> None:
    surface = Surface(lambda u, v: [u, v, 0], resolution=4, color=stops([RED, BLUE]))
    assert surface.fill == surface.stroke == LinearGradient([RED, BLUE])


def test_smooth_surface_colors_its_points_by_value() -> None:
    axes = ThreeDAxes(x_range=[0, 4], y_range=[0, 4], z_range=[0, 4])
    surface = Surface(
        lambda u, v: axes.c2p(u, v, u * v / 4),
        u_range=[0, 4],
        v_range=[0, 4],
        resolution=4,
    )
    surface.set_fill_by_value(axes, [(RED, 0), (WHITE, 4)], axis=2)

    # Still smooth: one color per point, blended across the faces.
    assert not surface.flat
    values = axes.point_to_coords(surface.points)[:, 2] / 4
    expected = (1 - values[:, None]) * RED.to_rgb() + values[:, None] * WHITE.to_rgb()
    np.testing.assert_allclose(surface.rgbas[:, :3], expected, atol=1e-9)
    # Each face's outline takes the color halfway around it.
    values = axes.point_to_coords(surface._face_middles())[:, 2] / 4
    expected = (1 - values[:, None]) * RED.to_rgb() + values[:, None] * WHITE.to_rgb()
    np.testing.assert_allclose(surface.stroke_rgbas[:, :3], expected, atol=1e-9)


def test_lines_in_space_are_white_as_lines_are() -> None:
    assert {part.fill_color for part in _meshes(Line3D())} == {ManimColor(WHITE)}
    assert {part.fill_color for part in _meshes(Line3D(color=RED))} == {ManimColor(RED)}
    assert {part.fill_color for part in _meshes(Line3D(fill_color=RED))} == {
        ManimColor(RED)
    }
    checkered = Line3D().set_fill_by_checkerboard(RED, BLUE)
    assert checkered.base_top.fill_color == checkered.base_bottom.fill_color == WHITE
    colors = {ManimColor(rgba[:3]) for rgba in np.asarray(checkered.rgbas)}
    assert colors == {ManimColor(RED), ManimColor(BLUE)}


def test_partial_surfaces_show_whole_faces_with_their_outlines() -> None:
    surface = Surface(lambda u, v: [u, v, 0], resolution=4, flat=True)
    surface.set_fill_by_value(
        ThreeDAxes(x_range=[0, 1], y_range=[0, 1], z_range=[0, 1]), [RED, WHITE], axis=0
    )
    partial = surface.copy().pointwise_become_partial(surface, 0, 0.5)

    assert len(partial.get_faces()) == 8
    np.testing.assert_array_equal(partial.stroke_rgbas, surface.stroke_rgbas[:8])


def test_groups_with_meshes_can_be_rotated_and_recolored() -> None:
    group = Group(Square().set_fill([RED, BLUE], opacity=1), Sphere())

    group.rotate(PI / 2).set_color(GREEN)

    np.testing.assert_allclose(group[0].fill.direction, rotate_vector(UL, PI / 2))


SOLIDS_WITH_PARTS = {
    "cone with base": lambda: Cone(show_base=True),
    "cylinder": lambda: Cylinder(),
    "arrow": lambda: Arrow3D(ORIGIN, RIGHT),
}


def _meshes(mob):
    return [m for m in mob.get_family() if isinstance(m, MeshMobject)]


@pytest.mark.parametrize("build", SOLIDS_WITH_PARTS.values(), ids=SOLIDS_WITH_PARTS)
def test_color_and_opacity_reach_every_part_of_a_solid(
    build: Callable[[], Group],
) -> None:
    solid = build()
    assert len(_meshes(solid)) > 1
    solid.set_color(RED)
    assert {m.fill_color.to_hex() for m in _meshes(solid)} == {RED.to_hex()}
    solid.set_opacity(0.3)
    assert {round(m.fill_opacity, 6) for m in _meshes(solid)} == {0.3}
    solid.set_fill(BLUE, opacity=0.5)
    assert {
        (m.fill_color.to_hex(), round(m.fill_opacity, 6)) for m in _meshes(solid)
    } == {(BLUE.to_hex(), 0.5)}
    solid.set_stroke(WHITE, width=2)
    assert {m.stroke_width for m in _meshes(solid)} == {2}
    solid.fade(0.5)
    assert {round(m.fill_opacity, 6) for m in _meshes(solid)} == {0.25}


def test_family_false_changes_only_the_mesh_itself() -> None:
    cone = Cone(show_base=True, fill_color=BLUE)
    base = cone.base_circle
    cone.set_color(RED, family=False)
    cone.set_opacity(0.2, family=False)
    cone.set_stroke(WHITE, width=3, family=False)
    assert cone.fill_color.to_hex() == RED.to_hex()
    assert base.fill_color.to_hex() == BLUE.to_hex()
    assert base.fill_opacity == 1
    assert base.stroke_width == 0
    cone.set_fill(WHITE, opacity=0.7, family=False)
    assert base.fill_color.to_hex() == BLUE.to_hex()
    assert base.fill_opacity == 1


def test_cube_faces_are_lit_meshes_in_a_group() -> None:
    cube = Cube(side_length=2, fill_color=RED)

    assert len(cube) == 6
    assert all(isinstance(face, PolygonFace) for face in cube)
    assert all(face.material == PbrMaterial() for face in cube)
    np.testing.assert_allclose(cube.get_center(), 0, atol=1e-12)
    assert cube.width == pytest.approx(2)
    cube.set_color(BLUE)
    assert cube[3].fill_color == BLUE


def test_prisms_are_stretched_cubes() -> None:
    prism = Prism(dimensions=[1, 2, 3])

    assert (prism.width, prism.height, prism.depth) == pytest.approx((1, 2, 3))


def test_polyhedron_faces_follow_their_vertices_and_keep_their_style() -> None:
    tetrahedron = Tetrahedron(faces_config={"fill_color": RED, "fill_opacity": 0.3})
    face = tetrahedron.faces[0]

    assert isinstance(face, PolygonFace)
    assert face.fill_color == RED
    assert face.fill_opacity == pytest.approx(0.3)
    # Outlined in the face's color, as the Polygon faces were.
    assert face.stroke_color == RED
    assert face.stroke_width == 4

    tetrahedron.graph[0].shift(UP)
    tetrahedron.update()
    first_corner = tetrahedron.faces_list[0].index(0)
    np.testing.assert_allclose(
        face.points[first_corner], tetrahedron.graph[0].get_center()
    )


def test_set_color_without_family_leaves_both_cap_paints_alone() -> None:
    cylinder = Cylinder()
    caps = (cylinder.base_top, cylinder.base_bottom)
    before = [(cap.fill, cap.stroke) for cap in caps]
    cylinder.set_color(RED, family=False)
    assert cylinder.fill_color == cylinder.stroke_color == RED
    for cap, (fill, stroke) in zip(caps, before, strict=True):
        assert cap.fill is fill
        assert cap.stroke is stroke


def test_set_color_with_an_alpha_reaches_the_caps_of_a_cylinder() -> None:
    cylinder = Cylinder().set_color(RED, 0.3)
    for cap in (cylinder.base_top, cylinder.base_bottom):
        assert cap.fill_color == cap.stroke_color == RED
        assert cap.fill_opacity == pytest.approx(0.3)


def test_polyhedron_subclasses_can_change_the_default_faces_config() -> None:
    class OpaqueTetrahedron(Tetrahedron):
        default_faces_config = {"fill_opacity": 1.0, "stroke_width": 0}

    face = OpaqueTetrahedron().faces[0]
    assert face.fill_opacity == 1.0
    assert face.stroke_width == 0
    assert Tetrahedron().faces[0].fill_opacity == 0.5


def test_surface_subclasses_can_make_their_own_caps() -> None:
    class SquareCapped(Cylinder):
        def make_cap(self, radius):
            return Square(2 * radius)

    capped = SquareCapped()
    assert isinstance(capped.base_top, Square)


def test_a_colorscale_matches_interpolate_color_per_value() -> None:
    # Review of #5174: the colors are computed on arrays, as interpolate_color
    # gives them value by value.
    from manim import GREEN, RED, interpolate_color
    from manim.mobject.three_d.mesh import _colorscale

    values = np.linspace(-1, 4, 41)
    colors = [BLUE, GREEN, RED]
    rgbas = _colorscale(values, colors, 0.0, 3.0, 0.7)
    for value, rgba in zip(values, rgbas, strict=True):
        t = np.clip(value / 3.0, 0, 1) * 2
        i = min(int(t), 1)
        expected = interpolate_color(
            ManimColor(colors[i]), ManimColor(colors[i + 1]), t - i
        )
        np.testing.assert_allclose(rgba[:3], expected.to_rgba()[:3], atol=1e-12)
    assert (rgbas[:, 3] == 0.7).all()


def test_a_colorscale_over_an_empty_range_has_no_nan() -> None:
    # Review of #5174: min_value == max_value divided by zero.
    surface = _saddle().set_color_by_xyz_func(lambda p: p[:, 2], [BLUE, WHITE], 1, 1)
    assert not np.isnan(surface.rgbas).any()
    below = surface.points[:, 2] <= 1
    np.testing.assert_allclose(
        surface.rgbas[below, :3],
        np.broadcast_to(ManimColor(BLUE).to_rgb(), surface.rgbas[below, :3].shape),
    )
    np.testing.assert_allclose(
        surface.rgbas[~below, :3],
        np.broadcast_to(ManimColor(WHITE).to_rgb(), surface.rgbas[~below, :3].shape),
    )


def test_a_colorscale_of_one_color_gives_that_color() -> None:
    from manim.mobject.three_d.mesh import _colorscale

    rgbas = _colorscale(np.array([0.0, 5.0]), [BLUE], 0.0, 1.0, 1.0)
    np.testing.assert_allclose(rgbas[:, :3], [ManimColor(BLUE).to_rgb()] * 2)


def test_the_mobject_and_the_renderers_take_the_same_faces() -> None:
    # Review of #5175: "empty faces mean the triangles" was written twice.
    from manim.renderer._mesh import faces_of
    from manim.renderer.extract import snapshot

    for mesh in (
        _saddle(),
        MeshMobject(points=np.eye(3), triangles=np.array([[0, 1, 2]])),
        Cube()[0],
    ):
        np.testing.assert_array_equal(
            faces_of(snapshot(mesh).payload), mesh.get_faces()
        )
        assert len(mesh.get_faces())


def test_face_colors_follow_the_faces_whatever_their_corners() -> None:
    # Review of #5175: colors per face were repeated 4 times, as if every face had
    # four corners of its own in order.
    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=float
    )
    mesh = MeshMobject(points=corners, triangles=np.array([[3, 4, 5], [0, 1, 2]]))
    mesh.set_face_colors([[1, 0, 0, 1], [0, 0, 1, 0.5]])
    np.testing.assert_array_equal(mesh.rgbas[[3, 4, 5]], [[1, 0, 0, 1]] * 3)
    np.testing.assert_array_equal(mesh.rgbas[[0, 1, 2]], [[0, 0, 1, 0.5]] * 3)
    with pytest.raises(ValueError, match="one RGBA color per face"):
        mesh.set_face_colors([[1, 0, 0, 1]])
    smooth = _saddle()
    with pytest.raises(ValueError, match="share corners"):
        smooth.set_face_colors(np.ones((len(smooth.get_faces()), 4)))


def test_surfaces_color_each_face_by_value_and_by_checkerboard() -> None:
    surface = Surface(
        lambda u, v: [u, v, u],
        u_range=[0, 1],
        v_range=[0, 1],
        flat=True,
    )
    axes = ThreeDAxes(x_range=[0, 1], y_range=[0, 1], z_range=[0, 1])
    surface.set_fill_by_value(axes, [RED, WHITE], axis=0)
    faces = surface.get_faces()
    per_face = surface.rgbas[faces]
    # One color per face, growing with x from red to white.
    np.testing.assert_allclose(per_face, per_face[:, :1].repeat(faces.shape[1], 1))
    middle_x = surface.points[faces][:, :, 0].mean(axis=1)
    order = np.argsort(middle_x)
    assert (np.diff(per_face[order, 0, 1]) >= -1e-12).all()
    surface.set_fill_by_checkerboard(RED, BLUE)
    nu, nv = surface.resolution
    expected = [
        (ManimColor(RED) if (i + j) % 2 == 0 else ManimColor(BLUE)).to_hex()
        for i in range(nu)
        for j in range(nv)
    ]
    assert [
        ManimColor(surface.rgbas[face[0], :3]).to_hex() for face in faces
    ] == expected


def test_the_defaults_of_polyhedron_faces_are_in_default_faces_config() -> None:
    # Review of #5175: outlines 4 wide in the fill color were added by a helper,
    # out of reach of default_faces_config.
    assert Tetrahedron.default_faces_config["stroke_width"] == 4

    class Plain(Tetrahedron):
        default_faces_config = {"fill_opacity": 0.5}

    face = Plain().faces[0]
    assert face.stroke_width == 0
    assert face.stroke_color.to_hex() == face.fill_color.to_hex()
    face = Tetrahedron(faces_config={"color": RED}).faces[0]
    assert face.fill_color.to_hex() == RED.to_hex()
    assert face.stroke_color.to_hex() == RED.to_hex()
    assert face.stroke_width == 4
    face = Tetrahedron(faces_config={"fill_color": RED}).faces[0]
    assert face.stroke_color.to_hex() == RED.to_hex()


def test_unknown_face_options_raise() -> None:
    with pytest.raises(TypeError, match="unknown face option.*'bogus'"):
        Tetrahedron(faces_config={"bogus": 1})
    # shade_in_3d is gone on this branch (materials and depth ordering).
    with pytest.raises(TypeError, match="unknown face option.*'shade_in_3d'"):
        Tetrahedron(faces_config={"shade_in_3d": False})
