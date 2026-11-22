import numpy as np
import pytest

from manim import (
    BLUE,
    RED,
    WHITE,
    ParametricSurface,
    Square,
    Transform,
)
from manim.appearance.material import PbrMaterial, UnlitMaterial
from manim.utils.color import ManimColor
from manim.utils.versioned_fields import field_version


def _saddle(resolution=(4, 3), **kwargs):
    return ParametricSurface(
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
    with pytest.raises(TypeError, match="ParametricSurface"):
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
    version = field_version(mesh, "rgbas")

    mesh.interpolate(start, end, 0.6)

    assert field_version(mesh, "rgbas") == version


def test_interpolating_equal_outlines_keeps_their_versions():
    start = _saddle(stroke_width=3.7)
    end = start.copy().shift([1, 0, 0])
    mesh = start.copy()
    mesh.interpolate(start, end, 0.2)
    versions = [field_version(mesh, name) for name in ("stroke_rgbas", "stroke_width")]

    mesh.interpolate(start, end, 0.6)

    assert mesh.stroke_width == 3.7
    assert versions == [
        field_version(mesh, name) for name in ("stroke_rgbas", "stroke_width")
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


@pytest.mark.parametrize("name", ["u_range", "v_range", "resolution"])
def test_parametric_surface_ranges_and_resolution_are_pairs(name: str) -> None:
    kwargs = {name: (0, 1, 2)}
    with pytest.raises(ValueError, match=f"{name} needs two values"):
        ParametricSurface(lambda u, v: np.array([u, v, 0]), **kwargs)
    surface = ParametricSurface(
        lambda u, v: np.array([u, v, 0]), u_range=[0, 2], resolution=[3, 4]
    )
    assert surface.u_range == (0, 2)
    assert surface.resolution == (3, 4)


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
