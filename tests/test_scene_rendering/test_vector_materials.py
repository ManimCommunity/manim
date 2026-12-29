"""Materials and depth ordering of vector mobjects (``material``, ``sort_by_depth``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from manim import (
    DEGREES,
    OUT,
    PI,
    PURE_BLUE,
    PURE_RED,
    RIGHT,
    UP,
    Circle,
    PointLight,
    Scene,
    Square,
    ThreeDScene,
    ThreeDVMobject,
    Transform,
    VGroup,
    tempconfig,
)
from manim.appearance.material import Material, PbrMaterial, UnlitMaterial
from manim.renderer.protocol import CapabilityError

RENDERERS = pytest.mark.parametrize("renderer", ["cairo", "opengl"])


def _settings(renderer):
    return tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 96, "pixel_height": 54}
    )


def _image(renderer, build, scene_class=ThreeDScene):
    with _settings(renderer):
        scene = scene_class()
        if isinstance(scene, ThreeDScene):
            scene.set_camera_orientation(phi=60 * DEGREES, theta=-45 * DEGREES)
        scene.add(*build())
        try:
            return np.asarray(scene.get_image()).astype(int)
        finally:
            scene.renderer.close()


def _lit_square(angle=0.0):
    square = Square(3, fill_color=PURE_BLUE, fill_opacity=1, stroke_width=0)
    return square.rotate(angle, RIGHT).set_material(PbrMaterial())


def _colors(pixels):
    """The colors of the drawn (not black) pixels."""
    drawn = pixels[..., :3][pixels[..., :3].sum(axis=-1) > 0]
    return {tuple(rgb) for rgb in drawn}


def test_vector_mobjects_are_unlit_and_unsorted_unless_asked() -> None:
    square = Square()
    assert square.material == UnlitMaterial()
    assert square.sort_by_depth is False
    group = VGroup(Square(), Circle())
    group.set_material(PbrMaterial(roughness=0.1)).set_sort_by_depth(True)
    for mob in group:
        assert mob.material == PbrMaterial(roughness=0.1)
        assert mob.sort_by_depth
    with pytest.raises(TypeError, match="no material"):
        group.set_material(UnlitMaterial(), family=False)
    assert not hasattr(group, "material")
    assert group[0].material == PbrMaterial(roughness=0.1)


def test_three_d_vmobjects_are_lit_and_sorted() -> None:
    mob = ThreeDVMobject()
    assert isinstance(mob.material, PbrMaterial)
    assert mob.sort_by_depth


def test_material_and_depth_ordering_switch_at_the_end_of_a_transform() -> None:
    start = Square(fill_opacity=1)
    end = Square(fill_opacity=1).set_material(PbrMaterial(roughness=0.1))
    end.set_sort_by_depth(True)
    animation = Transform(start, end)
    animation.begin()
    animation.interpolate(0.5)
    assert start.material == UnlitMaterial()
    assert not start.sort_by_depth
    animation.interpolate(1)
    assert start.material == PbrMaterial(roughness=0.1)
    assert start.sort_by_depth

    lit = Square().set_material(PbrMaterial(roughness=0))
    shinier = Square().set_material(PbrMaterial(roughness=1))
    lit.interpolate_color(lit, shinier, 0.5)
    assert lit.material.roughness == pytest.approx(0.5)


@RENDERERS
def test_a_lit_path_is_one_color_that_follows_its_plane(renderer: str) -> None:
    flat = _image(renderer, lambda: [_lit_square()])
    tilted = _image(renderer, lambda: [_lit_square(PI / 3)])
    unlit = _image(renderer, lambda: [_lit_square().set_material(UnlitMaterial())])
    # One color inside (edge pixels blend with the background).
    inside = flat[24:31, 42:54, :3].reshape(-1, 3)
    assert len({tuple(rgb) for rgb in inside}) == 1
    assert tuple(flat[27, 48, :3]) != tuple(tilted[27, 48, :3])
    assert tuple(flat[27, 48, :3]) != tuple(unlit[27, 48, :3])


def test_cairo_and_opengl_light_a_path_alike() -> None:
    cairo = _image("cairo", lambda: [_lit_square(0.4)])[27, 48, :3]
    opengl = _image("opengl", lambda: [_lit_square(0.4)])[27, 48, :3]
    assert np.abs(cairo - opengl).max() <= 2


@RENDERERS
def test_lit_paths_without_lights_or_fixed_in_frame_are_unlit(renderer: str) -> None:
    unlit = _image(renderer, lambda: [_lit_square().set_material(UnlitMaterial())])
    # A plain Scene has no light.
    no_light = _image(renderer, lambda: [_lit_square()], Scene)
    fixed = _image(renderer, lambda: [_lit_square().fix_in_frame()])
    flat_unlit = _image(
        renderer, lambda: [_lit_square().set_material(UnlitMaterial())], Scene
    )
    np.testing.assert_array_equal(no_light, flat_unlit)
    assert tuple(fixed[27, 48, :3]) == tuple(flat_unlit[27, 48, :3])
    assert tuple(unlit[27, 48, :3]) == (0, 0, 255)


@RENDERERS
def test_strokes_of_lit_paths_are_not_lit(renderer: str) -> None:
    def square():
        return (
            Square(3, fill_color=PURE_BLUE, fill_opacity=1)
            .set_stroke(PURE_RED, width=60)
            .rotate(0.5, RIGHT)
            .set_material(PbrMaterial())
        )

    pixels = _image(renderer, lambda: [square()])
    # The fill is lit (not pure blue); the stroke keeps its color.
    assert (255, 0, 0) in _colors(pixels)
    assert tuple(pixels[27, 48, :3]) != (0, 0, 255)


@RENDERERS
def test_lit_paths_that_cannot_be_one_color_are_drawn_without_lights(
    renderer: str,
) -> None:
    gradient = Square(fill_opacity=1).set_fill([PURE_RED, PURE_BLUE])
    pixels = _image(renderer, lambda: [gradient.set_material(PbrMaterial())], Scene)
    assert len(_colors(pixels)) > 10


@RENDERERS
def test_lit_gradients_light_every_stop_alike(renderer: str) -> None:
    # Review of #5178: a lit path with a gradient raised at render time; each stop
    # is lit as a solid of that color would be.
    def lit(build):
        return _image(renderer, lambda: [build().set_material(PbrMaterial())])

    gradient = lit(
        lambda: Square(3, fill_opacity=1, stroke_width=0).set_fill([PURE_RED, PURE_RED])
    )
    solid = lit(lambda: Square(3, fill_color=PURE_RED, fill_opacity=1, stroke_width=0))
    assert np.abs(gradient[27, 48, :3] - solid[27, 48, :3]).max() <= 2
    two = lit(
        lambda: Square(3, fill_opacity=1, stroke_width=0).set_fill(
            [PURE_RED, PURE_BLUE]
        )
    )
    assert len(_colors(two)) > 10


@RENDERERS
def test_lit_paths_that_are_not_flat_are_lit_from_their_closest_plane(
    renderer: str,
) -> None:
    # Review of #5178: a ThreeDVMobject (lit by default) that is not flat raised.
    from manim import ThreeDVMobject

    def build():
        return [
            ThreeDVMobject()
            .set_points_smoothly(
                [[np.cos(t), np.sin(t), t / 4] for t in np.linspace(0, 4 * PI, 40)]
            )
            .set_fill(PURE_BLUE, 1)
            .set_stroke(width=0)
        ]

    lit = _image(renderer, build)
    unlit = _image(renderer, lambda: [m.set_material(UnlitMaterial()) for m in build()])
    assert _colors(lit)
    assert _colors(lit) != _colors(unlit)


@RENDERERS
def test_lit_paths_filled_with_a_color_field_show_the_field(renderer: str) -> None:
    # Both renderers draw a field as it is, lit or not (OpenGL raised before).
    from manim import ColorField

    field = ColorField(
        np.random.default_rng(0).uniform(size=(4, 4, 4)),
        [[-1, 1, 0], [1, 1, 0], [-1, -1, 0]],
    )

    def build(material):
        return lambda: [
            PointLight([0, 0, 10]),
            Square(fill_opacity=1, stroke_width=0)
            .set_fill(field)
            .set_material(material),
        ]

    lit = _image(renderer, build(PbrMaterial()), Scene)
    unlit = _image(renderer, build(UnlitMaterial()), Scene)
    np.testing.assert_array_equal(lit, unlit)


@RENDERERS
def test_depth_ordering_draws_the_nearer_path_last(renderer: str) -> None:
    def build(sort):
        # Added first, but nearer the camera.
        near = Square(2, fill_color=PURE_RED, fill_opacity=1).shift(2 * OUT)
        far = Square(2, fill_color=PURE_BLUE, fill_opacity=1)
        for square in (near, far):
            square.set_sort_by_depth(sort)
        return [near, far]

    def centre(sort):
        with _settings(renderer):
            scene = ThreeDScene()
            scene.set_camera_orientation(phi=0, theta=-90 * DEGREES)
            scene.add(*build(sort))
            scene.camera.frame.shift(0.01 * UP)
            try:
                return np.asarray(scene.get_image())[27, 48, :3].astype(int)
            finally:
                scene.renderer.close()

    assert centre(True)[0] > 200
    assert centre(False)[2] > 200


@dataclass(frozen=True, slots=True)
class _Toon(Material):
    """A material of one's own, which no built-in renderer draws."""

    bands: int = 3


def test_a_material_of_ones_own_is_a_material_that_interpolates() -> None:
    toon = _Toon(bands=4)
    assert toon == _Toon(bands=4)
    assert toon != _Toon()
    square = Square().set_material(toon)
    assert square.material is toon
    # Without its own interpolate, it switches at the end.
    assert toon.interpolate(PbrMaterial(), 0.5) is toon
    assert toon.interpolate(PbrMaterial(), 1) == PbrMaterial()


@RENDERERS
@pytest.mark.parametrize("lights", [True, False])
def test_renderers_raise_for_a_material_they_do_not_draw(
    renderer: str, lights: bool
) -> None:
    # Not drawn unlit in silence: lit or not, the renderer says it cannot draw it.
    from manim import Sphere

    def build():
        return [
            Square(fill_opacity=1).set_material(_Toon()),
        ]

    def build_mesh():
        return [Sphere(material=_Toon())]

    scene_class = ThreeDScene if lights else Scene
    for make in (build, build_mesh):
        with pytest.raises(CapabilityError, match="_Toon"):
            _image(renderer, make, scene_class)


@pytest.mark.parametrize("theta", [-90, -30, 40])
@pytest.mark.parametrize("kind", ["path", "mesh"])
def test_lit_mobjects_with_a_fixed_orientation_are_lit_alike_on_both_renderers(
    kind: str, theta: float
) -> None:
    # Review of #5178 (GniLudio): OpenGL lit such paths with lights in the camera's
    # space and the eye in the scene's, and Cairo lit paths and meshes with the
    # scene's lights on their unrotated normals. All are lit as in the camera's
    # space now (lighting_for), as the OpenGL mesh shader did. Flat shapes: their
    # one normal gives one color, whatever the renderer's shading resolution.
    from manim import Surface

    def image(renderer):
        with _settings(renderer):
            scene = ThreeDScene()
            scene.set_camera_orientation(phi=65 * DEGREES, theta=theta * DEGREES)
            if kind == "path":
                shape = _lit_square()
            else:
                shape = Surface(
                    lambda u, v: np.array([u, v, 0.0]),
                    u_range=(-1.5, 1.5),
                    v_range=(-1.5, 1.5),
                    resolution=(1, 1),
                    color=PURE_BLUE,
                )
            scene.add_fixed_orientation_mobjects(shape)
            try:
                return np.asarray(scene.get_image()).astype(int)[..., :3]
            finally:
                scene.renderer.close()

    cairo, opengl = image("cairo"), image("opengl")
    middle = (slice(25, 29), slice(46, 50))
    assert cairo[middle].any()
    # OpenGL shades meshes per pixel, Cairo per face: a few levels apart. Before,
    # the renderers differed by up to 120.
    np.testing.assert_allclose(cairo[middle], opengl[middle], atol=6)
