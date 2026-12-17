"""The OpenGL renderer draws meshes with textures, depth testing and lighting."""

import numpy as np
import pytest

from manim import (
    BLUE,
    DEGREES,
    PURE_BLUE,
    PURE_RED,
    TAU,
    ImageMobject,
    ParametricSurface,
    Scene,
    ThreeDScene,
    config,
    tempconfig,
)
from manim.appearance.material import PbrMaterial, UnlitMaterial

WIDTH, HEIGHT = 384, 216


def _image(renderer, mobjects, scene_class=Scene, **orientation):
    with tempconfig(
        {
            "renderer": renderer,
            "dry_run": True,
            "pixel_width": WIDTH,
            "pixel_height": HEIGHT,
        }
    ):
        scene = scene_class()
        try:
            if orientation:
                scene.set_camera_orientation(**orientation)
            scene.add(*mobjects())
            pixels = np.asarray(scene.get_image().convert("RGB"), dtype=float) / 255
            camera = scene.renderer.camera
        finally:
            scene.renderer.close()
    return pixels, camera


def _pixel(pixels, x, y):
    """The pixel at scene coordinates ``(x, y)`` seen from the default camera."""
    column = int((x / config.frame_width + 0.5) * WIDTH)
    row = int((0.5 - y / config.frame_height) * HEIGHT)
    return pixels[row, column]


def _plane(z, color, **kwargs):
    return ParametricSurface(
        lambda u, v: [u, v, z],
        u_range=[-3, 3],
        v_range=[-2, 2],
        resolution=4,
        color=color,
        material=UnlitMaterial(),
        **kwargs,
    )


def _sphere(radius=2, **kwargs):
    return ParametricSurface(
        lambda u, v: (
            radius
            * np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), -np.cos(v)])
        ),
        u_range=[0, TAU],
        v_range=[0, np.pi],
        resolution=(48, 24),
        **kwargs,
    )


def test_texture_is_drawn_like_an_image(using_opengl_renderer: None) -> None:
    # u runs left to right across the image, v from its bottom to its top.
    texture = np.zeros((40, 60, 4), dtype=np.uint8)
    texture[..., 0] = np.linspace(0, 255, 60)[None, :]
    texture[..., 2] = np.linspace(255, 0, 40)[:, None]
    texture[..., 3] = 255

    surface, _ = _image("opengl", lambda: [_plane(0, BLUE, texture=texture)])
    image, _ = _image(
        "cairo",
        lambda: [
            ImageMobject(texture).stretch_to_fit_width(6).stretch_to_fit_height(4)
        ],
    )

    assert np.abs(surface - image).mean() < 0.01


def test_opaque_meshes_hide_what_is_behind_them(using_opengl_renderer: None) -> None:
    front = _plane(1, PURE_RED)
    back = _plane(-1, PURE_BLUE)

    pixels, _ = _image("opengl", lambda: [front, back], ThreeDScene)

    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0])


def test_translucent_meshes_show_only_their_front_layer(
    using_opengl_renderer: None,
) -> None:
    sphere = _sphere(opacity=0.5, material=UnlitMaterial())
    top = sphere.points[:, 2] > 0
    rgbas = np.zeros((len(top), 4))
    rgbas[:, 0], rgbas[:, 2], rgbas[:, 3] = top, ~top, 0.5
    sphere.set_vertex_colors(rgbas)

    pixels, _ = _image("opengl", lambda: [sphere], ThreeDScene)

    np.testing.assert_allclose(_pixel(pixels, 0.5, 0.5), [0.5, 0, 0], atol=0.01)


def test_meshes_are_lit_from_the_light_source(using_opengl_renderer: None) -> None:
    pixels, camera = _image(
        "opengl",
        lambda: [_sphere(material=PbrMaterial(roughness=1))],
        ThreeDScene,
        phi=60 * DEGREES,
        theta=30 * DEGREES,
    )

    # Seen from the camera, the light is above the sphere in this direction.
    light = camera.project_point(camera.light_source.get_center())[:2]
    toward = 1.5 * light / np.linalg.norm(light)
    lit, unlit = _pixel(pixels, *toward), _pixel(pixels, *-toward)

    assert lit.sum() > 1.3 * unlit.sum()


def test_meshes_fixed_in_frame_ignore_the_camera(using_opengl_renderer: None) -> None:
    plane = _plane(0, PURE_RED).fix_in_frame()

    pixels, _ = _image("opengl", lambda: [plane], ThreeDScene, phi=80 * DEGREES)

    np.testing.assert_allclose(_pixel(pixels, 2.5, 1.5), [1, 0, 0])


def test_meshes_are_not_lit_under_a_flat_camera(using_opengl_renderer: None) -> None:
    pixels, _ = _image("opengl", lambda: [_sphere(color=PURE_RED)])

    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0], atol=0.01)


def test_the_mesh_shader_shades_as_the_lighting_function(
    using_opengl_renderer: None,
) -> None:
    from manim.renderer._lighting import AMBIENT, LightData, shade

    material = PbrMaterial(roughness=0.4, metallic=0.3)
    plane = ParametricSurface(
        lambda u, v: [u, v, 0],
        u_range=[-3, 3],
        v_range=[-2, 2],
        resolution=8,
        color=BLUE,
        material=material,
    )
    pixels, camera = _image(
        "opengl", lambda: [plane], ThreeDScene, phi=40 * DEGREES, theta=-60 * DEGREES
    )

    # The centre of the plane is drawn at the centre of the frame.
    rotation = camera.get_rotation_matrix()
    eye = camera.frame_center + rotation.T @ [0, 0, camera.get_focal_distance()]
    light = LightData(camera.light_source.get_center())
    expected = shade(
        np.array([plane.rgbas[0, :3]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((1, 3)),
        eye,
        [light],
        AMBIENT,
        material,
    )
    np.testing.assert_allclose(pixels[HEIGHT // 2, WIDTH // 2], expected[0], atol=0.02)


def test_the_mesh_shader_draws_the_highlight_of_the_lighting_function(
    using_opengl_renderer: None,
) -> None:
    from manim.renderer._lighting import AMBIENT, LightData, shade

    material = PbrMaterial(roughness=0.3, metallic=0.0)
    plane = ParametricSurface(
        lambda u, v: [u, v, 0],
        u_range=[-6, 6],
        v_range=[-4, 4],
        resolution=8,
        color=BLUE,
        material=material,
    )
    pixels, camera = _image("opengl", lambda: [plane], ThreeDScene)
    # Seen straight from above: the highlight is where the half vector is the normal.
    eye = camera.frame_center + [0, 0, camera.get_focal_distance()]
    light = LightData(camera.light_source.get_center())
    xs = np.linspace(-5, 5, 11)
    points = np.array([[x, y, 0.0] for x in xs for y in np.linspace(-3, 3, 7)])
    expected = shade(
        np.repeat(plane.rgbas[:1, :3], len(points), axis=0),
        np.repeat([[0.0, 0.0, 1.0]], len(points), axis=0),
        points,
        eye,
        [light],
        AMBIENT,
        material,
    )
    drawn = np.array([_pixel(pixels, x, y) for x, y, _ in points])
    assert np.ptp(expected[:, 2]) > 0.1  # the highlight shows
    np.testing.assert_allclose(drawn, expected, atol=0.03)


def test_rough_meshes_have_no_holes_on_their_dark_side(
    using_opengl_renderer: None,
) -> None:
    # At roughness 1 the highlight's exponent is 0; pow(0, 0) is undefined in GLSL
    # and was black on some drivers where the surface turns away from the light.
    pixels, camera = _image(
        "opengl",
        lambda: [_sphere(material=PbrMaterial(roughness=1))],
        ThreeDScene,
        phi=60 * DEGREES,
        theta=30 * DEGREES,
    )
    light = camera.project_point(camera.light_source.get_center())[:2]
    away = -light / np.linalg.norm(light)
    for radius in (0.5, 1.0, 1.5, 1.8):
        assert _pixel(pixels, *(radius * away)).sum() > 0.3


def _tilted_view(build):
    from manim import DEGREES, ThreeDScene, tempconfig

    with tempconfig(
        {"renderer": "opengl", "dry_run": True, "pixel_width": 320, "pixel_height": 180}
    ):
        scene = ThreeDScene()
        scene.set_camera_orientation(
            phi=68 * DEGREES, theta=-60 * DEGREES, focal_distance=7
        )
        scene.add(*build())
        try:
            return np.asarray(scene.get_image().convert("RGB"), dtype=int)
        finally:
            scene.renderer.close()


def _height_field(z, resolution, **kwargs):
    from manim import ParametricSurface, UnlitMaterial

    return ParametricSurface(
        lambda u, v: np.array([u, v, z(u, v)]),
        u_range=(-3, 3),
        v_range=(-3, 3),
        resolution=resolution,
        **kwargs,
    ).set_material(UnlitMaterial())


def _differing(a, b):
    drawn = (a.sum(axis=2) > 0) | (b.sum(axis=2) > 0)
    return ((np.abs(a - b).sum(axis=2) > 60) & drawn).sum() / drawn.sum()


def test_textures_are_mapped_in_perspective() -> None:
    # Review of #5174: texture coordinates were interpolated on the screen, so a
    # large triangle under a perspective camera sheared its texture. Two
    # triangles now show what a fine grid shows.
    checker = (np.indices((8, 8)).sum(axis=0) % 2 * 255).astype(np.uint8)
    texture = np.dstack(
        [checker, 255 - checker // 2, checker, np.full_like(checker, 255)]
    )
    texture = texture.repeat(32, 0).repeat(32, 1)

    def flat(resolution):
        return _tilted_view(
            lambda: [_height_field(lambda u, v: 0, resolution, texture=texture)]
        )

    assert _differing(flat((1, 1)), flat((32, 32))) < 0.01


def test_meshes_meet_where_their_surfaces_do() -> None:
    # Review of #5174: depth was interpolated on the screen, so where two large
    # triangles crossed, the wrong one showed along the intersection.
    from manim import BLUE, RED

    def crossing(resolution):
        return _tilted_view(
            lambda: [
                _height_field(lambda u, v: 0, resolution).set_color(RED),
                _height_field(lambda u, v: 0.6 * u + 0.3 * v, resolution).set_color(
                    BLUE
                ),
            ]
        )

    assert _differing(crossing((1, 1)), crossing((32, 32))) < 0.005


def _apple_software_renderer() -> bool:
    import moderngl

    context = moderngl.create_standalone_context()
    try:
        return "Apple Software Renderer" in context.info["GL_RENDERER"]
    finally:
        context.release()


@pytest.mark.skipif(
    _apple_software_renderer(),
    reason=(
        "Apple's software renderer (the macOS CI runners') drops some triangles "
        "with a vertex off screen, even in 2D: [[0.2732, 0.4678], "
        "[0.0913, -0.5413], [-1.958, 0.7636]] draws nothing. Which ones depends "
        "on their exact coordinates."
    ),
)
@pytest.mark.parametrize("reach", [3, 24])
@pytest.mark.parametrize("shift", [0, 1.5])
def test_a_mesh_reaching_behind_the_camera_is_clipped_where_it_passes_it(
    shift: float, reach: int
) -> None:
    # Review of #5174: points behind the camera were drawn without projection, so a
    # surface passing the camera showed as a small wrong patch. It is now clipped
    # just in front of the camera: a large triangle reaching behind the camera shows
    # what a fine grid of its part in front of the camera shows (which grows towards
    # the camera, as near things do). How far it reaches behind the camera does not
    # change the image: while clip z was the depth times w (not linear along an
    # edge), the strip was cut short, the more the further it reached.
    from manim import (
        DEGREES,
        ORANGE,
        ParametricSurface,
        ThreeDScene,
        UnlitMaterial,
        tempconfig,
    )

    def strip(u_max, resolution):
        with tempconfig(
            {
                "renderer": "opengl",
                "dry_run": True,
                "pixel_width": 320,
                "pixel_height": 180,
            }
        ):
            scene = ThreeDScene()
            scene.set_camera_orientation(phi=0, theta=-90 * DEGREES, focal_distance=4)
            # From x = -3 (z = 0) rising to z = 4, the camera's plane, at x = -1.
            surface = ParametricSurface(
                lambda u, v: np.array([u + shift, v, 2 * (u + 3)]),
                u_range=(-3, u_max),
                v_range=(-0.5, 0.5),
                resolution=resolution,
            )
            scene.add(surface.set_color(ORANGE).set_material(UnlitMaterial()))
            try:
                return np.asarray(scene.get_image().convert("RGB"), dtype=int)
            finally:
                scene.renderer.close()

    clipped = strip(reach, (1, 1))
    in_front = strip(-1.02, (256, 1))
    assert clipped.sum() > 0
    assert _differing(clipped, in_front) < 0.02
