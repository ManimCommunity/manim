"""Both renderers draw meshes: OpenGL with depth testing and lighting per pixel,
Cairo as faces sorted far to near, lit per face by the same function.
"""

from collections.abc import Callable

import numpy as np
import pytest

from manim import (
    BLUE,
    DEGREES,
    OUT,
    PI,
    PURE_BLUE,
    PURE_RED,
    RIGHT,
    TAU,
    ImageMobject,
    MeshMobject,
    ParametricSurface,
    Scene,
    Square,
    ThreeDScene,
    config,
    tempconfig,
)
from manim.appearance.material import PbrMaterial, UnlitMaterial

WIDTH, HEIGHT = 384, 216
RENDERERS = pytest.mark.parametrize("renderer", ["cairo", "opengl"])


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
            camera = scene.camera
            # Where the scene's light is (a ThreeDScene's), for the tests.
            light = getattr(scene, "light", None)
            camera.light_position = None if light is None else light.position.copy()
        finally:
            scene.renderer.close()
    return pixels, camera


def _pixel(pixels, x, y):
    """The pixel at scene coordinates ``(x, y)`` seen from the default camera."""
    column = int((x / config.frame_width + 0.5) * WIDTH)
    row = int((0.5 - y / config.frame_height) * HEIGHT)
    return pixels[row, column]


def _plane(z, color, resolution=4, **kwargs):
    return ParametricSurface(
        lambda u, v: [u, v, z],
        u_range=[-3, 3],
        v_range=[-2, 2],
        resolution=resolution,
        color=color,
        material=UnlitMaterial(),
        **kwargs,
    )


def _sphere(radius=2, resolution=(48, 24), **kwargs):
    return ParametricSurface(
        lambda u, v: (
            radius
            * np.array([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), -np.cos(v)])
        ),
        u_range=[0, TAU],
        v_range=[0, np.pi],
        resolution=resolution,
        **kwargs,
    )


@RENDERERS
def test_texture_alpha_is_multiplied_by_each_faces_vertex_alpha(renderer: str) -> None:
    def build():
        # Disjoint triangles, sampled at their centroids. Cairo averages the
        # three corner opacities; OpenGL interpolates them at each pixel.
        points = [
            [x + dx, y, 0] for x in (-4, 0, 4) for dx, y in ((-1, -1), (1, -1), (0, 2))
        ]
        mesh = MeshMobject(
            np.array(points, dtype=float),
            np.arange(9, dtype=np.int32).reshape(3, 3),
            texture=np.array([[[255, 255, 255, 153]]], dtype=np.uint8),
            uvs=np.zeros((9, 2)),
            material=UnlitMaterial(),
        )
        colors = np.ones((9, 4))
        colors[:, 3] = [0, 0, 0, 0, 0, 1, 1, 1, 1]
        return [mesh.set_vertex_colors(colors)]

    pixels, _ = _image(renderer, build)
    for x, expected in ((-4, 0), (0, 0.2), (4, 0.6)):
        np.testing.assert_allclose(_pixel(pixels, x, 0), expected, atol=0.02)


@RENDERERS
def test_texture_is_drawn_like_an_image(renderer: str) -> None:
    # u runs left to right across the image, v from its bottom to its top.
    texture = np.zeros((40, 60, 4), dtype=np.uint8)
    texture[..., 0] = np.linspace(0, 255, 60)[None, :]
    texture[..., 2] = np.linspace(255, 0, 40)[:, None]
    texture[..., 3] = 255

    # Cairo colors each face by the texture at its middle.
    surface, _ = _image(
        renderer, lambda: [_plane(0, BLUE, resolution=(60, 40), texture=texture)]
    )
    image, _ = _image(
        "cairo",
        lambda: [
            ImageMobject(texture).stretch_to_fit_width(6).stretch_to_fit_height(4)
        ],
    )

    assert np.abs(surface - image).mean() < 0.01


@RENDERERS
def test_opaque_meshes_hide_what_is_behind_them(renderer: str) -> None:
    front = _plane(1, PURE_RED)
    back = _plane(-1, PURE_BLUE)

    pixels, _ = _image(renderer, lambda: [front, back], ThreeDScene)

    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0])


@RENDERERS
@pytest.mark.parametrize("scene_class", [Scene, ThreeDScene])
def test_faces_of_a_mesh_hide_those_behind_them(
    renderer: str, scene_class: type[Scene]
) -> None:
    # The sphere's near half is red, its far half blue. Turned over, its faces come
    # near to far.
    sphere = _sphere(1, material=UnlitMaterial()).rotate(PI, RIGHT)
    near = sphere.points[:, 2] > 0
    rgbas = np.zeros((len(near), 4))
    rgbas[:, 0], rgbas[:, 2], rgbas[:, 3] = near, ~near, 1
    sphere.set_vertex_colors(rgbas)

    pixels, _ = _image(renderer, lambda: [sphere], scene_class)

    # Off the pole, where on Cairo many faces meet.
    np.testing.assert_allclose(_pixel(pixels, 0.4, 0.3), [1, 0, 0], atol=0.05)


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


@RENDERERS
def test_meshes_are_lit_from_the_light_source(renderer: str) -> None:
    pixels, camera = _image(
        renderer,
        lambda: [_sphere(material=PbrMaterial(roughness=1))],
        ThreeDScene,
        phi=60 * DEGREES,
        theta=30 * DEGREES,
    )

    # Seen from the camera, the light is above the sphere in this direction.
    light = camera.project_point(camera.light_position)[:2]
    toward = 1.5 * light / np.linalg.norm(light)
    lit, unlit = _pixel(pixels, *toward), _pixel(pixels, *-toward)

    assert lit.sum() > 1.3 * unlit.sum()


@RENDERERS
def test_meshes_fixed_in_frame_ignore_the_camera(renderer: str) -> None:
    plane = _plane(0, PURE_RED).fix_in_frame()

    pixels, _ = _image(renderer, lambda: [plane], ThreeDScene, phi=80 * DEGREES)

    np.testing.assert_allclose(_pixel(pixels, 2.5, 1.5), [1, 0, 0])


@RENDERERS
def test_meshes_are_not_lit_under_a_flat_camera(renderer: str) -> None:
    pixels, _ = _image(renderer, lambda: [_sphere(color=PURE_RED)])

    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0], atol=0.01)


def _scene_light(camera):
    """The scene's light where ``_image`` found it, as renderers get it."""
    from manim.constants import DEFAULT_LIGHT_INTENSITY
    from manim.renderer.protocol import LightState

    return LightState(camera.light_position, (1.0, 1.0, 1.0), DEFAULT_LIGHT_INTENSITY)


def test_the_mesh_shader_shades_as_the_lighting_function(
    using_opengl_renderer: None,
) -> None:
    from manim.constants import DEFAULT_AMBIENT_LIGHT as AMBIENT
    from manim.renderer._lighting import shade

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
    light = _scene_light(camera)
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
    from manim.constants import DEFAULT_AMBIENT_LIGHT as AMBIENT
    from manim.renderer._lighting import shade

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
    light = _scene_light(camera)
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
    light = camera.project_point(camera.light_position)[:2]
    away = -light / np.linalg.norm(light)
    for radius in (0.5, 1.0, 1.5, 1.8):
        assert _pixel(pixels, *(radius * away)).sum() > 0.3


@RENDERERS
def test_faces_are_lit_as_the_lighting_function(renderer: str) -> None:
    from manim.constants import DEFAULT_AMBIENT_LIGHT as AMBIENT
    from manim.renderer._lighting import shade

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
        renderer, lambda: [plane], ThreeDScene, phi=40 * DEGREES, theta=-60 * DEGREES
    )

    rotation = camera.get_rotation_matrix()
    eye = camera.frame_center + rotation.T @ [0, 0, camera.get_focal_distance()]
    expected = shade(
        np.array([plane.rgbas[0, :3]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((1, 3)),
        eye,
        [_scene_light(camera)],
        AMBIENT,
        material,
    )
    # Cairo lights each face at its middle, so allow for the face's size.
    np.testing.assert_allclose(pixels[HEIGHT // 2, WIDTH // 2], expected[0], atol=0.05)


def test_a_material_change_redraws_on_cairo() -> None:
    from manim.renderer.cairo import CairoRenderer
    from manim.renderer.frame import FrameBuilder

    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        scene = ThreeDScene()
        sphere = _sphere(color=BLUE)
        frames = FrameBuilder(64, 36)
        with CairoRenderer() as renderer, CairoRenderer() as fresh:
            renderer.render(*frames.build(scene.camera, [sphere]))
            renderer.render(*frames.build(scene.camera, [sphere]))
            sphere.material = PbrMaterial(roughness=1, metallic=1)
            reused = renderer.render(*frames.build(scene.camera, [sphere])).pixels()
            drawn = fresh.render(*frames.build(scene.camera, [sphere])).pixels()
            np.testing.assert_array_equal(reused, drawn)


FACE_CHANGES = {
    "shift": lambda mesh: mesh.shift(RIGHT),
    "vertex colors": lambda mesh: mesh.set_vertex_colors(
        np.tile([1.0, 0.0, 0.0, 1.0], (len(mesh.points), 1))
    ),
    "opacity": lambda mesh: mesh.set_opacity(0.5),
    "material": lambda mesh: setattr(
        mesh, "material", PbrMaterial(roughness=1, metallic=1)
    ),
}


@pytest.mark.parametrize("change", FACE_CHANGES.values(), ids=FACE_CHANGES)
def test_face_keys_follow_every_change_of_the_mesh(
    change: Callable[[ParametricSurface], object],
) -> None:
    from manim.renderer.cairo._mesh_faces import mesh_faces
    from manim.renderer.extract import snapshot

    camera = ThreeDScene().camera
    sphere = _sphere(color=BLUE, resolution=(4, 2))

    def keys():
        faces = mesh_faces(snapshot(sphere), camera.state(), (WIDTH, HEIGHT))
        return [face.key for face in faces]

    before = keys()
    assert keys() == before
    change(sphere)
    after = keys()
    assert not set(after) & set(before)


def test_faces_are_drawn_anew_when_the_camera_turns() -> None:
    # Face keys do not follow the camera: Cairo keeps no paths under a 3D view, so
    # faces are lit and sorted every frame.
    from manim.renderer.cairo import CairoRenderer
    from manim.renderer.frame import FrameBuilder

    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        scene = ThreeDScene()
        camera = scene.camera
        sphere = _sphere(color=BLUE, resolution=(8, 4))
        frames = FrameBuilder(64, 36)
        with CairoRenderer() as renderer, CairoRenderer() as fresh:
            camera.set_phi(60 * DEGREES)
            renderer.render(*frames.build(camera, [sphere]))
            renderer.render(*frames.build(camera, [sphere]))
            camera.set_theta(30 * DEGREES)
            reused = renderer.render(*frames.build(camera, [sphere])).pixels()
            drawn = fresh.render(*frames.build(camera, [sphere])).pixels()
            np.testing.assert_array_equal(reused, drawn)


def test_faces_are_sorted_by_their_own_middle() -> None:
    from manim.renderer.cairo._mesh_faces import mesh_faces
    from manim.renderer.extract import snapshot

    # A tetrahedron around the origin: the middle of every face's bounding box is
    # the origin, the mean of its corners is not.
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    mesh = MeshMobject(
        points=corners, triangles=np.array([[0, 1, 2], [3, 0, 2], [0, 1, 3], [3, 1, 2]])
    )
    references = [
        face.payload.depth_reference
        for face in mesh_faces(
            snapshot(mesh), ThreeDScene().camera.state(), (WIDTH, HEIGHT)
        )
    ]
    middles = corners[mesh.triangles].mean(axis=1)
    assert sorted(map(tuple, np.round(references, 9))) == sorted(
        map(tuple, np.round(middles, 9))
    )


def test_face_outlines_look_alike_on_both_renderers(
    using_opengl_renderer: None,
) -> None:
    def surface():
        plane = _plane(0, PURE_BLUE, resolution=(6, 4))
        return [plane.set_stroke(PURE_RED, width=4)]

    cairo, _ = _image("cairo", surface)
    opengl, _ = _image("opengl", surface)

    # Inside the surface the outlines land on the same pixels. (At its border,
    # OpenGL draws only the half of the outline that lies on the surface. Cairo
    # strokes each face's outline, so a side shared by two faces is drawn twice and
    # comes out darker; OpenGL draws it once, half in each face.)
    inside = np.s_[
        int((0.5 - 1.9 / config.frame_height) * HEIGHT) : int(
            (0.5 + 1.9 / config.frame_height) * HEIGHT
        ),
        int((0.5 - 2.9 / config.frame_width) * WIDTH) : int(
            (0.5 + 2.9 / config.frame_width) * WIDTH
        ),
        0,
    ]
    outlined_cairo, outlined_opengl = cairo[inside] > 0.25, opengl[inside] > 0.25
    assert outlined_cairo.sum() > 0
    assert (outlined_cairo != outlined_opengl).mean() < 0.005


@RENDERERS
def test_meshes_are_sorted_with_3d_paths(renderer: str) -> None:
    # Added before the plane, but in front of it: drawn after it.
    square = Square(2, fill_opacity=1, color=PURE_RED).shift(OUT)
    square.set_sort_by_depth(True)
    plane = _plane(0, PURE_BLUE)

    pixels, _ = _image(renderer, lambda: [square, plane], ThreeDScene)

    assert _pixel(pixels, 0, 0)[0] > 0.9


def _two_triangles(order, color_near, color_far):
    """A mesh of two triangles over the frame's middle, one nearer the viewer; in
    ``order``, the near one's index first or last.
    """
    near = [[-2, -2, 1], [2, -2, 1], [0, 2, 1]]
    far = [[-2, -2, -1], [2, -2, -1], [0, 2, -1]]
    points = np.array(near + far if order == "near first" else far + near, float)
    near_colors = [color_near] * 3
    far_colors = [color_far] * 3
    mesh = MeshMobject(
        points=points,
        triangles=np.array([[0, 1, 2], [3, 4, 5]]),
        material=UnlitMaterial(),
    )
    mesh.rgbas = np.array(
        near_colors + far_colors if order == "near first" else far_colors + near_colors
    )
    return mesh


@RENDERERS
@pytest.mark.parametrize("order", ["near first", "near last"])
def test_a_fixed_mesh_hides_its_own_triangles(renderer: str, order: str) -> None:
    mesh = _two_triangles(order, [1, 0, 0, 1], [0, 0, 1, 1]).fix_in_frame()
    pixels, _ = _image(renderer, lambda: [mesh], ThreeDScene, phi=60 * DEGREES)
    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0])


@RENDERERS
def test_a_fixed_mesh_is_not_hidden_by_the_depth_of_the_scene(renderer: str) -> None:
    # A sphere drawn before it fills the depth buffer in front of where the fixed
    # mesh's triangles lie.
    def mobjects():
        mesh = _two_triangles("near first", [1, 0, 0, 1], [1, 0, 0, 1]).fix_in_frame()
        sphere = _sphere(radius=3, color=PURE_BLUE, material=UnlitMaterial()).shift(
            4 * OUT
        )
        return [sphere, mesh]

    pixels, _ = _image(renderer, mobjects, ThreeDScene)
    np.testing.assert_allclose(_pixel(pixels, 0, 0), [1, 0, 0])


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
