"""The OpenGL renderer draws the common mobject classes like the Cairo renderer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manim import (
    BLUE,
    DEGREES,
    DOWN,
    DR,
    GREEN,
    LEFT,
    ORANGE,
    PI,
    PURE_BLUE,
    PURE_RED,
    RED,
    RESAMPLING_ALGORITHMS,
    RIGHT,
    TAU,
    UL,
    UP,
    UR,
    YELLOW,
    Annulus,
    Arc,
    Circle,
    ImageMobject,
    Line,
    MathTex,
    Mobject,
    ParametricSurface,
    PMobject,
    Scene,
    Square,
    Text,
    ThreeDScene,
    Triangle,
    UnlitMaterial,
    VMobject,
    ZoomedScene,
    tempconfig,
)


def _text():
    return [Text("Hello, snapshots", font_size=72)]


def _equation():
    return [MathTex(r"\int_0^1 x^2\,dx = \tfrac{1}{3}").scale(2)]


def _holes():
    return [Annulus(inner_radius=1, outer_radius=2, fill_opacity=0.8, color=BLUE)]


def _gradients():
    circle = Circle(2, fill_opacity=1, stroke_width=12)
    return [circle.set_fill([PURE_RED, PURE_BLUE]).set_stroke([GREEN, ORANGE])]


def _strokes():
    zigzag = VMobject(stroke_width=30).set_points_as_corners(
        [[-4, -1, 0], [-2, 1, 0], [0, -1, 0], [2, 1, 0], [4, -1, 0]]
    )
    return [zigzag]


def _open_subpaths():
    # Each open subpath is filled as if closed by a chord to its own start.
    path = VMobject(fill_opacity=1, stroke_width=0)
    path.points = np.concatenate(
        [
            Arc(1.5, angle=PI).shift(2.5 * LEFT).points,
            Arc(1.5, angle=PI).shift(2.5 * RIGHT + UP).points,
        ]
    )
    return [path]


def _thin_lines():
    return [
        Line([-6, y, 0], [6, y + 1, 0], stroke_width=1) for y in np.linspace(-3, 2, 6)
    ]


def _point_cloud():
    cloud = PMobject(stroke_width=6)
    xs = np.linspace(-5, 5, 60)
    cloud.add_points(np.c_[xs, np.sin(xs), np.zeros_like(xs)], color=YELLOW)
    return [cloud]


def _images():
    pixels = np.zeros((8, 12, 4), dtype=np.uint8)
    pixels[..., 0] = np.linspace(0, 255, 12)[None, :]
    pixels[..., 2] = np.linspace(255, 0, 8)[:, None]
    pixels[..., 3] = 255
    sharp = ImageMobject(pixels).set_resampling_algorithm(
        RESAMPLING_ALGORITHMS["nearest"]
    )
    smooth = ImageMobject(pixels)
    return [
        sharp.scale_to_fit_width(5).shift(3 * LEFT),
        smooth.scale_to_fit_width(5).shift(3 * RIGHT),
    ]


def _overlapping():
    # Drawn one after the other: the blue square must cover the red one.
    return [
        Square(3, fill_opacity=0.6, color=RED, stroke_width=6).shift(LEFT),
        Square(3, fill_opacity=0.6, color=BLUE, stroke_width=6).shift(RIGHT),
    ]


def _image(renderer, build, scene_class=Scene):
    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 384, "pixel_height": 216}
    ):
        scene = scene_class()
        try:
            scene.add(*build(scene) if scene_class is not Scene else build())
            pixels = np.asarray(scene.get_image().convert("RGB"), dtype=float) / 255
        finally:
            scene.renderer.close()
    return pixels


@pytest.mark.parametrize(
    "build",
    [
        _text,
        _equation,
        _holes,
        _open_subpaths,
        _gradients,
        _strokes,
        _thin_lines,
        _overlapping,
        _point_cloud,
        _images,
    ],
    ids=lambda build: build.__name__.strip("_"),
)
def test_drawing_matches_cairo(
    using_opengl_renderer: None, build: Callable[[], list[Mobject]]
) -> None:
    cairo = _image("cairo", build)
    opengl = _image("opengl", build)

    assert cairo.sum() > 0
    # Within 5%: sub-pixel lines come out about 4% lighter than Cairo's.
    assert opengl.sum() == pytest.approx(cairo.sum(), rel=0.05)
    assert np.abs(opengl - cairo).mean() < 0.01


def test_stroke_edges_round_off_at_both_endpoints() -> None:
    line = Line(2.25 * LEFT, 2.25 * RIGHT, stroke_width=24)
    coverage = _image("opengl", lambda: [line])[..., 0]

    # At 27 pixels per unit the endpoints lie at x = 131.25 and 252.75.
    # Just beyond each endpoint the edge is fainter than along the line:
    # distance is measured to the endpoint, not to the infinite line.
    for column in (130, 253):
        for row in (104, 111):  # 3.5 pixels above and below the center
            assert 0 < coverage[row, column] < coverage[row, 192]


def _zoomed(scene):
    scene.setup()
    scene.zoomed_camera.frame.move_to(2 * LEFT)
    scene.zoomed_display.to_corner(DR)
    scene.activate_zooming()
    # Upright and filled, so that a view drawn upside down cannot match.
    return [Triangle(fill_opacity=1, stroke_width=0).scale(0.5).move_to(2 * LEFT)]


def _moving_camera_scene():
    # Any scene moves its camera frame; build() takes the scene, so this is not Scene.
    return Scene()


def _zoomed_scene():
    return ZoomedScene(zoomed_display_height=4, zoomed_display_width=6)


def _fixed_in_3d(scene):
    scene.set_camera_orientation(phi=65 * DEGREES, theta=-40 * DEGREES, zoom=0.8)
    scene.add_fixed_in_frame_mobjects(Text("title", font_size=48).to_corner(UL))
    scene.add_fixed_orientation_mobjects(Text("label").move_to([2, 2, 1]))
    return [Square(3, fill_opacity=0.5, color=BLUE)]


def _fixed_in_moved_frame(scene):
    scene.camera.frame.scale(0.5).shift(LEFT)
    return [
        Circle(2, color=RED, fill_opacity=0.4),
        Square(2, fill_opacity=1, stroke_width=0).to_corner(UR).fix_in_frame(),
    ]


@pytest.mark.parametrize(
    ("scene_class", "build"),
    [
        (_zoomed_scene, _zoomed),
        (ThreeDScene, _fixed_in_3d),
        (_moving_camera_scene, _fixed_in_moved_frame),
    ],
    ids=["camera_view", "fixed_in_3d", "fixed_in_moved_frame"],
)
def test_scenes_match_cairo(
    using_opengl_renderer: None,
    scene_class: type[Scene],
    build: Callable[[Scene], list[Mobject]],
) -> None:
    cairo = _image("cairo", build, scene_class)
    opengl = _image("opengl", build, scene_class)

    assert opengl.sum() == pytest.approx(cairo.sum(), rel=0.05)
    assert np.abs(opengl - cairo).mean() < 0.01


def test_images_that_compute_their_pixels_are_redrawn(
    using_opengl_renderer: None,
) -> None:
    from manim.mobject.types.image_mobject import AbstractImageMobject

    class Flashing(AbstractImageMobject):
        def __init__(self):
            self.value = 0
            super().__init__(scale_to_resolution=0)

        def get_pixel_array(self):
            pixels = np.zeros((4, 4, 4), dtype=np.uint8)
            pixels[..., self.value] = pixels[..., 3] = 255
            return pixels

    with tempconfig(
        {"renderer": "opengl", "dry_run": True, "pixel_width": 64, "pixel_height": 36}
    ):
        scene = Scene()
        image = Flashing().scale(2)
        scene.add(image)
        try:
            # One image renderer draws both images, with its texture cache.
            with scene._get_manager():
                red = np.asarray(scene.get_image())[18, 32, :3]
                image.value = 2
                blue = np.asarray(scene.get_image())[18, 32, :3]
        finally:
            scene.renderer.close()
    assert red[0] > 200
    assert red[2] < 50
    assert blue[2] > 200
    assert blue[0] < 50


def _red_over_blue(height, width):
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[: height // 2, :, 0] = 255
    pixels[height // 2 :, :, 2] = 255
    return pixels


@pytest.mark.parametrize("source", ["file", "array"])
def test_images_show_their_pixels(
    using_opengl_renderer: None, tmp_path: Path, source: str
) -> None:
    pixels = _red_over_blue(4, 6)
    if source == "file":
        path = tmp_path / "red_over_blue.png"
        Image.fromarray(_red_over_blue(64, 64)).save(path)
        image = ImageMobject(path).scale_to_fit_height(4)
    else:
        image = ImageMobject(pixels).scale_to_fit_height(4)
    scene = Scene()
    scene.add(image)
    frame = np.asarray(scene.get_image().convert("RGB"))
    height, width, _ = frame.shape
    # The centers of the image's upper and lower halves.
    np.testing.assert_array_equal(frame[int(height * 3 / 8), width // 2], [255, 0, 0])
    np.testing.assert_array_equal(frame[int(height * 5 / 8), width // 2], [0, 0, 255])


@pytest.mark.parametrize("gap", [1.1, 2.2, 2.3, 3.0])
def test_fills_that_share_a_group_are_all_drawn(gap: float) -> None:
    # Two squares that do not overlap are filled together, inside one rectangle of
    # pixels. Apple's software renderer (macOS without a GPU) lost one or both for
    # these distances when that rectangle was set with the scissor test.
    def build():
        return [
            Square(fill_opacity=1, color=RED, stroke_width=0).shift(gap * LEFT),
            Square(fill_opacity=1, color=BLUE, stroke_width=0).shift(gap * RIGHT),
        ]

    with tempconfig(
        {"renderer": "opengl", "dry_run": True, "pixel_width": 480, "pixel_height": 270}
    ):
        scene = Scene()
        try:
            scene.add(*build())
            pixels = np.asarray(scene.get_image().convert("RGB"))
        finally:
            scene.renderer.close()

    covered = pixels.max(axis=2) > 20
    # Each square is 2 of 8 units high: 67.5 pixels.
    assert covered[:, :240].sum() == pytest.approx(67.5**2, rel=0.03)
    assert covered[:, 240:].sum() == pytest.approx(67.5**2, rel=0.03)


def test_everything_is_blended_with_one_over_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Review of #5174: passes set the two-factor (SRC_ALPHA, ONE_MINUS_SRC_ALPHA),
    # which also blends alpha: a 0.5 fill over a transparent frame left alpha 0.25
    # (Cairo: 0.5). Every pass now sets OVER, which blends alpha as Cairo does.
    import moderngl

    from manim.renderer.opengl.shader import OVER

    assert OVER[2:] == (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    seen = []
    original = moderngl.Context.blend_func.fset

    def record(context, value):
        seen.append(tuple(value))
        original(context, value)

    monkeypatch.setattr(
        moderngl.Context,
        "blend_func",
        property(moderngl.Context.blend_func.fget, record),
    )
    _image("opengl", lambda: [Square(fill_opacity=0.5), Circle(fill_opacity=0.5)])
    additive = (moderngl.ONE, moderngl.ONE)  # the winding fill's accumulation
    assert seen
    assert {value for value in seen if value != additive} == {OVER}


def test_a_lit_mesh_with_a_fixed_orientation_is_lit_like_one_in_the_scene() -> None:
    # Review of #5174: the mesh was drawn in the camera's space but lit with the
    # scene's eye and light, so its highlight was on the wrong side. A sphere facing
    # the camera has its highlight where the same sphere in the scene has it.
    def highlight(fixed):
        with tempconfig(
            {
                "renderer": "opengl",
                "dry_run": True,
                "pixel_width": 240,
                "pixel_height": 135,
            }
        ):
            scene = ThreeDScene()
            scene.set_camera_orientation(phi=70 * DEGREES, theta=-30 * DEGREES)
            sphere = ParametricSurface(
                lambda u, v: (
                    1.5
                    * np.array(
                        [np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), -np.cos(v)]
                    )
                ),
                u_range=(0, TAU),
                v_range=(0, PI),
                resolution=(24, 24),
                color=BLUE,
            )
            if fixed:
                scene.add_fixed_orientation_mobjects(sphere)
            else:
                scene.add(sphere)
            try:
                pixels = np.asarray(scene.get_image().convert("RGB"), dtype=float)
            finally:
                scene.renderer.close()
        brightness = pixels.mean(axis=2)
        drawn = np.argwhere(brightness > 10)
        bright = np.argwhere(
            brightness >= np.percentile(brightness[brightness > 10], 95)
        )
        # Where the brightest pixels are, relative to the sphere's center, in radii.
        center = drawn.mean(axis=0)
        radius = np.ptp(drawn[:, 1]) / 2
        return (bright.mean(axis=0) - center) / radius

    in_scene, facing = highlight(fixed=False), highlight(fixed=True)
    assert np.linalg.norm(facing - in_scene) < 0.25


def _flat_mesh(color, z, offset):
    return ParametricSurface(
        lambda u, v: np.array([u + offset, v + offset, z]),
        u_range=(-0.8, 0.8),
        v_range=(-0.8, 0.8),
        resolution=(2, 2),
        color=color,
    ).set_material(UnlitMaterial())


def test_camera_views_hide_meshes_behind_others() -> None:
    # Review of #5174: camera-view targets had no depth buffer, so a mesh behind
    # another one, drawn later, covered it in a zoomed view (not in the frame).
    def build(scene):
        scene.setup()
        scene.zoomed_camera.frame.move_to([0.3, 0.3, 0])
        scene.zoomed_display.to_corner(UR)
        scene.activate_zooming(animate=False)
        return [_flat_mesh(RED, 1.0, 0.0), _flat_mesh(BLUE, 0.0, 0.3)]

    pixels = _image("opengl", build, _zoomed_scene)
    # The zoomed display (upper right) shows where the two overlap: red in front.
    height, width = pixels.shape[:2]
    display = pixels[: height // 2, width // 2 :]
    red = (display[..., 0] > 0.6) & (display[..., 2] < 0.4)
    blue = (display[..., 2] > 0.6) & (display[..., 0] < 0.4)
    assert red.sum() > 3 * blue.sum()


def _paths_in_perspective(scene):
    # Strokes and fills of a scene seen in strong perspective (review of #5174: the
    # perspective divide moved to the GPU; paths are drawn as on Cairo).
    scene.set_camera_orientation(
        phi=75 * DEGREES, theta=-60 * DEGREES, focal_distance=5
    )
    return [
        Circle(2.2, fill_opacity=0.6, color=BLUE).set_stroke(YELLOW, 6),
        Square(1.5, color=GREEN, stroke_width=10).shift(3 * LEFT + DOWN),
        Triangle(fill_opacity=1, color=RED).shift(3 * RIGHT + UP),
    ]


def test_paths_in_perspective_match_cairo(using_opengl_renderer: None) -> None:
    cairo = _image("cairo", _paths_in_perspective, ThreeDScene)
    opengl = _image("opengl", _paths_in_perspective, ThreeDScene)

    # Where the paths are: what Cairo and OpenGL both draw, over what either does.
    drawn_cairo, drawn_opengl = cairo.max(axis=2) > 0.1, opengl.max(axis=2) > 0.1
    overlap = (drawn_cairo & drawn_opengl).sum() / (drawn_cairo | drawn_opengl).sum()
    # Measured: 0.97 (as before the change); a divide missed or doubled: 0.67.
    assert overlap > 0.95
    assert opengl.sum() == pytest.approx(cairo.sum(), rel=0.05)


def test_group_boxes_grow_with_their_members_and_meet_boxes_they_overlap() -> None:
    # Review of #5175: _groups kept each group as [x0, y0, x1, y1, filled].
    from manim.renderer.opengl._drawing import _GroupBox

    group = _GroupBox("a", "ga", 0, 0, 10, 10, False)
    group.add("b", "gb", 5, -5, 20, 8, True)
    assert (group.x0, group.y0, group.x1, group.y1) == (0, -5, 20, 10)
    assert group.filled
    assert group.nodes == ["a", "b"]
    assert group.geometry == ["ga", "gb"]
    group.add("c", "gc", 1, 1, 2, 2, False)
    assert group.filled
    assert group.overlaps(19, 9, 30, 30)
    assert not group.overlaps(20, 0, 30, 5)
    assert not group.overlaps(0, 10, 5, 20)
    assert not group.overlaps(-10, -10, 0, 0)
