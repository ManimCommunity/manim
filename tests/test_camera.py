from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from manim import (
    BLUE,
    LEFT,
    ORIGIN,
    PURE_BLUE,
    PURE_RED,
    RED,
    RIGHT,
    UP,
    UR,
    Camera,
    CapStyleType,
    Dot,
    ImageMobject,
    ImageMobjectFromCamera,
    Line,
    LineJointType,
    Mobject,
    MovingCamera,
    MultiCamera,
    Rectangle,
    Scene,
    Square,
    ThreeDCamera,
    VMobject,
    config,
    tempconfig,
)
from manim.renderer.cairo import CairoRenderer
from manim.renderer.frame import FrameBuilder
from manim.utils.color import color_to_int_rgba

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any


class _Drawn:
    """A Cairo renderer drawing what ``camera`` sees, through the renderer interface."""

    def __init__(self, camera=None):
        self.camera = Camera() if camera is None else camera
        self.renderer = CairoRenderer()
        self._frames = FrameBuilder(config.pixel_width, config.pixel_height)
        self._pixels = None

    def render_mobjects(self, mobjects):
        """Draw a frame of ``mobjects``; :meth:`pixels` returns its pixels."""
        self._pixels = self.renderer.render(
            *self._frames.build(self.camera, mobjects)
        ).pixels()

    def pixels(self):
        """The pixels of the last frame, as ``render(...).pixels()`` returned them."""
        return self._pixels.copy()

    @property
    def _sub_targets(self):
        return self.renderer._sub_targets

    @property
    def _target(self):
        return self.renderer._target

    @property
    def _image_files(self):
        return self.renderer._image_files

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def test_camera_auto_zoom():
    camera = Camera()
    square = Square()
    margin = 0.5
    camera.auto_zoom([square], margin=margin, animate=False)
    assert camera.frame.height == square.height + margin


@pytest.mark.parametrize("camera_class", [Camera, ThreeDCamera])
@pytest.mark.parametrize("pixel_shape", [(96, 160), (192, 96)])
def test_default_camera_preserves_square_geometry(camera_class, pixel_shape):
    width, height = pixel_shape
    with tempconfig({"pixel_width": width, "pixel_height": height}):
        camera = camera_class()
        assert camera.frame_width == pytest.approx(config.frame_width)
        assert camera.frame_width / camera.frame_height == pytest.approx(width / height)
        frame_points = camera.frame.points.copy()
        renderer = _Drawn(camera)
        try:
            renderer.render_mobjects(
                [Square(fill_color="#ffffff", fill_opacity=1, stroke_width=0)],
            )
            pixels = renderer.pixels()
            rows, columns = np.where(pixels[:, :, 0] > 128)
            assert len(rows) > 0
            assert np.ptp(columns) == pytest.approx(np.ptp(rows), abs=1)
            np.testing.assert_array_equal(camera.frame.points, frame_points)
        finally:
            renderer.close()


@pytest.mark.parametrize(
    ("dimensions", "expected_width", "expected_height"),
    [
        ({"frame_width": 6}, 6, 12),
        ({"frame_height": 6}, 3, 6),
        ({"frame_width": 6, "frame_height": 3}, 6, 3),
    ],
)
def test_camera_resolves_only_unspecified_dimensions(
    dimensions, expected_width, expected_height
):
    with tempconfig({"pixel_width": 60, "pixel_height": 120}):
        camera = Camera(**dimensions)
        assert camera.frame_width == pytest.approx(expected_width)
        assert camera.frame_height == pytest.approx(expected_height)


def test_default_scene_camera_auto_zoom():
    with tempconfig({"dry_run": True, "quality": "low_quality"}):
        scene = Scene()
        square = Square().move_to([2, 0, 0])
        scene.play(scene.camera.auto_zoom([square], margin=0.5))

    assert scene.camera.frame_center.tolist() == square.get_center().tolist()
    assert scene.camera.frame_height == square.height + 0.5


def test_mobject_get_image_uses_temporary_renderer():
    with tempconfig({"pixel_width": 32, "pixel_height": 18}):
        image = Square(color=BLUE, fill_opacity=1).get_image()

    pixels = np.asarray(image)
    assert image.size == (32, 18)
    assert np.any(pixels[:, :, 2] > 0)


def test_renderer_owns_background_readback():
    with tempconfig({"pixel_width": 8, "pixel_height": 4}):
        renderer = _Drawn(Camera(background_color=RED, background_opacity=0.5))
        try:
            renderer.render_mobjects([Mobject()])
            pixels = renderer.pixels()
            expected = color_to_int_rgba(RED, 0.5)
            assert np.all(pixels == expected)

            pixels[:] = 0
            assert np.all(renderer.pixels() == expected)
        finally:
            renderer.close()


def test_background_image_is_loaded_by_renderer(tmp_path):
    source = np.array(
        [
            [[255, 0, 0, 255], [0, 255, 0, 192]],
            [[0, 0, 255, 128], [255, 255, 0, 64]],
        ],
        dtype=np.uint8,
    )
    image_path = tmp_path / "asymmetric.png"
    Image.fromarray(source, mode="RGBA").save(image_path)

    with tempconfig({"pixel_width": 2, "pixel_height": 2}):
        camera = Camera(background_image=str(image_path))
        renderer = _Drawn(camera)
        try:
            renderer.render_mobjects([Mobject()])
            np.testing.assert_array_equal(renderer.pixels(), source)
        finally:
            renderer.close()


def test_background_image_is_resized_to_target(tmp_path):
    source = np.zeros((2, 4, 4), dtype=np.uint8)
    source[:, :2] = [255, 0, 0, 255]
    source[:, 2:] = [0, 0, 255, 255]
    image_path = tmp_path / "wide.png"
    Image.fromarray(source, mode="RGBA").save(image_path)

    with tempconfig({"pixel_width": 2, "pixel_height": 2}):
        renderer = _Drawn(Camera(background_image=str(image_path)))
        try:
            renderer.render_mobjects([Mobject()])
            expected = np.asarray(
                Image.fromarray(source, mode="RGBA").resize((2, 2)),
                dtype=np.uint8,
            )
            np.testing.assert_array_equal(renderer.pixels(), expected)
        finally:
            renderer.close()


def test_background_image_objects_are_read_each_time_they_are_drawn():
    image = Image.new("RGBA", (2, 2), (255, 0, 0, 255))
    square = Square(side_length=20, fill_opacity=1, stroke_width=0)
    square.color_using_background_image(image)
    with tempconfig({"pixel_width": 2, "pixel_height": 2}):
        renderer = _Drawn()
        try:
            renderer.render_mobjects([square])
            image.paste((0, 0, 255, 255), (0, 0, 2, 2))  # edited in place
            renderer.render_mobjects([square])
            assert renderer.pixels()[0, 0].tolist() == [0, 0, 255, 255]
        finally:
            renderer.close()


def test_nested_view_preserves_square_geometry():
    with tempconfig({"pixel_width": 96, "pixel_height": 160}):
        view = ImageMobjectFromCamera(Camera())
        view.set(width=8)
        renderer = _Drawn(MultiCamera([view]))
        try:
            renderer.render_mobjects(
                [Square(fill_color="#ffffff", fill_opacity=1, stroke_width=0), view]
            )
            pixels = renderer._sub_targets[view.uid].read_pixels()
            rows, columns = np.where(pixels[:, :, 0] > 128)
            assert len(rows) > 0
            assert np.ptp(columns) == pytest.approx(np.ptp(rows), abs=1)
        finally:
            renderer.close()


def test_camera_view_with_a_side_in_line_with_its_longest_side_is_drawn():
    # Corners in drawing order A, B, C, D: the side D -> A before the longest side
    # A -> B lies on its line, the side B -> C after it does not.
    a, b, c, d = (-3, 0, 0), (3, 0, 0), (1, 2.5, 0), (-3.5, 0, 0)
    with tempconfig({"pixel_width": 160, "pixel_height": 90}):
        view = ImageMobjectFromCamera(Camera(background_color="#ffffff"))
        view.points = np.array([a, b, d, c], dtype=float)
        renderer = _Drawn(MultiCamera([view]))
        try:
            renderer.render_mobjects([view])
            assert renderer.pixels()[..., 0].any()
        finally:
            renderer.close()


def test_closed_renderer_rejects_drawing():
    with tempconfig({"pixel_width": 8, "pixel_height": 4}):
        renderer = _Drawn()
        renderer.close()
        with pytest.raises(RuntimeError, match="closed"):
            renderer.render_mobjects([])


@pytest.mark.parametrize("renderer_name", ["cairo", "opengl"])
def test_camera_views_do_not_show_camera_views(renderer_name: str) -> None:
    # The inner view shows a red camera; the outer view's camera looks at it.
    with tempconfig(
        {
            "renderer": renderer_name,
            "dry_run": True,
            "pixel_width": 160,
            "pixel_height": 90,
        }
    ):
        inner = ImageMobjectFromCamera(Camera(background_color=PURE_RED))
        inner.set(height=2).shift(4 * LEFT)
        outer_camera = MultiCamera([inner], background_color=PURE_BLUE)
        outer_camera.frame.move_to(inner)
        outer = ImageMobjectFromCamera(outer_camera).set(height=3).shift(3 * RIGHT)

        class Views(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=MultiCamera, **kwargs)
                self.camera.add_image_mobject_from_camera(inner)
                self.camera.add_image_mobject_from_camera(outer)

        scene = Views()
        try:
            scene.add(inner, outer)
            pixels = np.asarray(scene.get_image())
        finally:
            scene.renderer.close()

    # The inner view is drawn in the scene; the outer view, whose camera looks at
    # it, shows only its own background there.
    red = (pixels[..., 0] > 200) & (pixels[..., 2] < 50)
    blue = (pixels[..., 2] > 200) & (pixels[..., 0] < 50)
    left, right = red[:, :80], red[:, 80:]
    assert left.any()
    assert blue[:, 80:].any()
    assert not right.any()


def _angled_line(**kwargs):
    return VMobject(stroke_width=20, **kwargs).set_points_as_corners(
        [LEFT, ORIGIN, LEFT + UP]
    )


def _render_pixels(mobjects):
    renderer = _Drawn(Camera())
    try:
        renderer.render_mobjects(mobjects)
        return renderer.pixels().copy()
    finally:
        renderer.close()


@pytest.mark.parametrize(
    "styled_kwargs",
    [
        {"cap_style": CapStyleType.ROUND},
        {"cap_style": CapStyleType.SQUARE},
        {"joint_type": LineJointType.ROUND},
        {"joint_type": LineJointType.BEVEL},
    ],
)
def test_auto_stroke_style_does_not_inherit_previous_style(styled_kwargs):
    # The two mobjects do not overlap, so the drawing order must not matter.
    styled = _angled_line(**styled_kwargs).shift(3 * LEFT)
    default = _angled_line().shift(3 * RIGHT)

    np.testing.assert_array_equal(
        _render_pixels([styled, default]), _render_pixels([default, styled])
    )


def test_3d_camera_angles_follow_their_trackers():
    camera = ThreeDCamera(phi=0.25, theta=0.5)
    camera.set_phi(1.0)
    camera.theta_tracker.set_value(2.0)
    assert (camera.phi, camera.theta) == (1.0, 2.0)
    with pytest.raises(AttributeError):
        camera.phi = 0.5


@pytest.mark.parametrize(
    "degenerate",
    [
        VMobject(),
        VMobject().set_points(np.array([[np.nan, np.nan, np.nan]])),
    ],
    ids=["empty", "non-finite"],
)
def test_degenerate_vmobject_does_not_repaint_previous_path(degenerate):
    with tempconfig({"pixel_width": 32, "pixel_height": 18}):
        square = Square(fill_color=RED, fill_opacity=1, stroke_width=0)
        degenerate.set_fill(BLUE, opacity=1).set_stroke(width=0)
        np.testing.assert_array_equal(
            _render_pixels([square, degenerate]), _render_pixels([square])
        )


def test_3d_images_line_up_with_vmobjects_when_frame_center_moves():
    with tempconfig({"pixel_width": 160, "pixel_height": 90}):
        camera = ThreeDCamera()
        camera.frame_center = 2 * RIGHT
        image = ImageMobject(np.full((2, 2, 3), 255, dtype=np.uint8)).set(width=2)
        square = Square(side_length=2, fill_color="#ffffff", fill_opacity=1)
        image.move_to(2 * RIGHT)
        square.move_to(2 * RIGHT).set_stroke(width=0)

        def white_columns(mobject):
            renderer = _Drawn(camera)
            try:
                renderer.render_mobjects([mobject])
                return np.where(renderer.pixels()[..., 0].max(axis=0) > 128)[0]
            finally:
                renderer.close()

        image_columns, square_columns = white_columns(image), white_columns(square)
        assert len(image_columns) > 0
        assert image_columns.min() == pytest.approx(square_columns.min(), abs=1)
        assert image_columns.max() == pytest.approx(square_columns.max(), abs=1)


@pytest.mark.parametrize("renderer_name", ["cairo", "opengl"])
def test_copied_camera_view_shows_the_same_camera(renderer_name):
    settings = {
        "renderer": renderer_name,
        "dry_run": True,
        "pixel_width": 160,
        "pixel_height": 90,
    }
    with tempconfig(settings):
        scene = Scene()
        source = Camera(background_color=RED)
        view = ImageMobjectFromCamera(source).set(height=2).shift(3 * LEFT)
        copy = view.copy().shift(6 * RIGHT)
        assert copy.camera is source
        # The scene's camera has the view; the copy is only added to the scene.
        scene._camera = MultiCamera([view])
        scene.add(view, copy)
        try:
            red = np.asarray(scene.get_image())[..., 0] > 128
        finally:
            scene.renderer.close()
    left, right = red[:, :80], red[:, 80:]
    assert left.sum() > 0
    assert right.sum() == pytest.approx(left.sum(), rel=0.1)


def test_3d_camera_computes_its_view_once_per_frame(monkeypatch):
    camera = ThreeDCamera(phi=1, theta=0.5)
    reads = []
    frame_center = ThreeDCamera.frame_center.fget
    monkeypatch.setattr(
        ThreeDCamera,
        "frame_center",
        property(lambda camera: reads.append(1) or frame_center(camera)),
    )
    squares = [Square().shift(0.1 * i * RIGHT) for i in range(20)]
    with tempconfig({"pixel_width": 32, "pixel_height": 18}):
        renderer = _Drawn(camera)
        try:
            renderer.render_mobjects(squares)
        finally:
            renderer.close()
    assert len(reads) <= 2


def test_frames_leave_out_excluded_mobjects() -> None:
    with tempconfig({"pixel_width": 16, "pixel_height": 8}):
        camera = Camera()
        frames = FrameBuilder(16, 8)
        square = Square(fill_opacity=1, color=RED).scale(4)
        _, frame_config = frames.build(camera, [square])
        with CairoRenderer() as renderer:
            excluded = frames.nodes(camera, [square], excluded_mobjects=[square])
            pixels = renderer.render(excluded, frame_config).pixels()
            assert np.all(pixels[..., :3] == 0)
            included = frames.nodes(camera, [square])
            pixels = renderer.render(included, frame_config).pixels()
            assert np.any(pixels[..., 0] > 0)


def test_camera_views_share_the_image_files_read_for_the_frame(tmp_path, monkeypatch):
    # A camera view of the same size as the frame needs the same pixels of a
    # background file; it should not read the file again.
    from manim.renderer.cairo import target

    path = tmp_path / "background.png"
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(path)
    reads = []
    monkeypatch.setattr(
        target.Image,
        "open",
        lambda fp, *args, open=Image.open: reads.append(fp) or open(fp, *args),
    )
    square = Square(side_length=20, fill_opacity=1, stroke_width=0)
    square.color_using_background_image(str(path))
    with tempconfig({"pixel_width": 4, "pixel_height": 4}):
        view = ImageMobjectFromCamera(Camera())
        view.set(width=config.frame_width)
        renderer = _Drawn(MultiCamera([view]))
        try:
            renderer.render_mobjects([square, view])
            renderer.render_mobjects([square, view])
        finally:
            renderer.close()
    assert len(reads) == 1


def test_closing_a_renderer_releases_the_image_files_it_read(tmp_path):
    path = tmp_path / "background.png"
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(path)
    with tempconfig({"pixel_width": 4, "pixel_height": 4}):
        renderer = _Drawn(Camera(background_image=str(path)))
        renderer.render_mobjects([Square()])
        assert renderer._image_files._images
        renderer.close()
    assert not renderer._image_files._images


def test_moving_camera_classes_are_deprecated(manim_caplog):
    from manim import MovingCameraScene, ZoomedScene

    camera = MovingCamera()
    assert isinstance(camera, Camera)
    assert "MovingCamera has been deprecated" in manim_caplog.text
    manim_caplog.clear()
    scene = MovingCameraScene()
    assert isinstance(scene.camera, Camera)
    assert "MovingCameraScene has been deprecated" in manim_caplog.text
    manim_caplog.clear()
    ZoomedScene()
    assert "deprecated" not in manim_caplog.text


def test_auto_zoom_to_a_point_needs_a_margin():
    # Zooming to a mobject without size gave the frame no size, and every
    # later zoom divided by it.
    camera = Camera()
    with pytest.raises(ValueError, match="use a larger margin"):
        camera.auto_zoom([Dot().scale(0)], animate=False)
    assert camera.frame.width > 0
    camera.auto_zoom([Dot().scale(0)], margin=1, animate=False)
    assert camera.frame.height == pytest.approx(1)
    camera.auto_zoom([Square()], animate=False)
    assert camera.frame.height == pytest.approx(2)


def test_auto_zoom_checks_the_side_it_fits():
    # The frame fits this rectangle's height, which a margin of -1.2 makes
    # negative, although the width plus the margin is still positive.
    camera = Camera()
    with pytest.raises(ValueError, match="height of -0.2"):
        camera.auto_zoom([Rectangle(width=1.5, height=1)], margin=-1.2, animate=False)
    assert camera.frame.height == pytest.approx(config.frame_height)
    camera.auto_zoom([Rectangle(width=1.5, height=1)], margin=-0.5, animate=False)
    assert camera.frame.height == pytest.approx(0.5)


def test_a_cairo_renderer_closes_at_the_end_of_a_with_block():
    frame = FrameBuilder(16, 8).build(Camera(), [Square()])
    with CairoRenderer() as renderer:
        renderer.render(*frame)
    with pytest.raises(RuntimeError, match="closed"):
        renderer.render(*frame)


def test_mobjects_fixed_in_frame_stay_put_when_the_camera_moves() -> None:
    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        renderer = _Drawn(MovingCamera())
        hud = Square(1, fill_opacity=1, stroke_width=0).to_corner(UR).fix_in_frame()
        try:
            renderer.render_mobjects([hud])
            before = renderer.pixels().copy()
            renderer.camera.frame.scale(0.5).shift(LEFT)
            renderer.render_mobjects([hud])
            np.testing.assert_array_equal(renderer.pixels(), before)
        finally:
            renderer.close()


def test_a_masked_stroke_keeps_its_opacity() -> None:
    def frame_of(opacity):
        line = Line(LEFT, RIGHT).set_stroke(RED, width=40, opacity=opacity)
        line.color_using_background_image(Image.new("RGBA", (64, 36), "white"))
        renderer = _Drawn(Camera())
        try:
            renderer.render_mobjects([line])
            return renderer.pixels().copy()
        finally:
            renderer.close()

    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        faint, opaque = frame_of(0.2), frame_of(1)
    # Over the black background, the white image shows as bright as the stroke is
    # opaque.
    assert 0 < faint[18, 32, 0] < opaque[18, 32, 0] / 2


def _frame_of(mobjects, renderer):
    renderer.render_mobjects(mobjects)
    return renderer.pixels().copy()


@pytest.mark.parametrize(
    "change",
    [
        lambda square: square.shift(RIGHT),
        lambda square: setattr(square, "tolerance_for_point_equality", 0.5),
        lambda square: square.fix_in_frame(),
    ],
    ids=["points", "tolerance", "fixed in frame"],
)
def test_redrawn_frames_follow_changes(change: Callable[[Mobject], Any]) -> None:
    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        square = Square(fill_opacity=1)
        renderer = _Drawn(MovingCamera())
        renderer.camera.frame.shift(LEFT)
        fresh = _Drawn(MovingCamera())
        fresh.camera.frame.shift(LEFT)
        try:
            before = _frame_of([square], renderer)
            assert np.array_equal(_frame_of([square], renderer), before)
            change(square)
            np.testing.assert_array_equal(
                _frame_of([square], renderer), _frame_of([square], fresh)
            )
        finally:
            renderer.close()
            fresh.close()


def test_paths_of_mobjects_without_a_key_are_not_reused() -> None:
    class Wobbly(VMobject):
        _drawn_from_fields = False

    with tempconfig({"pixel_width": 64, "pixel_height": 36}):
        shape = Wobbly(fill_opacity=1)
        shape.points = Square().points
        renderer = _Drawn(Camera())
        try:
            _frame_of([shape], renderer)
            assert not renderer._target.path_cache._current
        finally:
            renderer.close()
