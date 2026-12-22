from __future__ import annotations

import platform
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from manim import RIGHT, Scene, Square
from manim._config.utils import ManimConfig
from manim.renderer.opengl import OpenGLRenderer
from tests.assert_utils import assert_file_exists
from tests.test_scene_rendering.simple_scenes import *


def test_file_output_disables_window(
    config, using_temp_opengl_config, disabling_caching
):
    """File output should disable the window by default."""
    scene = SquareToCircle()
    renderer = scene.renderer
    scene.render()
    assert renderer.window is None
    assert_file_exists(scene._get_manager().file_writer.final_file_path)


@pytest.mark.skip(reason="Temporarily skip due to failing in Windows CI")
def test_live_preview_opengl_render_with_movies(
    config,
    using_temp_opengl_config,
    live_preview_config_movie,
    disabling_caching,
):
    """Live preview can be displayed while movie output is enabled."""
    scene = SquareToCircle()
    renderer = scene.renderer
    with scene._get_manager():
        scene.render()
        assert renderer.window is not None
        assert_file_exists(scene._get_manager().file_writer.final_file_path)
    assert renderer.window is None


@pytest.mark.skipif(
    platform.processor() == "aarch64", reason="Fails on Linux-ARM runners"
)
def test_live_preview_opengl_render_with_image_sequence(
    using_temp_opengl_config,
    live_preview_config_pngs,
    disabling_caching,
):
    """Live preview can be displayed while an image sequence is written."""
    scene = SquareToCircle()
    renderer = scene.renderer
    with scene._get_manager():
        scene.render()
        assert renderer.window is not None
    assert renderer.window is None


def test_frames_have_the_scene_size_without_a_live_preview(
    config: ManimConfig, using_opengl_renderer: None
) -> None:
    config.live_preview = False

    scene = SquareToCircle()
    assert isinstance(scene.renderer, OpenGLRenderer)
    assert not config.live_preview

    renderer = scene.renderer
    frame = renderer.render(*scene._get_manager()._frame()).pixels()

    assert frame.shape == (config.pixel_height, config.pixel_width, 4)
    assert frame.dtype == np.uint8
    assert frame.flags.c_contiguous


@pytest.mark.slow
def test_frames_have_the_scene_size_with_a_live_preview(
    config: ManimConfig, using_opengl_renderer: None
) -> None:
    # The window can have any size; frames are drawn offscreen at the scene's.
    config.live_preview = True
    config.window_size = (100, 300)

    scene = SquareToCircle()
    renderer = scene.renderer
    preview = scene._get_manager().preview
    preview.show()
    try:
        assert renderer.window is not None
        frame = renderer.render(*scene._get_manager()._frame())
        pixels = frame.pixels()
        assert pixels.shape == (config.pixel_height, config.pixel_width, 4)
        preview.present(frame)
        scene.add(Square(fill_opacity=1))
        image = scene.get_image()
        assert image.size == (config.pixel_width, config.pixel_height)
        assert not np.array_equal(image, pixels)
        # The image is drawn apart: the framebuffer still holds the frame.
        np.testing.assert_array_equal(renderer._read_pixels(), pixels)
    finally:
        renderer.close()


def test_render_without_frame_output_skips_gpu_readback(
    config,
    using_opengl_renderer,
):
    config.format = "none"
    config.live_preview = False
    scene = SquareToCircle()
    renderer = scene.renderer
    renderer._read_pixels = Mock(wraps=renderer._read_pixels)

    renderer.render(*scene._get_manager()._frame())

    renderer._read_pixels.assert_not_called()


def test_window_positions_map_to_scene_points(
    config: ManimConfig, using_opengl_renderer: None
) -> None:
    config.live_preview = True
    scene = SquareToCircle()
    scene.camera.frame.shift(RIGHT)
    preview = scene._get_manager().preview
    width, height = scene.camera.frame_width, scene.camera.frame_height
    center = scene.camera.frame_center

    np.testing.assert_allclose(preview._scene_point(0.5, 0.5, False), center)
    np.testing.assert_allclose(
        preview._scene_point(0, 1, False), center + [-width / 2, height / 2, 0]
    )
    np.testing.assert_allclose(preview._scene_point(0.25, 0, True), [width / 4, 0, 0])
    scene.renderer.close()


def test_scene_images_are_drawn_with_the_scene_settings(config, using_opengl_renderer):
    # Without an open context, images are drawn by an offscreen renderer that
    # takes the scene renderer's size and the camera's background, and no window.
    config.live_preview = False
    config.pixel_width, config.pixel_height = 64, 36
    scene = SquareToCircle()
    scene.camera.background_color = "#FF0000"
    image = scene.get_image()
    assert image.size == (64, 36)
    assert image.getpixel((0, 0))[:3] == (255, 0, 0)
    assert scene.renderer._context is None


def test_moving_camera_frame_animates(
    config: ManimConfig, using_opengl_renderer: None
) -> None:
    config.dry_run = True

    class PanAndZoom(Scene):
        def construct(self):
            self.add(Square())
            self.play(self.camera.frame.animate.scale(0.5).shift(RIGHT))

    scene = PanAndZoom()
    scene.render()
    np.testing.assert_allclose(scene.camera.frame_center, RIGHT, atol=1e-12)


def test_a_background_image_raises_instead_of_being_left_out(
    config: ManimConfig, using_opengl_renderer: None, tmp_path: Path
) -> None:
    from PIL import Image

    from manim.renderer.protocol import CapabilityError

    path = tmp_path / "background.png"
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(path)
    config.live_preview = False
    scene = SquareToCircle()
    scene.camera.background_image = str(path)
    try:
        with pytest.raises(CapabilityError, match="background image"):
            scene.renderer.render(*scene._get_manager()._frame())
    finally:
        scene.renderer.close()


def test_the_opengl_eye_is_the_shared_eye_of_a_camera_state() -> None:
    # Review of #5177: OpenGL computed the eye with its own copy of the rule and
    # flat-view distance.
    from manim import DEGREES, Scene, ThreeDScene
    from manim.renderer import _view
    from manim.renderer.frame import FrameBuilder
    from manim.renderer.opengl.renderer import _CameraView

    flat = FrameBuilder(64, 36).build(Scene().camera, [])[1].camera
    scene = ThreeDScene()
    scene.set_camera_orientation(phi=60 * DEGREES, theta=-30 * DEGREES)
    deep = FrameBuilder(64, 36).build(scene.camera, [])[1].camera
    for state in (flat, deep):
        np.testing.assert_allclose(_CameraView.of(state).eye, _view.eye(state))


def test_a_frame_is_drawn_from_its_config_alone() -> None:
    # Review of #5177: the view of a frame was kept on the renderer between
    # _set_view and drawing. A renderer that drew another camera before draws the
    # frame as a new one does, and keeps no view of its own.
    from manim import DEGREES, Square, ThreeDScene, tempconfig
    from manim.renderer.backends import OpenGL

    with tempconfig({"pixel_width": 96, "pixel_height": 54}):
        scene = ThreeDScene()
        scene.add(Square(fill_opacity=1))
        other_nodes, other = scene._get_manager()._frame()
        scene.set_camera_orientation(phi=60 * DEGREES, theta=-30 * DEGREES)
        nodes, config = scene._get_manager()._frame()
        used, fresh = OpenGL().create(), OpenGL().create()
        try:
            used.render(other_nodes, other).pixels()
            after_other = used.render(nodes, config).pixels()
            np.testing.assert_array_equal(
                after_other, fresh.render(nodes, config).pixels()
            )
            kept = {"camera_view", "perspective_uniforms", "_camera_state"}
            assert not kept & set(vars(used))
        finally:
            used.close()
            fresh.close()
