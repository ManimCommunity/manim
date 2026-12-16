"""Current-state inspection is independent of animation and movie emission."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from manim import RIGHT, Scene, Square, ThreeDScene, ZoomedScene, tempconfig


@pytest.fixture(params=["cairo", "opengl"])
def image_scene(request):
    with tempconfig(
        {
            "renderer": request.param,
            "dry_run": True,
            "pixel_width": 128,
            "pixel_height": 128,
            "frame_rate": 4,
        }
    ):
        scene = Scene()
        yield scene
        scene.renderer.close()


def test_fresh_image_without_evaluation(image_scene, monkeypatch):
    scene = image_scene
    calls = []
    square = Square(fill_opacity=1, stroke_width=0)
    square.add_updater(lambda m, dt: calls.append(dt))
    scene.add(square)
    calls.clear()

    def unexpected(*args, **kwargs):
        pytest.fail("Image inspection must not execute or emit movie frames")

    monkeypatch.setattr(scene, "construct", unexpected)
    monkeypatch.setattr(scene._get_manager().file_writer, "write_frame", unexpected)
    old = scene.renderer.render(*scene._get_manager()._frame()).pixels()
    square.shift(3 * RIGHT)
    image = scene.get_image()
    assert isinstance(image, Image.Image)
    assert image.size == (128, 128)
    assert not np.array_equal(old, np.asarray(image))
    square.shift(-3 * RIGHT)
    # Inspection leaves the drawing kept for the next frame alone.
    np.testing.assert_array_equal(
        scene.renderer.render(*scene._get_manager()._frame()).pixels(), old
    )
    assert calls == []
    assert scene.time == 0
    assert scene._get_manager().num_plays == 0
    np.testing.assert_array_equal(np.asarray(scene.get_image()), old)


def test_capture_during_construct_and_after_render(image_scene, monkeypatch):
    images = []

    def construct():
        square = Square(fill_opacity=1)
        image_scene.add(square)
        images.append(image_scene.get_image())
        image_scene.play(square.animate.shift(3 * RIGHT))
        clock = image_scene.time
        images.append(image_scene.get_image())
        assert image_scene.time == clock
        assert image_scene._get_manager().num_plays == 1

    monkeypatch.setattr(image_scene, "construct", construct)
    image_scene.render()
    assert not np.array_equal(images[0], images[1])
    np.testing.assert_array_equal(images[1], image_scene.get_image())


@pytest.mark.parametrize("scene_class", [Scene, ThreeDScene, ZoomedScene])
def test_cairo_snapshot_camera_and_nested_view_parity(scene_class):
    with tempconfig({"dry_run": True, "pixel_width": 128, "pixel_height": 128}):
        scene = scene_class()
        try:
            scene.setup()
            scene.add(Square(fill_opacity=1))
            if isinstance(scene, ZoomedScene):
                scene.activate_zooming(animate=False)
            scene.camera.frame.shift(RIGHT)
            image = scene.get_image()
            frame = scene.renderer.render(*scene._get_manager()._frame())
            np.testing.assert_array_equal(image, frame.pixels())
        finally:
            scene.renderer.close()


@pytest.mark.parametrize("image_scene", ["opengl"], indirect=True)
def test_opengl_snapshot_requires_owner_thread(image_scene):
    # Review of #5177: the renderer checks its own thread; the Manager reads no
    # private attribute of it.
    renderer = image_scene.renderer
    nodes, frame_config = image_scene._get_manager()._frame()
    renderer.render(nodes, frame_config)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(renderer.render, nodes, frame_config)
        with pytest.raises(RuntimeError, match="owning thread"):
            future.result()
        # Outside a scope, an image has a renderer of its own, on any thread.
        assert pool.submit(image_scene.get_image).result().size == (128, 128)


def test_images_of_a_scope_are_drawn_on_one_thread(image_scene: Scene) -> None:
    # The image renderer a scope keeps is used on the thread that made it.
    with image_scene._get_manager():
        image_scene.get_image()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(image_scene.get_image)
            with pytest.raises(RuntimeError, match="render thread"):
                future.result()
