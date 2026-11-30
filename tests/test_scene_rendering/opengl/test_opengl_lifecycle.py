"""OpenGL resources open on demand, close after use, and support fresh snapshots."""

import dataclasses
from unittest.mock import Mock

import moderngl
import numpy as np
import pytest

from manim import BLUE, RED, ImageMobject, Scene, Square, tempconfig
from manim.renderer.opengl.shader import shader_program_cache
from manim.renderer.protocol import RendererState


@pytest.fixture
def scene_factory(using_temp_opengl_config):
    scenes = []
    with tempconfig(
        {"format": "none", "live_preview": False, "pixel_width": 64, "pixel_height": 32}
    ):

        def create():
            scene = Scene()
            scenes.append(scene)
            return scene

        try:
            yield create
        finally:
            for scene in reversed(scenes):
                scene.renderer.close()


def test_scene_construction_and_cold_close_open_nothing(scene_factory, monkeypatch):
    from manim.renderer.opengl import window as window_module

    create_context = Mock(side_effect=AssertionError("unexpected context"))
    create_window = Mock(side_effect=AssertionError("unexpected window"))
    monkeypatch.setattr(moderngl, "create_context", create_context)
    monkeypatch.setattr(window_module, "Window", create_window)
    with tempconfig({"live_preview": True}):
        scene = scene_factory()
    assert scene.renderer._context is None
    assert scene.renderer.window is None
    assert scene.manager is None
    scene.renderer.close()
    scene.renderer.close()
    with pytest.raises(RuntimeError, match="closed"):
        scene.renderer.open()
    create_context.assert_not_called()
    create_window.assert_not_called()


def test_render_opens_before_setup_and_close_retires_real_objects(
    scene_factory, monkeypatch
):
    scene = scene_factory()
    renderer = scene.renderer
    # The image's texture is a resource of the renderer.
    scene.add(Square(fill_opacity=1), ImageMobject(np.full((4, 4, 4), 255, np.uint8)))

    def setup():
        # The window is shown before setup(); offscreen, the context comes with
        # the first frame.
        assert scene.manager._file_writer is not None

    monkeypatch.setattr(scene, "setup", setup)
    with scene._get_manager() as manager:
        scene.render()
        renderer.render(*scene._get_manager()._frame())
        context = renderer.context
        frame = renderer.frame_buffer_object
        textures = renderer._snapshot_drawing._textures
        program = context.program(
            vertex_shader="#version 330\nvoid main(){gl_Position=vec4(0);}",
            fragment_shader="#version 330\nout vec4 color;void main(){color=vec4(1);}",
        )
        owned_key = (id(context), "lifecycle-owned")
        monkeypatch.setitem(shader_program_cache, owned_key, program)
        unrelated = Mock(ctx=object())
        unrelated_key = (id(unrelated.ctx), "lifecycle-unrelated")
        monkeypatch.setitem(shader_program_cache, unrelated_key, unrelated)
        resources = [
            context,
            frame,
            *frame.color_attachments,
            frame.depth_attachment,
            program,
            renderer._snapshot_drawing._gradients.texture,
            *(texture for _, texture in textures._current.values()),
        ]
        assert textures._current
    assert all(
        isinstance(resource.mglo, moderngl.InvalidObject) for resource in resources
    )
    assert owned_key not in shader_program_cache
    assert unrelated_key in shader_program_cache
    unrelated.release.assert_not_called()
    assert renderer._context is None
    assert not textures._current
    with pytest.raises(RuntimeError, match="closed"):
        renderer.open()


def test_cold_snapshot_never_opens_preview_and_restores_previous_host(
    scene_factory, monkeypatch
):
    from manim.renderer.opengl import window as window_module

    first = scene_factory()
    first.add(Square(fill_color=RED, fill_opacity=1))
    first.renderer.render(*first._get_manager()._frame())
    target = first.renderer.frame_buffer_object
    before = target.read(components=4)
    with tempconfig({"live_preview": True}):
        second = scene_factory()
    second.add(Square(fill_color=BLUE, fill_opacity=1))
    second.renderer.close()
    window = Mock(side_effect=AssertionError("inspection opened a preview"))
    monkeypatch.setattr(window_module, "Window", window)
    pixels = np.asarray(second.get_image())
    assert pixels.shape == (32, 64, 4)
    assert second.renderer._context is None
    assert second.renderer.state is RendererState.CLOSED
    assert second.renderer.window is None
    assert second.manager._file_writer is None
    window.assert_not_called()
    # Read directly, without renderer access that could hide a missing restore.
    assert target.read(components=4) == before


def test_resized_camera_views_do_not_pile_up_release_callbacks() -> None:
    # Review of #5174: each new view target (a view or a fill buffer of a new size)
    # added a release callback to the renderer, which kept the replaced targets
    # alive until the renderer closed.
    from manim import ZoomedScene

    with tempconfig(
        {"renderer": "opengl", "dry_run": True, "pixel_width": 320, "pixel_height": 180}
    ):
        scene = ZoomedScene()
        scene.setup()
        scene.add(Square(fill_opacity=1, color=BLUE))
        scene.activate_zooming(animate=False)
        renderer = scene.renderer
        try:
            renderer.render(*scene._get_manager()._frame())
            callbacks = len(renderer._resources._exit_callbacks)
            manager = scene._get_manager()
            for step in range(10):
                scene.zoomed_display.stretch_to_fit_width(2 + 0.3 * step)
                nodes, frame_config = manager._frame()
                # Frames of other sizes too: the frame's own buffer is replaced.
                frame_config = dataclasses.replace(
                    frame_config,
                    pixel_width=320 + 16 * step,
                    pixel_height=180 + 9 * step,
                )
                renderer.render(nodes, frame_config)
            assert len(renderer._resources._exit_callbacks) == callbacks
            assert len(renderer._camera_view_targets) == 1
        finally:
            renderer.close()
