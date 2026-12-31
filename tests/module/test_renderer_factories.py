"""Scenes select renderers with factories; any factory written against the renderer
interface works with the Manager, the play cache, images and evaluation.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from manim import Manager, Scene, Square, tempconfig
from manim._config.utils import ManimConfig
from manim.renderer.backends import Cairo, OpenGL, backend, close_image_renderers
from manim.renderer.cairo import CairoRenderer
from manim.renderer.protocol import Renderer, RendererFactory, RendererState
from tests.helpers.plain_renderer import Plain, PlainRenderer


class _Moves(Scene):
    def construct(self):
        square = Square(fill_opacity=1)
        self.add(square)
        self.play(square.animate.shift([1, 0, 0]), run_time=0.5)


def _settings(tmp_path, **more):
    # The configured renderer is another one: the factory decides.
    return tempconfig(
        {
            "renderer": "opengl",
            "format": "mp4",
            "frame_rate": 4,
            "pixel_width": 32,
            "pixel_height": 18,
            "media_dir": str(tmp_path),
            "progress_bar": "none",
            "live_preview": False,
            **more,
        }
    )


def test_the_built_in_factories_are_renderer_factories() -> None:
    for factory in (Cairo(), OpenGL(), Plain()):
        assert isinstance(factory, RendererFactory)
    assert isinstance(PlainRenderer(1), Renderer)


def test_names_select_the_built_in_factories(config: ManimConfig) -> None:
    config.enable_wireframe = True
    assert backend("cairo", config) == Cairo()
    assert backend("OpenGL", config) == OpenGL(wireframe=True)
    config.renderer = "cairo"
    assert backend(None, config) == Cairo()
    factory = Plain(shade=3)
    assert backend(factory, config) is factory


def test_a_renderer_instance_is_rejected_with_the_factory_to_use(dry_run: None) -> None:
    with pytest.raises(TypeError, match="renderer factory"):
        Scene(renderer=CairoRenderer())


def test_scenes_of_one_factory_do_not_share_a_renderer(dry_run: None) -> None:
    factory = Plain()
    first, second = Scene(renderer=factory), Scene(renderer=factory)
    assert first.renderer is not second.renderer
    assert first.backend is second.backend is factory


def test_a_cached_render_with_a_plain_renderer(tmp_path: Path) -> None:
    def render(factory):
        scene = _Moves(renderer=factory)
        writer = scene._get_manager().file_writer
        hits = []
        lookup = writer.is_already_cached
        writer.is_already_cached = lambda key: hits.append(lookup(key)) or hits[-1]
        scene.render()
        return scene, hits

    with _settings(tmp_path, disable_caching=False):
        scene, hits = render(Plain())
        assert hits == [False]
        assert scene._get_manager().file_writer.final_file_path.is_file()
        assert scene.renderer.drawn
        _, hits = render(Plain())
        assert hits == [True]
        # Another option value changes the pixels, so the segment is not reused.
        _, hits = render(Plain(shade=128))
        assert hits == [False]


def test_images_and_evaluation_with_a_plain_renderer(tmp_path: Path) -> None:
    with _settings(tmp_path):
        scene = Scene(renderer=Plain(shade=200))
        scene.add(Square(fill_opacity=1))
        image = np.asarray(scene.get_image())
        assert image.shape == (18, 32, 4)
        assert image[9, 16, 0] == 200
        # The image renderer is another renderer, closed after the image.
        assert not scene.renderer.drawn

        frames = []
        evaluated = _Moves(renderer=Plain(shade=200))
        Manager(evaluated).evaluate(frame_times=[0.25], on_frame=frames.append)
        assert [frame.frame_index for frame in frames] == [1]
        assert frames[0].image.size == (32, 18)


def test_a_failed_render_closes_the_plain_renderer(tmp_path: Path) -> None:
    class Fails(Scene):
        def construct(self):
            self.add(Square())
            square = Square()
            self.add(square)
            self.play(square.animate.shift([1, 0, 0]), run_time=0.5)
            raise ValueError("construct failed")

    with _settings(tmp_path):
        scene = Fails(renderer=Plain())
        with pytest.raises(ValueError, match="construct failed"):
            scene.render()
    assert scene.renderer.state is RendererState.CLOSED


def test_images_in_a_managed_scope_share_one_renderer_closed_with_the_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = []
    factory = Plain()
    create = Plain.create

    def counting(self, preview=None):
        renderer = create(self, preview)
        created.append(renderer)
        return renderer

    monkeypatch.setattr(Plain, "create", counting)
    with _settings(tmp_path):
        scene = Scene(renderer=factory)
        scene_renderer = created.pop()
        with scene._get_manager():
            scene.get_image()
            scene.get_image()
            assert len(created) == 1
            assert created[0].state is RendererState.OPEN
        assert created[0].state is RendererState.CLOSED
        # Outside a scope, the image renderer kept for the factory draws, until
        # close_image_renderers().
        scene.get_image()
        scene.get_image()
        Square().get_image(renderer=factory)
        assert len(created) == 2
        assert created[1].state is RendererState.OPEN
        close_image_renderers()
        assert created[1].state is RendererState.CLOSED
    assert scene_renderer.state is RendererState.CLOSED


def test_images_outside_a_scope_reuse_one_renderer_per_factory(tmp_path: Path) -> None:
    # Review of #5177: each image outside a scope created and closed a renderer
    # (for OpenGL, a context and all its shaders).
    created = []

    class Counted(Plain):
        def create(self, preview=None):
            renderer = super().create(preview)
            created.append(renderer)
            return renderer

    with _settings(tmp_path):
        try:
            for _ in range(5):
                Square().get_image(renderer=Counted(shade=10))
            Square().get_image(renderer=Counted(shade=20))
            assert len(created) == 2
            assert all(r.state is RendererState.OPEN for r in created)
        finally:
            close_image_renderers()
    assert all(r.state is RendererState.CLOSED for r in created)


def test_a_renderer_that_fails_an_image_is_closed_and_not_kept(tmp_path: Path) -> None:
    from manim.renderer import backends

    class Failing(Plain):
        def create(self, preview=None):
            renderer = super().create(preview)
            renderer.render = Mock(side_effect=RuntimeError("image failed"))
            return renderer

    with _settings(tmp_path), pytest.raises(RuntimeError, match="image failed"):
        Square().get_image(renderer=Failing())
    assert not any(isinstance(k[0], Failing) for k in backends._IMAGE_RENDERERS)


def test_a_failing_image_renderer_does_not_close_the_scene_renderer(
    tmp_path: Path,
) -> None:
    with _settings(tmp_path):
        scene = Scene(renderer=Plain())
        failing = Mock(spec=PlainRenderer)
        failing.render.side_effect = RuntimeError("image failed")
        with scene._get_manager() as manager:
            manager._image_renderer = failing
            manager._image_thread = None
            with pytest.raises(RuntimeError, match="image failed"):
                scene.get_image()
            failing.close.assert_called_once_with()
            assert manager._image_renderer is None
            assert scene.renderer.state is RendererState.UNOPENED
            # The next image gets a renderer of its own.
            assert scene.get_image().size == (32, 18)


def test_a_promised_preview_without_a_handle_is_reported_by_name(
    tmp_path: Path,
) -> None:
    from manim.renderer.protocol import RendererCapabilities

    class Promises(Plain):
        @property
        def capabilities(self):
            return RendererCapabilities(live_preview=True)

        def create(self, preview=None):
            return PlainRenderer(self.shade)

    with _settings(tmp_path, format="none", live_preview=True):
        scene = Scene(renderer=Promises())
        with pytest.raises(RuntimeError, match="PlainRenderer promised a live"):
            scene._get_manager().preview


def test_a_renderer_is_a_preview_renderer_by_the_protocol_only(tmp_path: Path) -> None:
    # Review of #5177: the Manager found the preview by getattr(renderer, "preview"),
    # so an unrelated attribute of that name was taken for a preview handle.
    from manim.renderer.protocol import RendererCapabilities

    class Thumbnailing(PlainRenderer):
        def preview(self):
            return "a thumbnail"

    class Promises(Plain):
        @property
        def capabilities(self):
            return RendererCapabilities(live_preview=True)

        def create(self, preview=None):
            return Thumbnailing(self.shade)

    with _settings(tmp_path, format="none", live_preview=True):
        scene = Scene(renderer=Promises())
        with pytest.raises(TypeError, match="not a Preview handle"):
            scene._get_manager().preview


@pytest.mark.parametrize("renderer", [None, "cairo", Plain(shade=200)])
def test_mobject_get_image_takes_a_renderer(
    renderer: str | RendererFactory | None,
) -> None:
    with tempconfig({"pixel_width": 64, "pixel_height": 36, "frame_rate": 15}):
        image = Square().get_image(renderer=renderer)
    assert image.size == (64, 36)
    if isinstance(renderer, Plain):
        assert (200, 200, 200, 255) in set(image.getdata())


def test_the_opengl_factory_keeps_the_window_settings_it_was_selected_with() -> None:
    # Review of #5177: OpenGL.create() read the window settings from the
    # configuration when the renderer was created, not when it was selected.
    from manim.renderer.protocol import PreviewRequest

    with tempconfig({"window_size": (300, 200), "window_monitor": 0}):
        from manim import config as manim_config

        factory = backend("opengl", manim_config)
        default = OpenGL()
    with tempconfig({"window_size": (640, 360)}):
        renderer = factory.create(PreviewRequest(input=Mock(), view=Mock()))
        try:
            assert renderer.preview.settings.size == (300, 200)
        finally:
            renderer.close()
    assert factory.window.size == (300, 200)
    assert default.window.size == (300, 200)
    assert factory == OpenGL(window=factory.window)
