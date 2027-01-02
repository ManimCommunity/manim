from __future__ import annotations

import copy
import datetime
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import srt
from PIL import Image

from manim import RIGHT, Manager, Scene, Square, smooth, tempconfig
from manim._config.output import OutputFormat
from manim.animation.animation import Wait
from manim.renderer.protocol import RendererState
from manim.scene.scene import SceneInteractRerun
from manim.utils.exceptions import EndSceneEarlyException, RerunSceneException
from tests.helpers.audio import write_wav


def test_manager_attaches_to_existing_scene(dry_run):
    scene = Scene()

    manager = Manager(scene)

    assert manager.scene is scene
    assert scene.manager is manager


def test_manager_exposes_the_session_output_snapshot(config):
    config.dry_run = False
    config.format = "gif"
    config.preview = True
    scene = Scene()
    manager = Manager(scene)

    config.format = "none"
    config.preview = False
    config.dry_run = True

    assert manager.output_spec.format is OutputFormat.GIF
    assert manager.output_spec is scene._get_manager().file_writer.output_spec
    assert manager.session_spec.presentation.open_after_render is True
    assert manager.session_spec.dry_run is False


def test_manager_exposes_dry_run_session_intent(config):
    config.format = "gif"
    config.dry_run = True
    scene = Scene()
    manager = Manager(scene)

    config.dry_run = False

    assert manager.output_spec.format is OutputFormat.NONE
    assert manager.session_spec.dry_run is True


def test_post_render_preview_requires_an_artifact(dry_run):
    scene = Scene()

    with pytest.raises(ValueError, match="requires a media artifact"):
        Manager(scene).render(preview=True)


@pytest.mark.parametrize("output_format", ["mp4", "mov", "webm", "gif"])
def test_manager_rejects_explicit_video_for_scene_without_play_calls(
    config,
    output_format,
):
    config.format = output_format
    scene = Scene()
    manager = Manager(scene)
    manager._file_writer = Mock()

    with pytest.raises(
        RuntimeError,
        match=f"explicitly requested {output_format.upper()}",
    ):
        manager.post_construct()

    manager._file_writer.finish.assert_not_called()
    manager._file_writer.save_image.assert_not_called()


def test_manager_warns_when_automatic_video_falls_back_to_still(config):
    config.format = "auto"
    scene = Scene()
    manager = Manager(scene)
    manager._file_writer = Mock(final_file_path="scene.png")

    with patch("manim.manager.logger.warning") as warning:
        manager.post_construct()

    # The last frame is saved as a still instead.
    manager._file_writer.save_image.assert_called_once()
    warning.assert_called_once_with(
        f"{scene} has no play calls. Automatic video output has been saved as a "
        "PNG instead.",
    )


def test_manager_rejects_second_attachment(dry_run):
    scene = Scene()
    manager = Manager(scene)

    with pytest.raises(ValueError, match="already attached"):
        Manager(scene)

    assert scene.manager is manager


def test_deepcopy_leaves_clone_managerless(dry_run):
    scene = Scene()
    manager = Manager(scene)
    scene.queue = None

    clone = copy.deepcopy(scene)

    assert scene.manager is manager
    assert clone.manager is None


def test_scene_render_lazily_creates_manager(dry_run):
    lifecycle: list[str] = []

    class LifecycleScene(Scene):
        def setup(self):
            lifecycle.append("setup")

        def construct(self):
            lifecycle.append("construct")

        def tear_down(self):
            lifecycle.append("tear_down")

    scene = LifecycleScene()
    assert scene.manager is None

    assert scene.render() is False

    assert isinstance(scene.manager, Manager)
    assert lifecycle == ["setup", "construct", "tear_down"]


def test_cli_style_render_preserves_scene_render_override(dry_run):
    calls: list[bool] = []

    class RenderOverrideScene(Scene):
        def render(self, preview: bool = False) -> bool:
            calls.append(preview)
            return True

    scene = RenderOverrideScene()
    Manager(scene)

    assert scene.render(preview=True) is True
    assert calls == [True]


def test_manager_render_uses_scene_lifecycle(dry_run):
    lifecycle: list[str] = []

    class LifecycleScene(Scene):
        def setup(self):
            lifecycle.append("setup")

        def construct(self):
            lifecycle.append("construct")

        def tear_down(self):
            lifecycle.append("tear_down")

    scene = LifecycleScene()

    assert Manager(scene).render() is False

    assert lifecycle == ["setup", "construct", "tear_down"]


def test_manager_render_uses_lifecycle_hooks(dry_run):
    hooks: list[str] = []

    class HookManager(Manager[Scene]):
        def setup(self):
            hooks.append("setup")
            super().setup()

        def construct(self):
            hooks.append("construct")
            super().construct()

        def tear_down(self):
            hooks.append("tear_down")
            super().tear_down()

        def post_construct(self):
            hooks.append("post_construct")
            super().post_construct()

    assert HookManager(Scene()).render() is False

    assert hooks == ["setup", "construct", "tear_down", "post_construct"]


def test_manager_render_retires_rerun_without_finishing_scene(dry_run, monkeypatch):
    lifecycle: list[str] = []

    class RerunScene(Scene):
        def construct(self):
            raise RerunSceneException

        def tear_down(self):
            lifecycle.append("tear_down")

    scene = RerunScene()
    manager = Manager(scene)
    scene._get_manager().num_plays = 3
    finish = Mock()
    monkeypatch.setattr(manager, "post_construct", finish)

    assert manager.render() is True

    assert scene._get_manager().num_plays == 3
    assert scene.renderer.state is RendererState.CLOSED
    finish.assert_not_called()
    assert lifecycle == []


def test_manager_render_finalizes_after_early_scene_end(dry_run):
    lifecycle: list[str] = []

    class EarlyEndScene(Scene):
        def construct(self):
            raise EndSceneEarlyException

        def tear_down(self):
            lifecycle.append("tear_down")

    scene = EarlyEndScene()
    manager = Manager(scene)
    post_construct = manager.post_construct

    def finish():
        lifecycle.append("post_construct")
        post_construct()

    manager.post_construct = finish

    assert manager.render() is False

    assert lifecycle == ["tear_down", "post_construct"]


def test_scene_play_adds_subcaption_with_explicit_duration(dry_run, monkeypatch):
    scene = Scene()
    file_writer = scene._get_manager().file_writer
    scene._get_manager().time = 2.5
    renderer_play = Mock(
        side_effect=lambda *args, **kwargs: setattr(scene._get_manager(), "time", 4.5)
    )
    monkeypatch.setattr(scene._get_manager(), "_play", renderer_play)
    animation = Wait()

    scene.play(
        animation,
        run_time=2,
        subcaption="Hello",
        subcaption_duration=1.25,
        subcaption_offset=0.25,
    )

    assert file_writer.subcaptions == [
        srt.Subtitle(
            index=0,
            content="Hello",
            start=datetime.timedelta(seconds=2.75),
            end=datetime.timedelta(seconds=4.0),
        )
    ]


def test_scene_play_preserves_scene_add_subcaption_override(dry_run, monkeypatch):
    subcaptions: list[tuple[str, float, float]] = []

    class CustomSubcaptionScene(Scene):
        def add_subcaption(
            self, content: str, duration: float = 1, offset: float = 0
        ) -> None:
            subcaptions.append((content, duration, offset))

    scene = CustomSubcaptionScene()
    scene._get_manager().time = 2.5
    renderer_play = Mock(
        side_effect=lambda *args, **kwargs: setattr(scene._get_manager(), "time", 4.5)
    )
    monkeypatch.setattr(scene._get_manager(), "_play", renderer_play)

    scene.play(
        Wait(),
        subcaption="Hello",
        subcaption_duration=1.25,
        subcaption_offset=0.25,
    )

    assert subcaptions == [("Hello", 1.25, -1.75)]


def test_scene_play_uses_animation_duration_for_default_subcaption_after_skip(
    dry_run, monkeypatch
):
    scene = Scene()
    file_writer = scene._get_manager().file_writer
    scene._get_manager().time = 1.0
    scene._get_manager().skip_animations = True
    renderer_play = Mock(
        side_effect=lambda *args, **kwargs: setattr(scene._get_manager(), "time", 3.5)
    )
    monkeypatch.setattr(scene._get_manager(), "_play", renderer_play)

    scene.play(Wait(), subcaption="Hello")

    assert file_writer.subcaptions == [
        srt.Subtitle(
            index=0,
            content="Hello",
            start=datetime.timedelta(seconds=1.0),
            end=datetime.timedelta(seconds=3.5),
        )
    ]


def test_scene_play_queues_interactive_calls_without_attaching_manager(
    dry_run, monkeypatch
):
    scene = Scene(renderer="opengl")
    scene.interactive_mode = True
    renderer_play = Mock()
    monkeypatch.setattr(Manager, "play", renderer_play)
    worker_thread = threading.Thread(name="Worker")
    monkeypatch.setattr(threading, "current_thread", lambda: worker_thread)

    with tempconfig({}):
        scene.play(
            Wait(),
            run_time=2,
            subcaption="Hello",
            subcaption_duration=1.25,
            subcaption_offset=0.5,
        )

    assert scene.manager is None
    renderer_play.assert_not_called()
    queued_call = scene.queue.get_nowait()
    assert isinstance(queued_call, SceneInteractRerun)
    assert queued_call.sender == "play"
    assert queued_call.kwargs == {
        "run_time": 2,
        "subcaption": "Hello",
        "subcaption_duration": 1.25,
        "subcaption_offset": 0.5,
        "rate_func": smooth,
    }


@pytest.mark.parametrize("main_thread", [True, False])
def test_interactive_plays_go_to_the_main_thread_by_the_factory_capability(
    dry_run: None, monkeypatch: pytest.MonkeyPatch, main_thread: bool
) -> None:
    # Review of #5177: the guard compared backend.name with "opengl"; a factory of
    # another name whose renderer needs the main thread was not covered.
    from dataclasses import dataclass

    from manim.renderer.protocol import RendererCapabilities
    from tests.helpers.plain_renderer import Plain

    @dataclass(frozen=True)
    class NeedsMain(Plain):
        @property
        def name(self):
            return "opengl-hq"

        @property
        def capabilities(self):
            return RendererCapabilities(main_thread=main_thread)

    scene = Scene(renderer=NeedsMain())
    scene.interactive_mode = True
    played = Mock()
    monkeypatch.setattr(Manager, "play", played)
    worker_thread = threading.Thread(name="Worker")
    monkeypatch.setattr(threading, "current_thread", lambda: worker_thread)
    scene.play(Wait(), run_time=1)
    assert scene.queue.empty() is not main_thread
    assert played.called is not main_thread


def test_scene_next_section_records_metadata(dry_run):
    scene = Scene()
    scene.next_section("intro", "presentation.skip", skip_animations=True)

    section = scene.manager.file_writer.sections[-1]
    assert (section.name, section.type_, section.skip_animations) == (
        "intro",
        "presentation.skip",
        True,
    )


def test_scene_add_subcaption_records_placement(dry_run):
    scene = Scene()
    file_writer = scene._get_manager().file_writer
    scene._get_manager().time = 2.5

    scene.add_subcaption("Hello", duration=1.5, offset=0.25)

    assert isinstance(scene.manager, Manager)
    assert file_writer.subcaptions == [
        srt.Subtitle(
            index=0,
            content="Hello",
            start=datetime.timedelta(seconds=2.75),
            end=datetime.timedelta(seconds=4.25),
        )
    ]


def test_scene_add_sound_passes_placement_to_the_writer(dry_run, monkeypatch, tmp_path):
    bell = write_wav(tmp_path / "bell.wav", seconds=0.1)
    scene = Scene()
    file_writer = scene._get_manager().file_writer
    monkeypatch.setattr(file_writer, "add_sound", Mock())
    scene._get_manager().time = 2.5

    scene.add_sound(str(bell), time_offset=0.25, gain=-3, gain_to_background=-6)

    assert isinstance(scene.manager, Manager)
    [sound] = file_writer.add_sound.call_args.args
    assert (sound.file, sound.path, sound.start) == (str(bell), bell, 2.75)
    assert (sound.gain, sound.gain_to_background) == (-3, -6)

    # Sounds in skipped sections still reach the writer; assembly cuts them.
    file_writer.add_sound.reset_mock()
    scene.next_section("skipped", skip_animations=True)
    scene.add_sound(str(bell))
    [sound] = file_writer.add_sound.call_args.args
    assert (sound.start, sound.gain, sound.gain_to_background) == (2.5, None, None)


def test_a_missing_sound_file_fails_at_the_call_in_every_run(dry_run):
    # Earlier, an evaluation did not check sound files unless it captured a
    # timeline, so the same scene failed only when rendered.
    class Missing(Scene):
        def construct(self):
            self.add_sound("missing-file.wav")

    for run in ("render", "evaluate"):
        with pytest.raises(OSError, match="missing-file"):
            getattr(Manager(Missing()), run)()


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_last_frame_output_shows_the_final_state(tmp_path: Path, renderer: str) -> None:
    class Moves(Scene):
        def construct(self):
            square = Square(fill_opacity=1)
            self.add(square)
            self.play(square.animate.shift(3 * RIGHT), run_time=0.5)

    with tempconfig(
        {
            "renderer": renderer,
            "format": "png",
            "media_dir": str(tmp_path),
            "pixel_width": 64,
            "pixel_height": 36,
            "live_preview": False,
        }
    ):
        scene = Moves()
        with scene._get_manager() as manager:
            manager.render()
            expected = np.asarray(scene.get_image())
            saved = np.asarray(Image.open(manager.file_writer.image_file_path))
    np.testing.assert_array_equal(saved[..., :3], expected[..., :3])
