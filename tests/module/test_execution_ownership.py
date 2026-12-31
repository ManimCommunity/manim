"""Manager controls playback and advances animation time independently of drawing."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from manim import MobjectAnimation, Scene, Square, Wait, linear, tempconfig


@pytest.fixture
def scene():
    # Playback and the clock live in Manager; the trace tests cover both backends.
    with tempconfig(
        {
            "renderer": "cairo",
            "format": "none",
            "live_preview": False,
            "pixel_width": 32,
            "pixel_height": 16,
            "frame_rate": 4,
            "disable_caching": True,
            "progress_bar": "none",
        }
    ):
        scene = Scene()
        try:
            yield scene
        finally:
            scene._get_manager().close()


def test_the_clock_belongs_to_the_manager(scene: Scene) -> None:
    manager = scene._get_manager()
    manager.time = 2
    assert scene.time == 2
    assert not hasattr(scene.renderer, "time")
    assert not hasattr(scene.renderer, "num_plays")


def test_scenes_created_with_skip_animations_leave_plays_out(tmp_path: Path) -> None:
    with tempconfig({"format": "none", "media_dir": str(tmp_path)}):
        scene = Scene(skip_animations=True)
        scene.play(Wait(0.5, frozen_frame=False))
        assert scene._get_manager().animations_hashes == [None]


def test_shared_play_compiles_once(scene, monkeypatch):
    compile_data = Mock(wraps=scene.compile_animation_data)
    compile_animations = Mock(wraps=scene.compile_animations)
    monkeypatch.setattr(scene, "compile_animation_data", compile_data)
    monkeypatch.setattr(scene, "compile_animations", compile_animations)
    scene.play(Wait(1, frozen_frame=False))
    assert compile_data.call_count == compile_animations.call_count == 1


def test_raw_backend_drawing_does_not_advance_clock_or_write(scene, monkeypatch):
    scene.add(Square())
    manager = scene._get_manager()
    manager.time = 2
    write = Mock(side_effect=AssertionError("drawing delivered output"))
    monkeypatch.setattr(manager.file_writer, "write_frame", write)
    scene.renderer.render(*manager._frame())
    assert manager.time == 2
    write.assert_not_called()


def test_cached_play_goes_to_its_last_frame(scene, monkeypatch):
    """A cached play without updaters is not drawn and takes one step, at the time
    of its last frame, as in a rendered play.
    """
    manager = scene._get_manager()
    manager.time = 2
    observed = []

    class Probe(MobjectAnimation):
        def begin(self):
            observed.append(("begin", scene.time))
            super().begin()

        def interpolate_mobject(self, alpha):
            observed.append(("interpolate", scene.time, float(alpha)))

        def finish(self):
            observed.append(("finish", scene.time))
            super().finish()

    monkeypatch.setattr(
        "manim._run.cache.get_hash_from_play_call", lambda *a, **k: "hit"
    )
    monkeypatch.setattr(manager.file_writer, "is_already_cached", lambda _: True)
    with tempconfig({"disable_caching": False}):
        scene.play(Probe(Square(), run_time=0.3), rate_func=linear)
    # 0.3 s at 4 fps is two frames, so the play takes 0.5 s, as a render would.
    assert observed == [
        ("begin", 2),
        ("interpolate", 2, 0.0),
        ("interpolate", 2.25, pytest.approx(0.25 / 0.3)),
        ("interpolate", 2.5, 1.0),
        ("finish", 2.5),
    ]
    assert manager.time == 2.5


def test_changed_rate_is_rejected_before_execution(scene):
    with tempconfig({"frame_rate": 8}):
        with pytest.raises(ValueError, match="frame_rate changed"):
            scene.wait(1, frozen_frame=False)
        with pytest.raises(ValueError, match="frame_rate changed"):
            scene.render()
    assert scene.time == 0
    assert scene.manager._file_writer is None


def test_skipped_stop_wait_is_stepped_like_a_rendered_one(scene):
    """A skipped stop condition must observe per-frame times, not jump to the end."""
    manager = scene._get_manager()
    manager.time = 2
    scene.skip_animations = True
    stops = []

    def stop():
        stops.append(scene.time)
        return scene.time >= 3

    scene.wait(1, stop_condition=stop)
    assert stops == [2.25, 2.5, 2.75, 3]
    assert scene.time == 3


def test_the_clock_runs_at_the_frame_rate_from_the_start(scene):
    # The state used to have no frame rate until a Manager took it over, so
    # time ignored frames before then; it now starts with the configured rate.
    manager = scene._get_manager()
    state = manager._execution
    assert state.frame_rate == 4
    state.frame = 2
    assert manager.time == scene.time == 0.5
