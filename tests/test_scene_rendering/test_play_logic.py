from __future__ import annotations

import sys
from unittest.mock import Mock

import pytest

from manim import (
    Dot,
    Mobject,
    Scene,
    ValueTracker,
    Wait,
    np,
)
from manim._run.loop import _RunLoop

from .simple_scenes import (
    SceneForFrozenFrameTests,
    SceneWithMultipleCalls,
    SceneWithNonStaticWait,
    SceneWithSceneUpdater,
    SceneWithStaticWait,
    SquareToCircle,
)


def last_play(scene):
    return scene._get_manager()._loop.record.entries[-1]


@pytest.mark.parametrize("frame_rate", argvalues=[15, 30, 60])
def test_t_values(
    monkeypatch, config, using_temp_config, disabling_caching, frame_rate
):
    """Test that the framerate corresponds to the number of t values generated"""
    config.frame_rate = frame_rate
    scene = SquareToCircle()
    update = Mock()
    monkeypatch.setattr(_RunLoop, "_update", update)
    scene.render()
    assert update.call_count == config["frame_rate"]
    np.testing.assert_allclose(
        ([call.args[1] for call in update.call_args_list]),
        np.arange(0, 1, 1 / config["frame_rate"]),
    )


@pytest.mark.skipif(
    sys.version_info < (3, 8),
    reason="Mock object has a different implementation in python 3.7, which makes it broken with this logic.",
)
def test_t_values_with_skip_animations(
    monkeypatch, config, using_temp_config, disabling_caching
):
    """Skipped plays without updaters go to their end in one step."""
    scene = SquareToCircle()
    update = Mock()
    monkeypatch.setattr(_RunLoop, "_update", update)
    scene.skip_animations = True
    scene.render()
    assert update.call_count == 1


def test_static_wait_detection(using_temp_config, disabling_caching):
    """Test if a static wait (wait that freeze the frame) is correctly detected"""
    scene = SceneWithStaticWait()
    scene.render()
    assert last_play(scene)["frozen"]


def test_non_static_wait_detection(using_temp_config, disabling_caching):
    scene = SceneWithNonStaticWait()
    scene.render()
    assert not last_play(scene)["frozen"]
    scene = SceneWithSceneUpdater()
    scene.render()
    assert not last_play(scene)["frozen"]


def test_wait_with_stop_condition(using_temp_config, disabling_caching):
    class TestScene(Scene):
        def construct(self):
            self.wait_until(lambda: self.time >= 1)
            assert self.time >= 1
            d = Dot()
            d.add_updater(lambda mobj, dt: self.add(Mobject()))
            self.add(d)
            self.play(Wait(run_time=5, stop_condition=lambda: len(self.mobjects) > 5))
            assert len(self.mobjects) > 5
            assert self.time < 2

    scene = TestScene()
    scene.render()


def test_frozen_frame(using_temp_config, disabling_caching):
    scene = SceneForFrozenFrameTests()
    scene.render()
    assert scene.mobject_update_count == 0
    assert scene.scene_update_count == 0


def test_t_values_with_cached_data(config, using_temp_config, monkeypatch):
    """Test the proper generation and use of the t values when an animation is cached."""
    scene = SceneWithMultipleCalls()
    writer = scene._get_manager().file_writer
    # Simulate cache hits without assembling nonexistent cached segments.
    monkeypatch.setattr(writer, "is_already_cached", Mock(return_value=True))
    monkeypatch.setattr(writer, "finish", Mock())
    update = Mock()
    monkeypatch.setattr(_RunLoop, "_update", update)

    scene.render()
    # Ten cached plays without updaters, one step each.
    assert update.call_count == 10


@pytest.mark.parametrize(
    "still_config",
    [{"save_last_frame": True}, {"format": "png"}],
)
def test_t_values_save_last_frame(monkeypatch, config, using_temp_config, still_config):
    """Still output takes one step per play without updaters, and draws once."""
    config.update(still_config)
    scene = SquareToCircle()
    update = Mock()
    monkeypatch.setattr(_RunLoop, "_update", update)
    scene.render()
    assert update.call_count == 1


def test_png_sequence_evaluates_every_frame(monkeypatch, config, using_temp_config):
    config.format = "png-sequence"
    scene = SquareToCircle()
    update = Mock()
    monkeypatch.setattr(_RunLoop, "_update", update)

    scene.render()

    assert update.call_count == config.frame_rate
    assert scene._get_manager().file_writer.frame_count == config.frame_rate
    assert scene._get_manager().file_writer.final_file_path.is_dir()
    assert (scene._get_manager().file_writer.final_file_path / "0000.png").is_file()


def test_animate_with_changed_custom_attribute(using_temp_config):
    """Test that animating the change of a custom attribute
    using the animate syntax works correctly.
    """

    class CustomAnimateScene(Scene):
        def construct(self):
            vt = ValueTracker(0)
            vt.custom_attribute = "hello"
            self.play(vt.animate.set_value(42).set(custom_attribute="world"))
            assert vt.get_value() == 42
            assert vt.custom_attribute == "world"

    CustomAnimateScene().render()
