from __future__ import annotations

import numpy as np
import pytest

from manim import (
    Animation,
    Broadcast,
    Circle,
    FadeIn,
    Group,
    ImageMobject,
    Scene,
    Square,
)


def test_animation_zero_total_run_time():
    test_scene = Scene()
    with pytest.raises(
        ValueError, match="The total run_time must be a positive number."
    ):
        test_scene.play(FadeIn(None, run_time=0))


def test_single_animation_zero_run_time_with_more_animations():
    test_scene = Scene()
    test_scene.play(FadeIn(None, run_time=0), FadeIn(None, run_time=1))


def test_animation_negative_run_time():
    with pytest.raises(ValueError, match="The run_time of FadeIn cannot be negative."):
        FadeIn(None, run_time=-1)


def test_animation_run_time_shorter_than_frame_rate(manim_caplog, config):
    test_scene = Scene()
    test_scene.play(FadeIn(None, run_time=1 / (config.frame_rate + 1)))
    assert "too short for the current frame rate" in manim_caplog.text


@pytest.mark.parametrize("duration", [0, -1])
def test_wait_invalid_duration(duration):
    test_scene = Scene()
    with pytest.raises(ValueError, match="The duration must be a positive number."):
        test_scene.wait(duration)


@pytest.mark.parametrize("frozen_frame", [False, True])
def test_wait_duration_shorter_than_frame_rate(manim_caplog, frozen_frame):
    test_scene = Scene()
    test_scene.wait(1e-9, frozen_frame=frozen_frame)
    assert "too short for the current frame rate" in manim_caplog.text


@pytest.mark.parametrize("duration", [0, -1])
def test_pause_invalid_duration(duration):
    test_scene = Scene()
    with pytest.raises(ValueError, match="The duration must be a positive number."):
        test_scene.pause(duration)


@pytest.mark.parametrize("max_time", [0, -1])
def test_wait_until_invalid_max_time(max_time):
    test_scene = Scene()
    with pytest.raises(ValueError, match="The max_time must be a positive number."):
        test_scene.wait_until(lambda: True, max_time)


def test_an_animation_without_run_time_is_complete_during_the_play():
    alphas = []

    class Records(Animation):
        def interpolate(self, alpha):
            alphas.append(alpha)

    Scene().play(Records(Square(), run_time=0), FadeIn(Square(), run_time=1))
    # After begin() sets the start state, every frame shows the end state.
    assert alphas[0] == 0
    assert alphas[1:] == [1] * (len(alphas) - 1)


def test_broadcast_keeps_unfilled_shapes_unfilled_in_mixed_groups() -> None:
    image = ImageMobject(np.full((2, 2, 4), 255, np.uint8))
    group = Group(Square(), Circle(fill_opacity=1), image)
    anim = Broadcast(group, n_mobs=1)
    anim.begin()
    outline, filled, picture = anim.animations[0].mobject
    assert outline.get_fill_opacity() == 0
    assert outline.get_stroke_opacity() == 1
    assert filled.get_fill_opacity() == 1
    assert picture.pixel_array[..., 3].min() == 255
    anim.finish()
    assert outline.get_stroke_opacity() == 0
    assert filled.get_fill_opacity() == 0
    assert not picture.pixel_array[..., 3].any()
