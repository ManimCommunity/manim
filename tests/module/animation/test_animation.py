from __future__ import annotations

import pytest

from manim import (
    Animation,
    AnimationGroup,
    FadeIn,
    MobjectAnimation,
    Scene,
    Square,
    Succession,
    Wait,
)


def test_animation_zero_total_run_time():
    test_scene = Scene()
    with pytest.raises(
        ValueError, match="The total run_time must be a positive number."
    ):
        test_scene.play(FadeIn(Square(), run_time=0))


def test_single_animation_zero_run_time_with_more_animations():
    test_scene = Scene()
    test_scene.play(FadeIn(Square(), run_time=0), FadeIn(Square(), run_time=1))


@pytest.mark.parametrize(
    "make",
    [
        lambda **kwargs: FadeIn(Square(), **kwargs),
        lambda **kwargs: AnimationGroup(FadeIn(Square()), **kwargs),
        lambda **kwargs: Succession(FadeIn(Square()), **kwargs),
        lambda **kwargs: Wait(**kwargs),
    ],
)
def test_animation_negative_run_time(make):
    name = type(make()).__name__
    with pytest.raises(
        ValueError, match=f"The run_time of {name} cannot be negative. .* was -1"
    ):
        make(run_time=-1)


def test_run_time_is_a_plain_attribute():
    animation = FadeIn(Square(), run_time=2)
    assert "run_time" not in vars(Animation)
    assert vars(animation)["run_time"] == 2
    animation.run_time = 3
    assert animation.run_time == 3


def test_play_rejects_a_negative_run_time():
    with pytest.raises(ValueError, match="must be a positive number"):
        Scene().play(FadeIn(Square()), run_time=-1)


def test_animation_run_time_shorter_than_frame_rate(manim_caplog, config):
    test_scene = Scene()
    test_scene.play(FadeIn(Square(), run_time=1 / (config.frame_rate + 1)))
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

    class Records(MobjectAnimation):
        def interpolate(self, alpha):
            alphas.append(alpha)

    Scene().play(Records(Square(), run_time=0), FadeIn(Square(), run_time=1))
    # It starts like every other animation, but every frame shows the end state.
    assert alphas[0] == 0
    assert alphas[1:] == [1] * (len(alphas) - 1)


def test_animation_is_shown_with_its_class_and_mobject():
    class DrawTheSquare(FadeIn):
        def __str__(self):
            return "Drawing the square"

    assert str(FadeIn(Square())) == repr(FadeIn(Square())) == "FadeIn(Square)"
    assert repr(DrawTheSquare(Square())) == "Drawing the square"


def test_name_is_not_an_argument():
    with pytest.raises(TypeError, match="name"):
        FadeIn(Square(), name="Showing the square")
