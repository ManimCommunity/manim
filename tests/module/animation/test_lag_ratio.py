"""Only the animations that animate each submobject on its own have a lag_ratio."""

from __future__ import annotations

import pytest

from manim import (
    RIGHT,
    Add,
    AnimationGroup,
    ApplyWave,
    ChangeDecimalToValue,
    ChangeSpeed,
    Circle,
    Create,
    DecimalNumber,
    DrawBorderThenFill,
    FadeIn,
    FadeOut,
    Homotopy,
    Indicate,
    LaggedAnimation,
    LaggedStart,
    Line,
    MobjectAnimation,
    MoveAlongPath,
    PhaseFlow,
    Remove,
    Rotate,
    Rotating,
    ShowIncreasingSubsets,
    ShowPassingFlash,
    Smooth,
    SpiralIn,
    Square,
    Succession,
    Transform,
    Uncreate,
    UpdateFromFunc,
    VGroup,
    Wait,
    Wiggle,
    Write,
)


@pytest.fixture
def pair():
    return VGroup(Square(), Square())


@pytest.mark.parametrize(
    "make",
    [
        ApplyWave,
        Create,
        DrawBorderThenFill,
        FadeIn,
        FadeOut,
        Rotate,
        ShowPassingFlash,
        Wiggle,
        Write,
        lambda pair, **kwargs: Homotopy(lambda *p: p[:3], pair, **kwargs),
        lambda pair, **kwargs: Transform(pair, pair.copy(), **kwargs),
        lambda pair, **kwargs: pair.animate(**kwargs).shift(RIGHT).build(),
    ],
)
def test_submobjects_are_animated_one_after_another(pair, make):
    animation = make(pair, lag_ratio=1)
    assert [animation.get_sub_alpha(0.25, i, 2) for i in range(2)] == [0.5, 0]
    assert [animation.get_sub_alpha(0.75, i, 2) for i in range(2)] == [1, 0.5]


def test_animations_that_change_the_progress_of_submobjects(pair):
    uncreate = Uncreate(pair, lag_ratio=1)
    assert [uncreate.get_sub_alpha(0.25, i, 2) for i in range(2)] == [0.5, 1]
    indicate = Indicate(pair, lag_ratio=1)
    assert [indicate.get_sub_alpha(0.25, i, 2) for i in range(2)] == [1, 0]


@pytest.mark.parametrize("group", [AnimationGroup, LaggedStart, Succession])
def test_groups_have_a_lag_ratio(group):
    animation = group(Wait(1), Wait(1), lag_ratio=0.5)
    assert animation.lag_ratio == 0.5
    assert animation.run_time == 1.5


@pytest.mark.parametrize(
    "make",
    [
        MobjectAnimation,
        Rotating,
        ShowIncreasingSubsets,
        SpiralIn,
        lambda pair, **kwargs: Add(pair, scene=None, **kwargs),
        lambda pair, **kwargs: Remove(pair, scene=None, **kwargs),
        lambda pair, **kwargs: ChangeDecimalToValue(DecimalNumber(), 1, **kwargs),
        lambda pair, **kwargs: ChangeSpeed(FadeIn(pair), {0: 1}, False, **kwargs),
        lambda pair, **kwargs: MoveAlongPath(pair, Line(), **kwargs),
        lambda pair, **kwargs: PhaseFlow(lambda p: p, pair, **kwargs),
        lambda pair, **kwargs: Smooth(FadeIn(pair), **kwargs),
        lambda pair, **kwargs: UpdateFromFunc(pair, lambda m: m, **kwargs),
        lambda pair, **kwargs: Wait(**kwargs),
    ],
)
def test_other_animations_have_none(pair, make):
    assert not hasattr(make(pair), "lag_ratio")
    with pytest.raises(TypeError, match="lag_ratio"):
        make(pair, lag_ratio=0.5)


@pytest.mark.parametrize(
    ("base", "kwargs", "expected"),
    [
        (MobjectAnimation, {}, [0.25, 0.25]),
        (LaggedAnimation, {}, [0.25, 0.25]),
        (LaggedAnimation, {"lag_ratio": 1}, [0.5, 0]),
    ],
)
def test_custom_animations(base, kwargs, expected):
    class Progress(base):
        def interpolate_submobject(self, submobject, starting_submobject, alpha):
            submobject.progress = alpha

    group = VGroup(Square(), Circle())
    animation = Progress(group, **kwargs)
    animation.begin()
    animation.interpolate(0.25)
    assert [part.progress for part in group] == expected
