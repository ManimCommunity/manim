"""Rate functions belong to the play, or to an animation around another one."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import manim
from manim import (
    RIGHT,
    AnimationGroup,
    ApplyRateFunction,
    Circle,
    Create,
    Dot,
    EaseInQuad,
    EaseOutBack,
    FadeIn,
    Flash,
    Indicate,
    LaggedStart,
    Linear,
    MobjectAnimation,
    NotQuiteThere,
    RunningStart,
    Scene,
    Smooth,
    Square,
    SquishRateFunc,
    Succession,
    ThereAndBack,
    ThereAndBackWithPause,
    VGroup,
    Wait,
    WiggleRateFunc,
    Write,
    linear,
    smooth,
    there_and_back,
    turn_animation_into_updater,
)
from manim.utils import rate_functions
from manim.utils.hashing import get_json

ALPHAS = np.linspace(0, 1, 21)
FACTORIES = {"not_quite_there", "squish_rate_func"}
RATE_FUNCTIONS = [
    name
    for name, function in inspect.getmembers(rate_functions, inspect.isfunction)
    if function.__module__ == rate_functions.__name__
    and name not in {"unit_interval", "zero"}
]


@pytest.fixture
def scene(dry_run):
    return Scene()


class Recording(MobjectAnimation):
    """Remembers its progress."""

    def __init__(self, mobject=None, **kwargs):
        super().__init__(mobject or Square(), **kwargs)
        self.alphas = []

    def interpolate(self, alpha):
        self.alphas.append(alpha)


def progress(make):
    """The progress of an animation inside of what ``make`` returns for it."""
    recording = Recording()
    animation = make(recording)
    animation.begin()
    recording.alphas.clear()
    for alpha in ALPHAS:
        animation.interpolate(alpha)
    return recording.alphas


def played(scene, make, **kwargs):
    """The progress of an animation for each frame, and at the end of the play."""
    recording = Recording(run_time=1)
    animation = make(recording)
    alphas = []
    scene.add_updater(lambda dt: alphas.append(recording.alphas[-1]))
    scene.play(animation, **kwargs)
    return alphas, recording.alphas[-1]


def class_for(name):
    if name == "wiggle":
        return WiggleRateFunc  # Wiggle is another animation
    return getattr(manim, "".join(part.capitalize() for part in name.split("_")))


# ApplyRateFunction and its variants


@pytest.mark.parametrize("name", RATE_FUNCTIONS)
def test_every_rate_function_has_an_animation(name):
    assert issubclass(class_for(name), ApplyRateFunction)


@pytest.mark.parametrize("name", sorted(set(RATE_FUNCTIONS) - FACTORIES))
def test_applies_the_rate_function(name):
    function = getattr(rate_functions, name)
    expected = [function(alpha) for alpha in ALPHAS]
    np.testing.assert_allclose(progress(class_for(name)), expected)


@pytest.mark.parametrize(
    ("make", "function"),
    [
        (lambda a: ApplyRateFunction(a, lambda t: t / 2), lambda t: t / 2),
        (lambda a: Smooth(a, inflection=5), lambda t: smooth(t, 5)),
        (
            lambda a: ThereAndBackWithPause(a, pause_ratio=0.5),
            lambda t: rate_functions.there_and_back_with_pause(t, 0.5),
        ),
        (
            lambda a: RunningStart(a, pull_factor=-1),
            lambda t: rate_functions.running_start(t, -1),
        ),
        (NotQuiteThere, rate_functions.not_quite_there()),
        (lambda a: NotQuiteThere(a, linear, proportion=0.5), lambda t: 0.5 * t),
        (
            lambda a: SquishRateFunc(a, linear, a=0.2, b=0.4),
            rate_functions.squish_rate_func(linear, 0.2, 0.4),
        ),
        (
            lambda a: ApplyRateFunction(EaseInQuad(a), lambda t: 1 - t),
            lambda t: (1 - t) ** 2,
        ),
    ],
)
def test_parameters_and_nesting(make, function):
    np.testing.assert_allclose(progress(make), [function(alpha) for alpha in ALPHAS])


def test_overshoot_is_not_cut_off():
    assert max(progress(EaseOutBack)) > 1
    assert min(progress(WiggleRateFunc)) < 0


def test_every_animation_has_its_own_cache_key():
    animation = Recording()
    animations = [
        class_for(name)(animation) for name in set(RATE_FUNCTIONS) - FACTORIES
    ]
    animations += [
        WiggleRateFunc(animation, wiggles=3),
        Smooth(animation, inflection=5),
    ]
    assert len({get_json(a) for a in animations}) == len(animations)


def test_apply_rate_function_plays_the_whole_animation(scene):
    dot, square = Dot(), Square()
    scene.add(dot)
    counts = []
    scene.add_updater(lambda dt: counts.append(len(scene.mobjects)))
    scene.play(Smooth(Flash(dot, scene=scene)))
    assert max(counts) == 2
    assert scene.mobjects == [dot]

    animation = Linear(square.animate(run_time=3).shift(RIGHT))
    assert animation.run_time == 3
    scene.add(square)
    scene.play(animation)
    np.testing.assert_allclose(square.get_center(), RIGHT, atol=1e-9)


def test_the_first_state_follows_the_rate_function(scene):
    first, second = Square(), Square()
    scene.add(first, second)
    widths = []
    scene.add_updater(lambda dt: widths.append(second.width))
    backwards = ApplyRateFunction(Create(second), lambda t: 1 - t)
    scene.play(AnimationGroup(Create(first), backwards, lag_ratio=1))
    assert widths[0] == pytest.approx(2)
    assert second.width == pytest.approx(0)


# Scene.play


def test_play_is_smooth_by_default(scene):
    alphas, last = played(scene, lambda a: a)
    times = np.arange(len(alphas)) / len(alphas)
    np.testing.assert_allclose(alphas, [smooth(t) for t in times])
    assert last == 1


def test_play_applies_its_rate_function_first(scene):
    alphas, last = played(scene, EaseInQuad, rate_func=there_and_back)
    times = np.arange(len(alphas)) / len(alphas)
    np.testing.assert_allclose(alphas, [there_and_back(t) ** 2 for t in times])
    assert last == 0


@pytest.mark.parametrize(
    "make",
    [lambda a: a, AnimationGroup, lambda a: LaggedStart(Wait(), a, lag_ratio=0.5)],
)
def test_a_play_that_goes_back_ends_at_the_start(scene, make):
    square = Square()
    scene.add(square)
    scene.play(make(square.animate.shift(RIGHT)), rate_func=there_and_back)
    np.testing.assert_allclose(square.get_center(), 0 * RIGHT, atol=1e-9)


def test_animations_in_a_play_with_different_run_times(scene):
    short, long = Recording(run_time=0.5), Recording(run_time=1)
    ends = []
    scene.add_updater(lambda dt: ends.append((short.alphas[-1], long.alphas[-1])))
    scene.play(short, long)
    # The rate function applies to the play as a whole.
    times = np.arange(len(ends)) / len(ends)
    expected = [(min(2 * smooth(t), 1), smooth(t)) for t in times]
    np.testing.assert_allclose(ends, expected)


def test_different_rate_functions_in_one_play(scene):
    there, back = Dot(), Dot()
    scene.add(there, back)
    scene.play(
        Linear(there.animate.shift(RIGHT)), ThereAndBack(back.animate.shift(RIGHT))
    )
    np.testing.assert_allclose(there.get_center(), RIGHT, atol=1e-9)
    np.testing.assert_allclose(back.get_center(), 0 * RIGHT, atol=1e-9)


def test_animations_in_a_succession_end_where_their_rate_function_ends(scene):
    square = Square()
    scene.add(square)
    scene.play(Succession(ThereAndBack(square.animate.shift(RIGHT)), Wait()))
    np.testing.assert_allclose(square.get_center(), 0 * RIGHT, atol=1e-9)


@pytest.mark.parametrize("group", [AnimationGroup, LaggedStart, lambda *a: a[-1]])
def test_groups_follow_an_overshoot_only_at_their_ends(group):
    first, last = Recording(), Recording()
    animation = group(first, last)
    animation.begin()
    for alpha in (0, 1, 1.1):
        animation.interpolate(alpha)
    assert last.alphas[-1] == pytest.approx(1.1)
    if group is LaggedStart:
        assert first.alphas[-1] == 1


def test_submobjects_stay_within_their_time():
    animation = Create(VGroup(Square(), Square()), lag_ratio=1)
    alphas = [
        [animation.get_sub_alpha(alpha, i, 2) for i in range(2)]
        for alpha in (-0.1, 0, 0.25, 0.5, 0.75, 1, 1.1)
    ]
    assert alphas == [[-0.1, 0], [0, 0], [0.5, 0], [1, 0], [1, 0.5], [1, 1], [1, 1.1]]


def test_indicate_always_goes_back(scene):
    square = Square()
    widths = []
    scene.add_updater(lambda dt: widths.append(square.width))
    scene.add(square)
    scene.play(Indicate(square, scale_factor=2))
    assert max(widths) == pytest.approx(4, abs=0.1)
    assert square.width == pytest.approx(2)


# Without a play


def test_updaters_made_from_animations_have_a_rate_function():
    for kwargs, expected in ({}, smooth(0.25)), ({"rate_func": linear}, 0.25):
        recording = Recording()
        square = turn_animation_into_updater(recording, **kwargs)
        square.update(0.25)
        square.update(0)
        assert recording.alphas[-1] == pytest.approx(expected)


# The old ways


@pytest.mark.parametrize("animation", [FadeIn, Write, Indicate, AnimationGroup, Linear])
def test_rate_func_is_not_an_argument_of_animations(animation):
    argument = Circle() if animation in {FadeIn, Write, Indicate} else Recording()
    with pytest.raises(TypeError, match="rate_func"):
        animation(argument, rate_func=linear)


def test_rate_func_is_not_an_argument_of_animate():
    with pytest.raises(TypeError, match="rate_func"):
        Square().animate(rate_func=linear).shift(RIGHT).build()
