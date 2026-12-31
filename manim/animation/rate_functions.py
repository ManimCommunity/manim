"""Animations that play another animation with a rate function.

There is one for each of the :mod:`~.utils.rate_functions`, with the same name in camel case:
:class:`EaseOutBounce` applies :func:`~.rate_functions.ease_out_bounce`. Only
:func:`~.rate_functions.wiggle` belongs to :class:`WiggleRateFunc`, because
:class:`~.Wiggle` is another animation. They give the animations of one play different
rate functions, and can be nested.

.. note::

    The ``rate_func`` of :meth:`.Scene.play` is applied first, and it is
    :func:`~.rate_functions.smooth` by default. Pass ``rate_func=linear`` to see only the
    rate functions of the animations.

Examples
--------

.. manim:: RateFunctionAnimations

    class RateFunctionAnimations(Scene):
        def construct(self):
            dots = VGroup(*[Dot(color=c) for c in (RED, GREEN, BLUE)])
            dots.arrange(DOWN, buff=1).shift(3 * LEFT)
            self.add(dots)
            self.play(
                Linear(dots[0].animate.shift(6 * RIGHT)),
                EaseOutBounce(dots[1].animate.shift(6 * RIGHT)),
                ThereAndBack(dots[2].animate.shift(6 * RIGHT)),
                run_time=3,
                rate_func=linear,
            )
"""

from __future__ import annotations

__all__ = [
    "ApplyRateFunction",
    "Linear",
    "Smooth",
    "Smoothstep",
    "Smootherstep",
    "Smoothererstep",
    "RushInto",
    "RushFrom",
    "SlowInto",
    "DoubleSmooth",
    "ThereAndBack",
    "ThereAndBackWithPause",
    "RunningStart",
    "NotQuiteThere",
    "WiggleRateFunc",
    "SquishRateFunc",
    "Lingering",
    "ExponentialDecay",
    "EaseInSine",
    "EaseOutSine",
    "EaseInOutSine",
    "EaseInQuad",
    "EaseOutQuad",
    "EaseInOutQuad",
    "EaseInCubic",
    "EaseOutCubic",
    "EaseInOutCubic",
    "EaseInQuart",
    "EaseOutQuart",
    "EaseInOutQuart",
    "EaseInQuint",
    "EaseOutQuint",
    "EaseInOutQuint",
    "EaseInExpo",
    "EaseOutExpo",
    "EaseInOutExpo",
    "EaseInCirc",
    "EaseOutCirc",
    "EaseInOutCirc",
    "EaseInBack",
    "EaseOutBack",
    "EaseInOutBack",
    "EaseInElastic",
    "EaseOutElastic",
    "EaseInOutElastic",
    "EaseInBounce",
    "EaseOutBounce",
    "EaseInOutBounce",
]

from collections.abc import Callable
from typing import TYPE_CHECKING

from manim.animation.animation import Animation, prepare_animation
from manim.utils.rate_functions import (
    RateFunction,
    double_smooth,
    ease_in_back,
    ease_in_bounce,
    ease_in_circ,
    ease_in_cubic,
    ease_in_elastic,
    ease_in_expo,
    ease_in_out_back,
    ease_in_out_bounce,
    ease_in_out_circ,
    ease_in_out_cubic,
    ease_in_out_elastic,
    ease_in_out_expo,
    ease_in_out_quad,
    ease_in_out_quart,
    ease_in_out_quint,
    ease_in_out_sine,
    ease_in_quad,
    ease_in_quart,
    ease_in_quint,
    ease_in_sine,
    ease_out_back,
    ease_out_bounce,
    ease_out_circ,
    ease_out_cubic,
    ease_out_elastic,
    ease_out_expo,
    ease_out_quad,
    ease_out_quart,
    ease_out_quint,
    ease_out_sine,
    exponential_decay,
    linear,
    lingering,
    not_quite_there,
    running_start,
    rush_from,
    rush_into,
    slow_into,
    smooth,
    smoothererstep,
    smootherstep,
    smoothstep,
    squish_rate_func,
    there_and_back,
    there_and_back_with_pause,
    wiggle,
)

if TYPE_CHECKING:
    from manim.mobject.mobject import _AnimationBuilder
    from manim.scene.scene import Scene


class ApplyRateFunction(Animation):
    """Plays an animation with a rate function.

    It takes as long as the given animation.

    Parameters
    ----------
    animation
        The animation to play.
    rate_function
        The function that is applied to the progress of ``animation``, on top of the
        ``rate_func`` of :meth:`.Scene.play`.

    Examples
    --------
    .. manim:: ApplyRateFunctionExample

        class ApplyRateFunctionExample(Scene):
            def construct(self):
                first, second = Square().shift(3 * LEFT), Square().shift(3 * RIGHT)
                self.add(first, second)
                self.play(
                    first.animate.rotate(PI / 2),
                    ApplyRateFunction(
                        second.animate.rotate(PI / 2), lambda t: round(4 * t) / 4
                    ),
                    run_time=3,
                    rate_func=linear,
                )
    """

    def __init__(
        self,
        animation: Animation | _AnimationBuilder,
        rate_function: Callable[[float], float],
    ) -> None:
        self.animation = prepare_animation(animation)
        self.rate_function = rate_function
        super().__init__(self.animation.mobject, run_time=self.animation.run_time)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.animation})"

    def _setup_scene(self, scene: Scene) -> None:
        self.animation._setup_scene(scene)

    def begin(self) -> None:
        self.animation.begin()
        self.interpolate(0)

    def interpolate(self, alpha: float) -> None:
        self.animation.interpolate(self.rate_function(alpha))

    def update_mobjects(self, dt: float) -> None:
        self.animation.update_mobjects(dt)

    def finish(self) -> None:
        self.animation.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        self.animation.clean_up_from_scene(scene)


class Linear(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.linear`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, linear)


class Smooth(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.smooth`.

    Parameters
    ----------
    animation
        The animation to play.
    inflection
        How abruptly the speed changes.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, inflection: float = 10.0
    ) -> None:
        super().__init__(animation, lambda t: smooth(t, inflection))


class Smoothstep(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.smoothstep`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, smoothstep)


class Smootherstep(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.smootherstep`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, smootherstep)


class Smoothererstep(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.smoothererstep`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, smoothererstep)


class RushInto(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.rush_into`.

    Parameters
    ----------
    animation
        The animation to play.
    inflection
        How abruptly the speed changes.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, inflection: float = 10.0
    ) -> None:
        super().__init__(animation, lambda t: rush_into(t, inflection))


class RushFrom(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.rush_from`.

    Parameters
    ----------
    animation
        The animation to play.
    inflection
        How abruptly the speed changes.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, inflection: float = 10.0
    ) -> None:
        super().__init__(animation, lambda t: rush_from(t, inflection))


class SlowInto(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.slow_into`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, slow_into)


class DoubleSmooth(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.double_smooth`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, double_smooth)


class ThereAndBack(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.there_and_back`.

    Parameters
    ----------
    animation
        The animation to play.
    inflection
        How abruptly the speed changes.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, inflection: float = 10.0
    ) -> None:
        super().__init__(animation, lambda t: there_and_back(t, inflection))


class ThereAndBackWithPause(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.there_and_back_with_pause`.

    Parameters
    ----------
    animation
        The animation to play.
    pause_ratio
        The proportion of the time that the animation pauses.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, pause_ratio: float = 1.0 / 3
    ) -> None:
        super().__init__(animation, lambda t: there_and_back_with_pause(t, pause_ratio))


class RunningStart(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.running_start`.

    Parameters
    ----------
    animation
        The animation to play.
    pull_factor
        How far the animation goes back at the start.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, pull_factor: float = -0.5
    ) -> None:
        super().__init__(animation, lambda t: running_start(t, pull_factor))


class NotQuiteThere(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.not_quite_there`.

    Parameters
    ----------
    animation
        The animation to play.
    func
        The rate function to change.
    proportion
        The progress at the end.
    """

    def __init__(
        self,
        animation: Animation | _AnimationBuilder,
        func: RateFunction = smooth,
        *,
        proportion: float = 0.7,
    ) -> None:
        super().__init__(animation, not_quite_there(func, proportion))


class WiggleRateFunc(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.wiggle`.

    Parameters
    ----------
    animation
        The animation to play.
    wiggles
        The number of half oscillations.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, wiggles: float = 2
    ) -> None:
        super().__init__(animation, lambda t: wiggle(t, wiggles))


class SquishRateFunc(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.squish_rate_func`.

    Parameters
    ----------
    animation
        The animation to play.
    func
        The rate function to change.
    a
        When the rate function starts, relative to the run time.
    b
        When the rate function ends, relative to the run time.
    """

    def __init__(
        self,
        animation: Animation | _AnimationBuilder,
        func: RateFunction,
        *,
        a: float = 0.4,
        b: float = 0.6,
    ) -> None:
        super().__init__(animation, squish_rate_func(func, a, b))


class Lingering(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.lingering`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, lingering)


class ExponentialDecay(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.exponential_decay`.

    Parameters
    ----------
    animation
        The animation to play.
    half_life
        The proportion of the time after which about 63% are done.
    """

    def __init__(
        self, animation: Animation | _AnimationBuilder, *, half_life: float = 0.1
    ) -> None:
        super().__init__(animation, lambda t: exponential_decay(t, half_life))


class EaseInSine(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_sine`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_sine)


class EaseOutSine(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_sine`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_sine)


class EaseInOutSine(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_sine`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_sine)


class EaseInQuad(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_quad`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_quad)


class EaseOutQuad(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_quad`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_quad)


class EaseInOutQuad(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_quad`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_quad)


class EaseInCubic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_cubic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_cubic)


class EaseOutCubic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_cubic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_cubic)


class EaseInOutCubic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_cubic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_cubic)


class EaseInQuart(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_quart`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_quart)


class EaseOutQuart(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_quart`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_quart)


class EaseInOutQuart(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_quart`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_quart)


class EaseInQuint(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_quint`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_quint)


class EaseOutQuint(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_quint`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_quint)


class EaseInOutQuint(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_quint`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_quint)


class EaseInExpo(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_expo`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_expo)


class EaseOutExpo(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_expo`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_expo)


class EaseInOutExpo(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_expo`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_expo)


class EaseInCirc(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_circ`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_circ)


class EaseOutCirc(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_circ`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_circ)


class EaseInOutCirc(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_circ`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_circ)


class EaseInBack(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_back`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_back)


class EaseOutBack(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_back`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_back)


class EaseInOutBack(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_back`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_back)


class EaseInElastic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_elastic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_elastic)


class EaseOutElastic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_elastic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_elastic)


class EaseInOutElastic(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_elastic`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_elastic)


class EaseInBounce(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_bounce`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_bounce)


class EaseOutBounce(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_out_bounce`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_out_bounce)


class EaseInOutBounce(ApplyRateFunction):
    """Plays an animation with :func:`~.rate_functions.ease_in_out_bounce`."""

    def __init__(self, animation: Animation | _AnimationBuilder) -> None:
        super().__init__(animation, ease_in_out_bounce)
