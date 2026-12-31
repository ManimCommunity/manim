"""Animate mobjects."""

from __future__ import annotations

from manim._config import logger
from manim.mobject.mobject import Mobject, _AnimationBuilder
from manim.utils.defaults import settable_defaults

__all__ = [
    "Animation",
    "MobjectAnimation",
    "LaggedAnimation",
    "Wait",
    "Add",
    "Remove",
]


from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from manim.scene.scene import Scene


DEFAULT_ANIMATION_RUN_TIME: float = 1.0
DEFAULT_ANIMATION_LAG_RATIO: float = 0.0


@settable_defaults
class Animation:
    """The base class of all animations.

    An animation has a fixed time span, and does nothing in it by itself. Subclasses
    implement :meth:`begin`, :meth:`interpolate` and :meth:`finish` as needed. To animate
    a mobject, extend :class:`MobjectAnimation` instead.

    Each method has its own task:

    - ``__init__`` stores the arguments. It does not change the mobjects or the scene, as
      the animation may be played later, or not at all.
    - :meth:`begin` prepares the animation: it reads the state from which the animation
      starts, for example by copying a mobject, but does not show the first step.
    - :meth:`interpolate` shows the state for a given progress.
    - :meth:`finish` cleans up. It does not set the final state.

    Parameters
    ----------
    run_time
        The duration of the animation in seconds.
    """

    def __init__(self, *, run_time: float = DEFAULT_ANIMATION_RUN_TIME) -> None:
        if run_time < 0:
            raise ValueError(
                f"The run_time of {self.__class__.__name__} cannot be "
                f"negative. The given value was {run_time}."
            )
        self.run_time: float = run_time

    def __str__(self) -> str:
        return self.__class__.__name__

    def __repr__(self) -> str:
        return str(self)

    def begin(self) -> None:
        """Prepare the animation.

        This method is called right before the animation starts. In a
        :class:`.Succession`, this is when its turn comes. Everything that depends on the
        current state of a mobject should be read here and not in ``__init__``.

        This method does not have to show the start of the animation: ``interpolate(0)`` is
        called next, or ``interpolate(rate_func(0))`` for the animation of a
        :meth:`.Scene.play` call.

        The mobjects that an animation is given are not added to the scene; it has to
        contain them already. Animations that show mobjects which they create themselves
        have a ``scene`` argument, and add them to it here.
        """

    def interpolate(self, alpha: float) -> None:
        """Set the animation progress.

        This method gets called for every frame during an animation. A play that is left
        out of the output can skip frames, but :meth:`.Scene.play` always calls it at least
        with ``rate_func(0)`` at the start and with ``rate_func(1)`` at the end. In the
        same way, an :class:`.AnimationGroup` calls it at least with 0 and then with the
        progress that the animation has in the end.

        Parameters
        ----------
        alpha
            The progress to set the animation to, 0 meaning the start, 1 meaning the
            end. The rate function has already been applied to it, so it can go back, and
            some rate functions exceed 0 and 1.
        """

    def finish(self) -> None:
        """Finish the animation.

        This method gets called when the animation is over, after :meth:`interpolate` has
        set the final state. That is not always ``interpolate(1)``: it depends on the rate
        function, so do not set it here. Animations that have added mobjects to the scene in
        :meth:`begin` remove them here.
        """

    def get_mobjects(self) -> list[Mobject]:
        """The mobjects that take part in the animation, none by default.

        They do not have to be in the scene. A play that is left out of the output jumps
        to its end, unless one of them or of the mobjects in the scene has updaters.
        """
        return []

    def copy(self) -> Animation:
        """Create a copy of the animation.

        Returns
        -------
        Animation
            A copy of ``self``
        """
        return deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> Animation:
        # Local import to avoid an import cycle.
        from manim.scene.scene import Scene

        result = self.__class__.__new__(self.__class__)
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            # The copy is played in the same scene, unless the scene itself is copied.
            copied = (
                memo.get(id(value), value)
                if isinstance(value, Scene)
                else deepcopy(value, memo)
            )
            result.__dict__[name] = copied
        return result

    if TYPE_CHECKING:
        # Added by the settable_defaults decorator.
        @classmethod
        def set_default(cls, **kwargs: Any) -> None: ...


class MobjectAnimation(Animation):
    """An animation of a mobject.

    To write one of your own, extend this class and implement :meth:`interpolate_mobject`.
    To animate each part of the mobject on its own, extend :class:`LaggedAnimation`
    instead.

    Parameters
    ----------
    mobject
        The mobject to be animated.
    kwargs
        Further keyword arguments passed to :class:`Animation`, such as ``run_time``.

    .. NOTE::

        Playing an animation does not add its mobject to the scene. Add the mobject
        with :meth:`.Scene.add` before the animation is played, or it will not be shown.
        It is not removed either: after animations like :class:`.FadeOut` and
        :class:`.Uncreate`, remove the mobject with :meth:`.Scene.remove`. In the middle
        of a :class:`.Succession`, use :class:`.Add` and :class:`.Remove`.

    .. NOTE::

        The updaters of the mobject keep running during the animation, after each of its
        steps, so they can undo what the animation does. Call
        :meth:`.Mobject.suspend_updating` before the play and
        :meth:`.Mobject.resume_updating` after it to prevent this.

        Most animations compute each step from the state in which the mobject was at the
        start. Small changes that an updater makes in every frame, as with
        :func:`.always_rotate`, then do not add up until the animation is over.
    """

    def __init__(self, mobject: Mobject, **kwargs: Any) -> None:
        self._typecheck_input(mobject)
        self.mobject = mobject
        super().__init__(**kwargs)

        if hasattr(self, "CONFIG"):
            logger.error(
                (
                    "CONFIG has been removed from ManimCommunity.",
                    "Please use keyword arguments instead.",
                ),
            )

    def _typecheck_input(self, mobject: Mobject | None) -> None:
        if not isinstance(mobject, Mobject):
            raise TypeError("Animation only works on Mobjects")

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({str(self.mobject)})"

    def get_mobjects(self) -> list[Mobject]:
        return [self.mobject]

    def interpolate(self, alpha: float) -> None:
        self.interpolate_mobject(alpha)

    def interpolate_mobject(self, alpha: float) -> None:
        """Interpolates the mobject of the :class:`MobjectAnimation` based on alpha value.

        Parameters
        ----------
        alpha
            A float between 0 and 1 expressing the ratio to which the animation
            is completed. For example, alpha-values of 0, 0.5, and 1 correspond
            to the animation being completed 0%, 50%, and 100%, respectively.
        """


class LaggedAnimation(MobjectAnimation):
    """An animation that can animate the submobjects of its mobject one after another.

    To write one of your own, extend this class and implement ``interpolate_submobject``.
    It is called for each part of the mobject, together with the same part of
    ``starting_mobject``, a copy of the mobject from the beginning of the animation.

    Parameters
    ----------
    mobject
        The mobject to be animated.
    lag_ratio
        When the animation of the next submobject starts, relative to the duration of the
        current one. This does not change the run time of the whole animation.
    kwargs
        Further keyword arguments passed to :class:`MobjectAnimation`.

    Examples
    --------
    .. manim:: LaggedAnimationExample

        class Drop(LaggedAnimation):
            def interpolate_submobject(self, submobject, starting_submobject, alpha):
                submobject.points = starting_submobject.points
                submobject.shift(3 * alpha * DOWN)

        class LaggedAnimationExample(Scene):
            def construct(self):
                squares = VGroup(*[Square(0.5) for _ in range(5)]).arrange(RIGHT)
                squares.to_edge(UP)
                self.add(squares)
                self.play(Drop(squares, lag_ratio=0.5, run_time=2))

    See Also
    --------
    :class:`~.LaggedStart`
    """

    def __init__(
        self,
        mobject: Mobject,
        lag_ratio: float = DEFAULT_ANIMATION_LAG_RATIO,
        **kwargs: Any,
    ) -> None:
        self.lag_ratio = lag_ratio
        super().__init__(mobject, **kwargs)

    def begin(self) -> None:
        self.starting_mobject = self.create_starting_mobject()
        super().begin()

    def create_starting_mobject(self) -> Mobject:
        # Keep track of where the mobject starts
        return self.mobject.copy()

    def get_all_mobjects(self) -> Sequence[Mobject]:
        """Get all mobjects involved in the animation, including its internal copies.

        Ordering must match the ordering of arguments to interpolate_submobject

        Returns
        -------
        Sequence[Mobject]
            The sequence of mobjects.
        """
        return self.mobject, self.starting_mobject

    def get_all_families_zipped(self) -> Iterable[tuple[Mobject, ...]]:
        return zip(
            *(mob.family_members_with_points() for mob in self.get_all_mobjects()),
            strict=False,
        )

    # TODO: stop using alpha as parameter name in different meanings.
    def interpolate_mobject(self, alpha: float) -> None:
        families = list(self.get_all_families_zipped())
        for i, mobs in enumerate(families):
            sub_alpha = self.get_sub_alpha(alpha, i, len(families))
            self.interpolate_submobject(*mobs, sub_alpha)  # type: ignore[arg-type, call-arg]

    def interpolate_submobject(  # type: ignore[empty-body]
        self,
        submobject: Mobject,
        starting_submobject: Mobject,
        # target_copy: Mobject, #Todo: fix - signature of interpolate_submobject differs in Transform().
        alpha: float,
    ) -> Animation:
        # Typically implemented by subclass
        pass

    def get_sub_alpha(self, alpha: float, index: int, num_submobjects: int) -> float:
        """Get the animation progress of any submobjects subanimation.

        Parameters
        ----------
        alpha
            The overall animation progress
        index
            The index of the subanimation.
        num_submobjects
            The total count of subanimations.

        Returns
        -------
        float
            The progress of the subanimation.
        """
        # TODO, make this more understandable, and/or combine
        # its functionality with AnimationGroup's method
        # build_animations_with_timings
        full_length = (num_submobjects - 1) * self.lag_ratio + 1
        value = alpha * full_length
        lower = index * self.lag_ratio
        # Some rate functions exceed 0 and 1. Only the submobjects that start or end
        # together with the animation follow them.
        if alpha < 0 and lower == 0:
            return alpha
        if alpha > 1 and (self.lag_ratio == 0 or index == num_submobjects - 1):
            return alpha
        return min(max(value - lower, 0), 1)


def prepare_animation(anim: Animation | _AnimationBuilder) -> Animation:
    r"""Returns either an unchanged animation, or the animation built
    from a passed animation factory.

    Examples
    --------

    ::

        >>> from manim import Square, FadeIn
        >>> s = Square()
        >>> prepare_animation(FadeIn(s))
        FadeIn(Square)

    ::

        >>> prepare_animation(s.animate.scale(2).rotate(42))
        Transform(Square)

    ::

        >>> prepare_animation(42)
        Traceback (most recent call last):
        ...
        TypeError: Object 42 cannot be converted to an animation

    """
    if isinstance(anim, _AnimationBuilder):
        return anim.build()

    if isinstance(anim, Animation):
        return anim

    raise TypeError(f"Object {anim} cannot be converted to an animation")


class Wait(Animation):
    """A "no operation" animation.

    Parameters
    ----------
    run_time
        The amount of time that should pass.
    stop_condition
        A function without positional arguments that evaluates to a boolean.
        The function is evaluated after every new frame has been rendered.
        Playing the animation stops after the return value is truthy, or
        after the specified ``run_time`` has passed.
    frozen_frame
        Controls whether or not the wait animation is static, i.e., corresponds
        to a frozen frame. If ``False`` is passed, the render loop still
        progresses through the animation as usual and (among other things)
        continues to call updater functions. If ``None`` (the default value),
        the wait is static if it has no ``stop_condition`` and nothing in the scene
        depends on time, see :meth:`.Scene.has_time_based_updaters`.
    kwargs
        Keyword arguments to be passed to the parent class, :class:`.Animation`.
    """

    def __init__(
        self,
        run_time: float = 1,
        stop_condition: Callable[[], bool] | None = None,
        frozen_frame: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if stop_condition and frozen_frame:
            raise ValueError("A static Wait animation cannot have a stop condition.")

        self.duration: float = run_time
        self.stop_condition = stop_condition
        self.frozen_frame = frozen_frame
        super().__init__(run_time=run_time, **kwargs)


class Add(Animation):
    """Add Mobjects to a scene, without animating them in any other way. This
    is similar to the :meth:`.Scene.add` method, but :class:`Add` is an
    animation which can be grouped into other animations.

    Parameters
    ----------
    mobjects
        One :class:`~.Mobject` or more to add to a scene.
    scene
        The scene to add them to. Usually ``self``.
    run_time
        The duration of the animation after adding the ``mobjects``. Defaults
        to 0, which means this is an instant animation without extra wait time
        after adding them.
    **kwargs
        Additional arguments to pass to the parent :class:`Animation` class.

    Examples
    --------

    .. manim:: DefaultAddScene

        class DefaultAddScene(Scene):
            def construct(self):
                text_1 = Text("I was added with Add!")
                text_2 = Text("Me too!")
                text_3 = Text("And me!")
                texts = VGroup(text_1, text_2, text_3).arrange(DOWN)
                rect = SurroundingRectangle(texts, buff=0.5)

                self.add(rect)
                self.play(
                    Create(rect, run_time=3.0),
                    Succession(
                        Wait(1.0),
                        # You can Add a Mobject in the middle of an animation...
                        Add(text_1, scene=self),
                        Wait(1.0),
                        # ...or multiple Mobjects at once!
                        Add(text_2, text_3, scene=self),
                    ),
                )
                self.wait()

    .. manim:: AddWithRunTimeScene

        class AddWithRunTimeScene(Scene):
            def construct(self):
                # A 5x5 grid of circles
                circles = VGroup(
                    *[Circle(radius=0.5) for _ in range(25)]
                ).arrange_in_grid(5, 5)

                self.play(
                    Succession(
                        # Add a run_time of 0.2 to wait for 0.2 seconds after
                        # adding the circle, instead of using Wait(0.2) after Add!
                        *[Add(circle, scene=self, run_time=0.2) for circle in circles],
                    )
                )
                self.wait()

    See Also
    --------
    :class:`Remove`
    """

    def __init__(
        self, *mobjects: Mobject, scene: Scene, run_time: float = 0.0, **kwargs: Any
    ) -> None:
        self.scene = scene
        self.mobjects = mobjects
        super().__init__(run_time=run_time, **kwargs)

    def begin(self) -> None:
        shown = self.scene.get_mobject_family_members()
        self.scene.add(*(mobject for mobject in self.mobjects if mobject not in shown))

    def get_mobjects(self) -> list[Mobject]:
        return list(self.mobjects)


class Remove(Animation):
    """Remove Mobjects from a scene, without animating them in any other way. This
    is similar to the :meth:`.Scene.remove` method, but :class:`Remove` is an
    animation which can be grouped into other animations.

    The mobjects are removed as soon as the animation starts. In a :class:`.Succession`,
    this is when its turn comes. An :class:`.AnimationGroup` starts all of its animations
    at once.

    Parameters
    ----------
    mobjects
        One :class:`~.Mobject` or more to remove from a scene.
    scene
        The scene to remove them from. Usually ``self``.
    run_time
        The duration of the animation after removing the ``mobjects``. Defaults
        to 0, which means this is an instant animation without extra wait time
        after removing them.
    **kwargs
        Additional arguments to pass to the parent :class:`Animation` class.

    Examples
    --------

    .. manim:: DefaultRemoveScene

        class DefaultRemoveScene(Scene):
            def construct(self):
                text_1 = Text("I will be removed with Remove!")
                text_2 = Text("Me too!")
                text_3 = Text("And me!")
                texts = VGroup(text_1, text_2, text_3).arrange(DOWN)
                rect = SurroundingRectangle(texts, buff=0.5)

                self.add(rect, text_1, text_2, text_3)
                self.play(
                    Uncreate(rect, run_time=3.0),
                    Succession(
                        Wait(1.0),
                        # You can Remove a Mobject in the middle of an animation...
                        Remove(text_1, scene=self),
                        Wait(1.0),
                        # ...or multiple Mobjects at once!
                        Remove(text_2, text_3, scene=self),
                    ),
                )
                self.remove(rect)
                self.wait()

    See Also
    --------
    :class:`Add`
    """

    def __init__(
        self, *mobjects: Mobject, scene: Scene, run_time: float = 0.0, **kwargs: Any
    ) -> None:
        self.scene = scene
        self.mobjects = mobjects
        super().__init__(run_time=run_time, **kwargs)

    def begin(self) -> None:
        self.scene.remove(*self.mobjects)

    def get_mobjects(self) -> list[Mobject]:
        return list(self.mobjects)
