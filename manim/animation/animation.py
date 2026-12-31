"""Animate mobjects."""

from __future__ import annotations

from manim._config import logger
from manim.mobject.mobject import Group, Mobject, _AnimationBuilder

__all__ = ["Animation", "LaggedAnimation", "Wait", "Add", "Remove"]


from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from functools import partialmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from manim.scene.scene import Scene


DEFAULT_ANIMATION_RUN_TIME: float = 1.0
DEFAULT_ANIMATION_LAG_RATIO: float = 0.0


class Animation:
    """An animation.

    Animations have a fixed time span.

    Parameters
    ----------
    mobject
        The mobject to be animated. This is not required for all types of animations.
    run_time
        The duration of the animation in seconds.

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
    """

    def __init__(
        self,
        mobject: Mobject | None,
        run_time: float = DEFAULT_ANIMATION_RUN_TIME,
    ) -> None:
        self._typecheck_input(mobject)
        self.run_time: float = run_time
        self.starting_mobject = Mobject()
        self.mobject = mobject if mobject is not None else Mobject()

        if hasattr(self, "CONFIG"):
            logger.error(
                (
                    "CONFIG has been removed from ManimCommunity.",
                    "Please use keyword arguments instead.",
                ),
            )

    @property
    def run_time(self) -> float:
        return self._run_time

    @run_time.setter
    def run_time(self, value: float) -> None:
        if value < 0:
            raise ValueError(
                f"The run_time of {self.__class__.__name__} cannot be "
                f"negative. The given value was {value}."
            )
        self._run_time = value

    def _typecheck_input(self, mobject: Mobject | None) -> None:
        if mobject is None:
            logger.debug("Animation with empty mobject")
        elif not isinstance(mobject, Mobject):
            raise TypeError("Animation only works on Mobjects")

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({str(self.mobject)})"

    def __repr__(self) -> str:
        return str(self)

    def begin(self) -> None:
        """Begin the animation.

        This method is called right as an animation is being played. As much
        initialization as possible, especially any mobject copying, should live in this
        method.

        """
        self.starting_mobject = self.create_starting_mobject()
        self.interpolate(0)

    def finish(self) -> None:
        # TODO: finish should require a scene as parameter. That way
        # Animation.clean_up_from_scene could be removed.
        """Finish the animation.

        This method gets called when the animation is over, after :meth:`interpolate` has
        set the final state. That is not always ``interpolate(1)``: it depends on the rate
        function. This does nothing by default.

        """

    def clean_up_from_scene(self, scene: Scene) -> None:
        """Clean up the :class:`~.Scene` after finishing the animation.

        This does nothing by default. Animations that add mobjects in
        :meth:`_setup_scene` remove them here. The mobjects that an animation is given
        are not removed.

        Parameters
        ----------
        scene
            The scene the animation should be cleaned up from.
        """

    def _setup_scene(self, scene: Scene) -> None:
        """Set up the :class:`~.Scene` before starting the animation.

        This does nothing by default. Animations that show mobjects which they create
        themselves add them to the scene here. The mobjects that an animation is given
        are not added; the scene has to contain them already.

        Parameters
        ----------
        scene
            The scene the animation is played in.
        """

    def create_starting_mobject(self) -> Mobject:
        # Keep track of where the mobject starts
        return self.mobject.copy()

    def get_all_mobjects(self) -> Sequence[Mobject]:
        """Get all mobjects involved in the animation.

        Ordering must match the ordering of arguments to interpolate_submobject

        Returns
        -------
        Sequence[Mobject]
            The sequence of mobjects.
        """
        return self.mobject, self.starting_mobject

    def get_all_families_zipped(self) -> Iterable[tuple]:
        return zip(
            *(mob.family_members_with_points() for mob in self.get_all_mobjects()),
            strict=False,
        )

    def update_mobjects(self, dt: float) -> None:
        """
        Updates things like starting_mobject, and (for
        Transforms) target_mobject. The surrounding scene
        updates self.mobject.
        """
        for mob in self.get_all_mobjects_to_update():
            mob.update(dt)

    def get_all_mobjects_to_update(self) -> list[Mobject]:
        """Get all mobjects to be updated during the animation.

        Returns
        -------
        List[Mobject]
            The list of mobjects to be updated during the animation.
        """
        # The surrounding scene handles updating of self.mobject.
        return list(filter(lambda m: m is not self.mobject, self.get_all_mobjects()))

    def copy(self) -> Animation:
        """Create a copy of the animation.

        Returns
        -------
        Animation
            A copy of ``self``
        """
        return deepcopy(self)

    # Methods for interpolation, the mean of an Animation

    # TODO: stop using alpha as parameter name in different meanings.
    def interpolate(self, alpha: float) -> None:
        """Set the animation progress.

        This method gets called for every frame during an animation.

        Parameters
        ----------
        alpha
            The progress to set the animation to, 0 meaning the start, 1 meaning the
            end. The rate function has already been applied to it, so it can go back, and
            some rate functions exceed 0 and 1.
        """
        self.interpolate_mobject(alpha)

    def interpolate_mobject(self, alpha: float) -> None:
        """Interpolates the mobject of the :class:`Animation` based on alpha value.

        Parameters
        ----------
        alpha
            A float between 0 and 1 expressing the ratio to which the animation
            is completed. For example, alpha-values of 0, 0.5, and 1 correspond
            to the animation being completed 0%, 50%, and 100%, respectively.
        """
        families = list(self.get_all_families_zipped())
        for i, mobs in enumerate(families):
            sub_alpha = self.get_sub_alpha(alpha, i, len(families))
            self.interpolate_submobject(*mobs, sub_alpha)  # type: ignore[call-arg]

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
            The progress of the subanimation. By default, all submobjects are animated
            together.
        """
        return alpha

    # Getters and setters
    def set_run_time(self, run_time: float) -> Animation:
        """Set the run time of the animation.

        Parameters
        ----------
        run_time
            The new time the animation should take in seconds.

        .. note::

            The run_time of an animation should not be changed while it is already
            running.

        Returns
        -------
        Animation
            ``self``
        """
        self.run_time = run_time
        return self

    # TODO: is this getter even necessary?
    def get_run_time(self) -> float:
        """Get the run time of the animation.

        Returns
        -------
        float
            The time the animation takes in seconds.
        """
        return self.run_time

    @classmethod
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        cls._original__init__ = cls.__init__

    _original__init__ = __init__  # needed if set_default() is called with no kwargs directly from Animation

    @classmethod
    def set_default(cls, **kwargs: Any) -> None:
        """Sets the default values of keyword arguments.

        If this method is called without any additional keyword
        arguments, the original default values of the initialization
        method of this class are restored.

        Parameters
        ----------

        kwargs
            Passing any keyword argument will update the default
            values of the keyword arguments of the initialization
            function of this class.

        Examples
        --------

        .. manim:: ChangeDefaultAnimation

            class ChangeDefaultAnimation(Scene):
                def construct(self):
                    Rotate.set_default(run_time=2)
                    Indicate.set_default(color=None)

                    S = Square(color=BLUE, fill_color=BLUE, fill_opacity=0.25)
                    self.add(S)
                    self.play(Rotate(S, PI))
                    self.play(Indicate(S))

                    Rotate.set_default()
                    Indicate.set_default()

        """
        if kwargs:
            cls.__init__ = partialmethod(cls.__init__, **kwargs)  # type: ignore[assignment]
        else:
            cls.__init__ = cls._original__init__


class LaggedAnimation(Animation):
    """An animation that can animate the submobjects of its mobject one after another.

    Extend this class instead of :class:`Animation` to give an animation of your own a
    ``lag_ratio``, and implement ``interpolate_submobject``.

    Parameters
    ----------
    mobject
        The mobject to be animated.
    lag_ratio
        When the animation of the next submobject starts, relative to the duration of the
        current one. This does not change the run time of the whole animation.
    kwargs
        Further keyword arguments passed to :class:`Animation`.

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
        mobject: Mobject | None,
        lag_ratio: float = DEFAULT_ANIMATION_LAG_RATIO,
        **kwargs: Any,
    ) -> None:
        self.lag_ratio = lag_ratio
        super().__init__(mobject, **kwargs)

    def get_sub_alpha(self, alpha: float, index: int, num_submobjects: int) -> float:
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
        _MethodAnimation(Square)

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
        the :meth:`.Scene.play` call tries to determine whether the Wait call
        can be static or not itself via :meth:`.Scene.should_mobjects_update`.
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
        self.is_static_wait: bool | None = frozen_frame
        super().__init__(None, run_time=run_time, **kwargs)

    def begin(self) -> None:
        pass

    def finish(self) -> None:
        pass

    def clean_up_from_scene(self, scene: Scene) -> None:
        pass

    def update_mobjects(self, dt: float) -> None:
        pass

    def interpolate(self, alpha: float) -> None:
        pass


class Add(Animation):
    """Add Mobjects to a scene, without animating them in any other way. This
    is similar to the :meth:`.Scene.add` method, but :class:`Add` is an
    animation which can be grouped into other animations.

    Parameters
    ----------
    mobjects
        One :class:`~.Mobject` or more to add to a scene.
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
                        Add(text_1),
                        Wait(1.0),
                        # ...or multiple Mobjects at once!
                        Add(text_2, text_3),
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
                        *[Add(circle, run_time=0.2) for circle in circles],
                    )
                )
                self.wait()

    See Also
    --------
    :class:`Remove`
    """

    def __init__(
        self, *mobjects: Mobject, run_time: float = 0.0, **kwargs: Any
    ) -> None:
        mobject = mobjects[0] if len(mobjects) == 1 else Group(*mobjects)
        super().__init__(mobject, run_time=run_time, **kwargs)

    def _setup_scene(self, scene: Scene) -> None:
        if self.mobject not in scene.get_mobject_family_members():
            scene.add(self.mobject)

    def begin(self) -> None:
        pass

    def finish(self) -> None:
        pass

    def clean_up_from_scene(self, scene: Scene) -> None:
        pass

    def update_mobjects(self, dt: float) -> None:
        pass

    def interpolate(self, alpha: float) -> None:
        pass


class Remove(Animation):
    """Remove Mobjects from a scene, without animating them in any other way. This
    is similar to the :meth:`.Scene.remove` method, but :class:`Remove` is an
    animation which can be grouped into other animations.

    The mobjects are removed as soon as the animation starts. In a :class:`.Succession`,
    this is when its turn comes. An :class:`.AnimationGroup` starts all of its animations
    at once. Animations like :class:`.ReplacementTransform` add their target when the whole
    play ends, so remove such a target with :meth:`.Scene.remove` after the play.

    Parameters
    ----------
    mobjects
        One :class:`~.Mobject` or more to remove from a scene.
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
                        Remove(text_1),
                        Wait(1.0),
                        # ...or multiple Mobjects at once!
                        Remove(text_2, text_3),
                    ),
                )
                self.remove(rect)
                self.wait()

    See Also
    --------
    :class:`Add`
    """

    def __init__(
        self, *mobjects: Mobject, run_time: float = 0.0, **kwargs: Any
    ) -> None:
        mobject = mobjects[0] if len(mobjects) == 1 else Group(*mobjects)
        super().__init__(mobject, run_time=run_time, **kwargs)

    def _setup_scene(self, scene: Scene) -> None:
        # Several mobjects are in a new group, which is not in the scene itself.
        scene.remove(self.mobject, *self.mobject.submobjects)

    def begin(self) -> None:
        pass

    def finish(self) -> None:
        pass

    def update_mobjects(self, dt: float) -> None:
        pass

    def interpolate(self, alpha: float) -> None:
        pass
