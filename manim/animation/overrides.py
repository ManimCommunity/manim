from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    Generic,
    ParamSpec,
    Self,
    TypeVar,
    overload,
)

if TYPE_CHECKING:
    from manim.animation.animation import Animation
    from manim.mobject.mobject import Mobject


__all__ = [
    "AnimationOverride",
    "AnimateOverride",
    "override_animation",
    "override_animate",
]

MethodParams = ParamSpec("MethodParams")
ReturnedAnim = TypeVar("ReturnedAnim", bound="Animation")


@dataclass(frozen=True, slots=True)
class AnimationOverride(Generic[MethodParams, ReturnedAnim]):
    """Wrapper for :class:`~Animation` overrides made by marking a custom
    :class:`Mobject` method with the :func:`override_animation` decorator.

    This wrapper can be used as if it was its underlying method overriding the
    :class:`~Animation`:

    -   It is a descriptor, bounding the underlying method to a :class:`Mobject`
        instance: it can be used as ``my_mob_instance.animation_method(...)``.

    -   It is callable, allowing to access directly the underlying unbound method
        :attr:`other_animation_unbound_method`: it can be used as
        ``MyMob.animation_method(my_mob_instance, ...)``.

    See Also
    --------
    :func:`override_animation`

    Parameters
    ----------
    overridden_animation_class
        The original animation class ``SomeAnimation`` passed as an argument to the
        :func:`override_animation` decorator, as in
        ``@override_animation(SomeAnimation)``.
    other_animation_unbound_method
        The method override which will be called when using ``SomeAnimation(MyMob())``,
        returning a different :class:`~.Animation` instead of invoking ``SomeAnimation``.
        This method is not bound to an instance of ``MyMob`` and must be manually bound
        to it in :meth:`__get__`.
    """

    overridden_animation_class: type[Animation]
    other_animation_unbound_method: Callable[
        Concatenate[Mobject, MethodParams], ReturnedAnim
    ]

    def __str__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"{self.overridden_animation_class.__qualname__} "
            f"-> {self.other_animation_unbound_method.__qualname__})"
        )

    @overload
    def __get__(self, obj: None, objtype: type[Mobject] | None) -> Self: ...

    @overload
    def __get__(
        self, obj: Mobject, objtype: type[Mobject] | None
    ) -> Callable[MethodParams, ReturnedAnim]: ...

    def __get__(
        self, obj: Mobject | None, objtype: type[Mobject] | None = None
    ) -> Self | Callable[MethodParams, ReturnedAnim]:
        """Obtain the :class:`AnimationOverride` itself when getting the method from the
        Mobject class, or :attr:`other_animation_unbound_method` when getting it from an
        instance of the class, manually bound to that instance before returning it.

        In the following example:

        .. code-block:: python

            class MyMob(Mobject):
                @override_animation(SomeAnimation)
                def animation_method(self):
                    # do something and return an animation which will be played when
                    # running SomeAnimation(MyMob)

        getting the method from the class as in ``MyMob.animation_method`` obtains the
        :class:`AnimationOverride` specifying the class ``SomeAnimation`` and the
        overriding method ``MyMob.animation_method``. On the other hand, getting the
        method from an instance as in ``MyMob().animation_method`` obtains only the
        overriding method itself.

        Parameters
        ----------
        obj
            The instance of ``MyMob``, or ``None`` if getting the method from the
            ``MyMob`` class itself.
        objtype
            The class ``MyMob`` itself.

        Returns
        -------
            The :class:`AnimationOverride` itself when getting the method from the
            class, or the underlying method when getting it from an instance.
        """
        if obj is None:
            return self

        @wraps(self.other_animation_unbound_method)
        def other_animation_bound_method(
            *args: MethodParams.args, **kwargs: MethodParams.kwargs
        ) -> ReturnedAnim:
            return self.other_animation_unbound_method(obj, *args, **kwargs)

        return other_animation_bound_method

    def __call__(
        self, mob: Mobject, *args: MethodParams.args, **kwargs: MethodParams.kwargs
    ) -> ReturnedAnim:
        """Call the underlying :attr:`other_animation_unbound_method` override.

        Parameters
        ----------
        mob
            An instance of :class:`Mobject`, required as this method is not bound to the
            instance.
        *args
            The positional arguments for the original method.
        **kwargs
            The keyword arguments for the original method.

        Returns
        -------
        Animation
            The animation returned by the original method.
        """
        return self.other_animation_unbound_method(mob, *args, **kwargs)


@dataclass(frozen=True, slots=True)
class AnimateOverride(Generic[MethodParams, ReturnedAnim]):
    """Wrapper for :class:`~Mobject` method overrides made by marking a :class:`~Mobject`
    method with the :func:`override_animate` decorator.

    This wrapper can be used as if it was its underlying method overriding another
    method on ``.animate``:

    -   It is a descriptor, bounding the underlying method to a :class:`Mobject`
        instance: it can be used as ``my_mob_instance._my_method_on_animate(...)``.

    -   It is callable, allowing to access directly the underlying unbound method
        :attr:`other_animation_unbound_method`: it can be used as
        ``MyMob._my_method_on_animate(my_mob_instance, ...)``.

    See Also
    --------
    :func:`override_animate`

    Parameters
    ----------
    overridden_unbound_method
        The original method ``MyMob.my_method`` passed as an argument to the
        :func:`override_animate` decorator, as in ``@override_animate(my_method)``.
        This method is not bound to an instance of ``MyMob``.
    unbound_method_on_animate
        The method override which will be called instead of ``MyMob().my_method``
        when chained after `.animate`, as in ``MyMob().animate.my_method(...)`` or
        ``MyMob.animate(**anim_args).my_method(...)``. This override
        returns an :class:`~.Animation` instead. It is not bound to an instance of
        ``MyMob`` and must be manually bound to it in :meth:`__get__`.
    """

    # TODO: find better typehints for the parameters of (un)bound_method_on_animate.
    # It has the same *args and **kwargs of overriden_unbound_method, but it adds an
    # extra keyword argument anim_args. At the time of writing this code, it's not
    # possible to typehint extra keyword arguments this with ParamSpec and
    # Concatenate.

    # TODO: maybe rename anim_args to animate_kwargs in (un)bound_method_on_animate.
    # This will be a breaking change for user code.
    overridden_unbound_method: Callable[Concatenate[Mobject, MethodParams], Any]
    unbound_method_on_animate: Callable[Concatenate[Mobject, ...], ReturnedAnim]

    def __str__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"{self.overridden_unbound_method.__qualname__} "
            f"-> {self.unbound_method_on_animate.__qualname__})"
        )

    @overload
    def __get__(self, obj: None, objtype: type[Mobject] | None) -> Self: ...

    @overload
    def __get__(
        self, obj: Mobject, objtype: type[Mobject] | None
    ) -> Callable[..., ReturnedAnim]: ...

    def __get__(
        self, obj: Mobject | None, objtype: type[Mobject] | None = None
    ) -> Self | Callable[..., ReturnedAnim]:
        """Obtain the :class:`AnimateOverride` itself when getting the method from the
        Mobject class, or :attr:`unbound_method_on_animate` when getting it from an
        instance of the class, manually bound to that instance before returning it.

        In the following example:

        .. code-block:: python

            class MyMob(Mobject):
                def my_method(self, *args, **kwargs):
                    # do something...

                @override_animate(my_method)
                def _my_method_on_animate(self, *args, anim_args=None, **kwargs):
                    # do the same thing, but with a custom animation returned by this method

        getting the method from the class as in ``MyMob._my_method_on_animate`` obtains
        the :class:`AnimateOverride` specifying the overridden method ``MyMob.my_method``
        and the overriding method ``MyMob._my_method_on_animate``. On the other hand,
        getting the method from an instance as in ``MyMob()._my_method_on_animate``
        obtains only the overriding method itself.

        Parameters
        ----------
        obj
            The instance of ``MyMob``, or ``None`` if getting the method from the
            ``MyMob`` class itself.
        objtype
            The class ``MyMob`` itself.

        Returns
        -------
            The :class:`AnimateOverride` itself when getting the method from the
            class, or the underlying method when getting it from an instance.
        """
        if obj is None:
            return self

        @wraps(self.unbound_method_on_animate)
        def bound_method_on_animate(
            *args: Any,
            anim_args: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> ReturnedAnim:
            return self.unbound_method_on_animate(
                obj, *args, anim_args=anim_args, **kwargs
            )

        return bound_method_on_animate

    def __call__(
        self,
        mob: Mobject,
        *args: Any,
        anim_args: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ReturnedAnim:
        """Call the underlying :attr:`unbound_method_on_animate` override.

        Parameters
        ----------
        mob
            An instance of :class:`Mobject`, required as this method is not bound to the
            instance.
        *args
            The positional arguments for the original method.
        **kwargs
            The keyword arguments for the original method.

        Returns
        -------
        Animation
            The animation returned by the original method.
        """
        return self.unbound_method_on_animate(mob, *args, anim_args=anim_args, **kwargs)


def override_animation(
    animation_class: type[Animation],
) -> Callable[
    [Callable[Concatenate[Mobject, MethodParams], ReturnedAnim]],
    AnimationOverride[MethodParams, ReturnedAnim],
]:
    """Decorator used to mark methods as overrides for specific :class:`~.Animation` types.

    Use the decorator in your custom Mobjects as follows:

    .. code-block:: python

        class MyMob(Mobject):
            @override_animate(SomeAnimation)
            def my_animation_method(self, *args, **kwargs):
                # return a custom animation which might be different from simply
                # playing SomeAnimation

    to customize the behavior of playing ``SomeAnimation(MyMob(), *args, **kwargs)``.

    .. note::

        This decorator should only be used to decorate methods of classes derived from
        :class:`~.Mobject`.

    .. note::

        ``Animation`` overrides get inherited to subclasses of the ``Mobject`` that
        defined them. They don't override subclasses of the ``Animation`` they override.

    Parameters
    ----------
    animation_class
        The animation class ``SomeAnimation`` which will be overridden.

    Returns
    -------
    Callable[[Callable], AnimationOverride]
        The decorator which converts ``MyMob.my_animation_method`` into an
        :class:`AnimationOverride` for ``SomeAnimation``.

    Examples
    --------

    .. manim:: OverrideAnimationExample

        class MySquare(Square):
            @override_animation(FadeIn)
            def _fade_in_override(self, **kwargs):
                return Create(self, **kwargs)

        class OverrideAnimationExample(Scene):
            def construct(self):
                self.play(FadeIn(MySquare()))

    See Also
    --------
    :class:`AnimationOverride`
    :meth:`~.Mobject.add_animation_override`
    :meth:`~.ManimBanner.create`
    """

    def decorator(
        other_animation_method: Callable[
            Concatenate[Mobject, MethodParams], ReturnedAnim
        ],
    ) -> AnimationOverride[MethodParams, ReturnedAnim]:
        return AnimationOverride(
            overridden_animation_class=animation_class,
            other_animation_unbound_method=other_animation_method,
        )

    return decorator


def override_animate(
    method: Callable[Concatenate[Mobject, MethodParams], Any],
) -> Callable[
    [Callable[Concatenate[Mobject, ...], ReturnedAnim]],
    AnimateOverride[MethodParams, ReturnedAnim],
]:
    r"""Decorator for overriding :class:`Mobject` methods with custom animations which
    will be played instead when using the original methods with the ``.animate`` syntax.

    Use the decorator in your custom Mobjects as follows:

    .. code-block:: python

        class MyMob(Mobject):
            def my_method(self, *args, **kwargs):
                # do something...

            @override_animate(my_method)
            def _my_method_on_animate(self, *args, anim_args=None, **kwargs):
                # do the same thing, but with a custom animation returned by this method

    to customize the behavior of playing ``MyMob().animate.my_method(*args, **kwargs)``
    or ``MyMob().animate(**anim_args).my_method(*args, **kwargs)``. Normally, if you
    don't override ``my_method`` on ``.animate``, the default animation will be an
    interpolation between the states of ``MyMob()`` before and after calling
    ``my_method``. However, overriding ``my_method`` allows defining in
    ``_my_method_on_animate`` a custom :class:`~Animation` which will be played instead.

    .. note::

        ``_my_method_on_animate`` requires an extra keyword argument ``anim_args=None``.
        If it's not present, using the override will raise a ``TypeError``. ``anim_args``
        is an optional dictionary which will contain the keyword arguments passed to
        ``.animate``, if any is given. For example, in the following expression:

        .. code-block:: python

            MyMob().animate(run_time=2.0, rate_func=linear).my_method(...)

        ``anim_args`` will have the value ``{"run_time": 2.0, "rate_func": linear}``.
        However, in the following expression where ``.animate`` receives no parameters:

        .. code-block:: python

            MyMob().animate.my_method(...)

        ``anim_args`` will be ``None`` instead.

        This dictionary should be passed to the custom animation returned by the
        override. In case ``anim_args is None``, you must assign it a dictionary before
        passing it to the custom animation. An example could look like this:

        .. code-block:: python

            @override_animate(my_method)
            def _my_method_on_animate(self, *args, anim_args=None, **kwargs):
                if anim_args is None:
                    anim_args = {}
                # do something related to the original my_method...
                return SomeAnimation(some_mobject, **anim_args)

    .. note::

        Overridden methods cannot be combined with normal or other overridden
        methods using method chaining with the ``.animate`` syntax, as this operation is
        currently not supported. For example, ``MyMob().animate.my_method().shift(UP)``
        will raise a ``NotImplementedError``.

    Parameters
    ----------
    method
        The method ``MyMob.my_method`` which will be overridden on ``.animate``.

    Returns
    -------
    Callable[[Callable], AnimateOverride]
        The decorator which converts the override ``MyMob._my_method_on_animate`` into an
        :class:`AnimateOverride` for the original ``MyMob.my_method`` on ``.animate``.

    Examples
    --------

    .. manim:: AnimationOverrideExample

        class CircleWithContent(VGroup):
            def __init__(self, content):
                super().__init__()
                self.circle = Circle()
                self.content = content
                self.add(self.circle, content)
                content.move_to(self.circle.get_center())

            def clear_content(self):
                self.remove(self.content)
                self.content = None

            @override_animate(clear_content)
            def _clear_content_animation(self, anim_args=None):
                if anim_args is None:
                    anim_args = {}
                anim = Uncreate(self.content, **anim_args)
                self.clear_content()
                return anim

        class AnimationOverrideExample(Scene):
            def construct(self):
                t = Text("hello!")
                my_mobject = CircleWithContent(t)
                self.play(Create(my_mobject))
                self.play(my_mobject.animate.clear_content())
                self.wait()

    See Also
    --------
    :class:`AnimateOverride`
    :attr:`~.Mobject.animate`
    :meth:`~.Mobject.add_animate_override`
    :meth:`~.GenericGraph.add_vertices`
    :meth:`~.GenericGraph.remove_vertices`
    :meth:`~.GenericGraph.add_edges`
    :meth:`~.GenericGraph.remove_edges`
    """

    def decorator(
        method_on_animate: Callable[Concatenate[Mobject, ...], ReturnedAnim],
    ) -> AnimateOverride[MethodParams, ReturnedAnim]:
        return AnimateOverride(
            overridden_unbound_method=method,
            unbound_method_on_animate=method_on_animate,
        )

    return decorator
