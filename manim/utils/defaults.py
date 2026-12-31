"""Changing the default values of the arguments of a class."""

from __future__ import annotations

__all__ = ["settable_defaults"]

from functools import partialmethod
from typing import Any, TypeVar

_T = TypeVar("_T")


def settable_defaults(cls: type[_T]) -> type[_T]:
    """Class decorator that adds a ``set_default`` class method.

    ``set_default`` changes the default values of the keyword arguments with which a
    class is created. Subclasses inherit the method, and also the changed defaults of the
    arguments that they pass on. Calling it without arguments restores the original
    defaults of the class.

    :class:`.Mobject` and :class:`.Animation` use this decorator, so all mobjects and
    animations have this method.

    Examples
    --------

    ::

        >>> from manim import Square, GREEN
        >>> Square.set_default(color=GREEN, fill_opacity=0.25)
        >>> s = Square(); s.color, s.fill_opacity
        (ManimColor('#83C167'), 0.25)
        >>> Square.set_default()
        >>> s = Square(); s.color, s.fill_opacity
        (ManimColor('#FFFFFF'), 0.0)

    .. manim:: ChangedDefaultTextcolor
        :save_last_frame:

        config.background_color = WHITE

        class ChangedDefaultTextcolor(Scene):
            def construct(self):
                Text.set_default(color=BLACK)
                self.add(Text("Changing default values is easy!"))

                # we revert the colour back to the default to prevent a bug in the docs.
                Text.set_default(color=WHITE)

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

    def set_default(cls: Any, **kwargs: Any) -> None:
        """Sets the default values of keyword arguments.

        If this method is called without any additional keyword
        arguments, the original default values of the initialization
        method of this class are restored.

        See :func:`~.settable_defaults` for examples.

        Parameters
        ----------
        kwargs
            Passing any keyword argument will update the default
            values of the keyword arguments of the initialization
            function of this class.
        """
        if kwargs:
            if "_original__init__" not in vars(cls):
                # None if the class inherits its __init__.
                cls._original__init__ = vars(cls).get("__init__")
            cls.__init__ = partialmethod(cls.__init__, **kwargs)
        elif "_original__init__" in vars(cls):
            if cls._original__init__ is None:
                del cls.__init__
            else:
                cls.__init__ = cls._original__init__
            del cls._original__init__

    set_default.__module__ = cls.__module__
    set_default.__qualname__ = f"{cls.__qualname__}.set_default"
    cls.set_default = classmethod(set_default)  # type: ignore[attr-defined]
    return cls
