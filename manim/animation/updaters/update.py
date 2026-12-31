"""Animations that update mobjects."""

from __future__ import annotations

__all__ = ["UpdateFromFunc", "UpdateFromAlphaFunc", "MaintainPositionRelativeTo"]


import operator as op
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from manim.animation.animation import MobjectAnimation

if TYPE_CHECKING:
    from manim.mobject.mobject import Mobject


class UpdateFromFunc(MobjectAnimation):
    """
    update_function of the form func(mobject), presumably
    to be used when the state of one mobject is dependent
    on another simultaneously animated mobject
    """

    update_function: Callable[..., Any]

    def __init__(
        self,
        mobject: Mobject,
        update_function: Callable[[Mobject], Any],
        **kwargs: Any,
    ) -> None:
        self.update_function = update_function
        super().__init__(mobject, **kwargs)

    def interpolate_mobject(self, alpha: float) -> None:
        self.update_function(self.mobject)


class UpdateFromAlphaFunc(UpdateFromFunc):
    def __init__(
        self,
        mobject: Mobject,
        update_function: Callable[[Mobject, float], Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(
            mobject,
            update_function,  # type: ignore[arg-type]
            **kwargs,
        )

    def interpolate_mobject(self, alpha: float) -> None:
        self.update_function(self.mobject, alpha)


class MaintainPositionRelativeTo(MobjectAnimation):
    def __init__(
        self, mobject: Mobject, tracked_mobject: Mobject, **kwargs: Any
    ) -> None:
        self.tracked_mobject = tracked_mobject
        super().__init__(mobject, **kwargs)

    def begin(self) -> None:
        self.diff = op.sub(
            self.mobject.get_center(),
            self.tracked_mobject.get_center(),
        )
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        target = self.tracked_mobject.get_center()
        location = self.mobject.get_center()
        self.mobject.shift(target - location + self.diff)
