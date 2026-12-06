"""Lights: what lit materials (:class:`~.PbrMaterial`) are shaded by.

A light is a mobject: it is added to a scene, moved, animated and given updaters
like any other, and draws nothing. A frame without lights is not shaded at all: lit
materials show their base color. :class:`.ThreeDScene` has one light,
``scene.light``, which is not in ``scene.mobjects`` (so :meth:`.Scene.clear` and
fading out every mobject leave it); lights added with :meth:`.Scene.add` are
ordinary mobjects of the scene.

Light units follow glTF ``KHR_lights_punctual``: a point light's intensity is in
candela and falls off with the square of the distance, and shading happens in
linear RGB. A white surface facing a light of intensity ``pi * d**2`` at distance
``d`` is fully lit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from manim.constants import (
    DEFAULT_AMBIENT_LIGHT,
    DEFAULT_LIGHT_INTENSITY,
    DEFAULT_LIGHT_POSITION,
    ORIGIN,
)
from manim.mobject.mobject import Mobject
from manim.utils.bezier import interpolate
from manim.utils.color import WHITE, ManimColor, ParsableManimColor
from manim.utils.versioned_fields import CoercedField, Field

if TYPE_CHECKING:
    from typing import Self

    from manim.typing import Point3D, Point3DLike

__all__ = [
    "DEFAULT_AMBIENT_LIGHT",
    "DEFAULT_LIGHT_INTENSITY",
    "DEFAULT_LIGHT_POSITION",
    "PointLight",
]


def _non_negative_float(value: float) -> float:
    """``value`` as a float, at least 0: how intensities are stored."""
    return max(0.0, float(value))


class PointLight(Mobject):
    """A light at a point, shining equally in all directions.

    Parameters
    ----------
    position
        Where the light is.
    color
        Its color.
    intensity
        Its intensity in candela (see :mod:`manim.appearance.light`).

    Examples
    --------
    .. code-block:: python

        class Lit(ThreeDScene):
            def construct(self) -> None:
                self.add(Sphere())
                self.play(self.light.animate.move_to(3 * RIGHT))
    """

    light_color: Field[ManimColor] = Field()
    intensity: Field[float] = CoercedField(_non_negative_float)

    def __init__(
        self,
        position: Point3DLike = ORIGIN,
        color: ParsableManimColor = WHITE,
        intensity: float = DEFAULT_LIGHT_INTENSITY,
        **kwargs: Any,
    ) -> None:
        super().__init__(color=color, **kwargs)
        self.light_color = ManimColor(color)
        self.intensity = intensity
        self.points = np.array([position], dtype=float)

    @property
    def position(self) -> Point3D:
        """Where the light is: :meth:`get_center` (its one point)."""
        return self.get_center()

    def set_color(
        self,
        color: ParsableManimColor = WHITE,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        self.light_color = ManimColor(color)
        return super().set_color(color, alpha, family)

    def get_color(self) -> ManimColor:
        return self.light_color

    def set_intensity(self, intensity: float) -> Self:
        self.intensity = intensity
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        """Dim the light (and, with ``family``, the lights among its submobjects):
        :class:`.FadeOut` turns it off.
        """
        for mob in self.get_family() if family else [self]:
            if isinstance(mob, PointLight):
                mob.intensity = mob.intensity * (1 - darkness)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        """Color and intensity between two lights; the end values themselves at 1."""
        start, end = mobject1, mobject2
        if not (isinstance(start, PointLight) and isinstance(end, PointLight)):
            raise TypeError(
                "A PointLight can only be interpolated between two PointLights, not "
                f"{type(start).__name__} and {type(end).__name__}."
            )
        if alpha >= 1:
            self.light_color, self.intensity = end.light_color, end.intensity
        elif alpha <= 0:
            self.light_color, self.intensity = start.light_color, start.intensity
        else:
            self.light_color = start.light_color.interpolate(end.light_color, alpha)
            self.intensity = interpolate(start.intensity, end.intensity, alpha)
        return self
