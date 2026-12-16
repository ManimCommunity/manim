"""How a surface responds to light.

A mobject's material says whether and how it is lit. Its color comes from the mobject
(its fill or stroke); the material adds how light falls on it. Materials are immutable
values: compare them with ``==``, and assign a new one to change a mobject's material.

.. note::

    Mobjects cannot be given a material yet; renderers only use materials internally.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

__all__ = [
    "Material",
    "PbrMaterial",
    "UnlitMaterial",
]


@dataclass(frozen=True, slots=True)
class UnlitMaterial:
    """Not lit: drawn in its own color, whatever lights there are."""


@dataclass(frozen=True, slots=True, init=False)
class PbrMaterial:
    """Lit as a physically based surface (glTF 2.0 metallic-roughness).

    Parameters
    ----------
    roughness
        From 0 (smooth: sharp highlights) to 1 (rough: no highlights).
    metallic
        From 0 (a dielectric, like plastic or paint) to 1 (a metal, whose reflections
        take its color).
    emissive
        Light the surface emits itself, as linear RGB components that are not
        negative; black by default.
    """

    roughness: float
    metallic: float
    emissive: tuple[float, float, float]

    def __init__(
        self,
        roughness: float = 0.5,
        metallic: float = 0.0,
        emissive: Iterable[float] = (0.0, 0.0, 0.0),
    ) -> None:
        # emissive is stored as a tuple of floats, so that materials compare and
        # hash by value also when it is given as a list or an array
        # (``color.to_rgb()``).
        red, green, blue = (float(c) for c in emissive)
        object.__setattr__(self, "roughness", roughness)
        object.__setattr__(self, "metallic", metallic)
        object.__setattr__(self, "emissive", (red, green, blue))


Material: TypeAlias = UnlitMaterial | PbrMaterial
