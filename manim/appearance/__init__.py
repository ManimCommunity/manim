"""How mobjects look: the paints of their areas and lines, and their materials.
Lights are mobjects (:mod:`manim.mobject.light`); the defaults of lighting are
listed here too.

The names listed here can be imported from :mod:`manim.appearance` directly (and
from ``manim``).

Modules
=======

.. autosummary::
    :toctree: ../reference

    ~material
    ~paint
"""

from __future__ import annotations

from manim.appearance.material import (
    Material,
    PbrMaterial,
    UnlitMaterial,
    interpolate_material,
)
from manim.appearance.paint import (
    ColorField,
    GridId,
    LinearGradient,
    Paint,
    SolidColor,
    VertexColors,
    interpolate_paint,
    painted,
    sample_paint,
)
from manim.constants import (
    DEFAULT_AMBIENT_LIGHT,
    DEFAULT_LIGHT_INTENSITY,
    DEFAULT_LIGHT_POSITION,
)

__all__ = [
    "DEFAULT_AMBIENT_LIGHT",
    "DEFAULT_LIGHT_INTENSITY",
    "DEFAULT_LIGHT_POSITION",
    "ColorField",
    "GridId",
    "LinearGradient",
    "Material",
    "Paint",
    "PbrMaterial",
    "SolidColor",
    "UnlitMaterial",
    "VertexColors",
    "interpolate_material",
    "interpolate_paint",
    "painted",
    "sample_paint",
]
