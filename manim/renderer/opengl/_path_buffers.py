"""Vertex data shared by the OpenGL path passes (strokes in :mod:`._drawing`, fills
in :mod:`._winding_fill`): the quadratic geometry of a path, and its colors at the
vertices.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from manim.typing import (
        Box3D,
        FloatRGBA_Array,
        IndexArray,
        Point3D_Array,
        QuadraticBezierPoints_Array,
    )

__all__ = ["Geometry", "PathColors", "concatenate", "path_colors", "vertex_colors"]

#: A path's colors: its stop colors, and the start and end of the line they are
#: spaced along (``None`` for one color), as :func:`.paint_colors` gives them.
PathColors: TypeAlias = "tuple[FloatRGBA_Array, Point3D_Array | None]"


class Geometry(NamedTuple):
    """A path's quadratic pieces, with what drawing them needs."""

    version: int
    tolerance: float
    #: Quadratic control points, one row of three per piece.
    quads: QuadraticBezierPoints_Array
    #: For each piece, the index of the first piece of its subpath.
    subpath_start: IndexArray
    box: Box3D


def vertex_colors(
    rgbas: FloatRGBA_Array,
    gradient: Point3D_Array | None,
    points: Point3D_Array,
) -> FloatRGBA_Array:
    """Colors at ``points`` with Cairo's semantics.

    One color fills everything; several are stops of a linear gradient, evenly
    spaced from the gradient's start to its end point.
    """
    if len(rgbas) == 1 or gradient is None:
        return np.broadcast_to(rgbas[0], (len(points), 4))
    start, end = (np.asarray(p, dtype=float) for p in gradient)
    axis = end - start
    length_sq = float(np.dot(axis, axis))
    if length_sq == 0:
        return np.broadcast_to(rgbas[0], (len(points), 4))
    t = np.clip((points - start) @ axis / length_sq, 0, 1) * (len(rgbas) - 1)
    low = np.minimum(t.astype(int), len(rgbas) - 2)
    frac = (t - low)[:, None]
    blended: FloatRGBA_Array = rgbas[low] * (1 - frac) + rgbas[low + 1] * frac
    return blended


def concatenate(
    geometry: Sequence[Geometry],
) -> tuple[QuadraticBezierPoints_Array, IndexArray, IndexArray]:
    """All pieces of several paths, pieces per path and each path's first piece."""
    counts = np.array([len(g.quads) for g in geometry])
    quads = np.concatenate([g.quads for g in geometry])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    return quads, counts, offsets


def path_colors(
    colors: list[PathColors],
    points: Point3D_Array,
    counts: IndexArray,
) -> FloatRGBA_Array:
    """Vertex colors of several paths; ``counts`` vertices per path."""
    first = np.array([rgbas[0] for rgbas, _ in colors])
    result = np.repeat(first, counts, axis=0)
    ends = np.cumsum(counts)
    for (rgbas, gradient), end, count in zip(colors, ends, counts, strict=True):
        if len(rgbas) > 1 and gradient is not None:
            start = end - count
            result[start:end] = vertex_colors(rgbas, gradient, points[start:end])
    return result
