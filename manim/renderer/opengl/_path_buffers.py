"""Vertex data shared by the OpenGL path passes (strokes in :mod:`._drawing`, fills
in :mod:`._winding_fill`): the quadratic geometry of a path, and its colors at the
vertices.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

__all__ = ["Geometry", "concatenate", "path_colors", "vertex_colors"]


class Geometry(NamedTuple):
    """A path's quadratic pieces, with what drawing them needs."""

    version: int
    tolerance: float
    #: Quadratic control points, shape (m, 3, 3).
    quads: np.ndarray
    #: For each piece, the index of the first piece of its subpath.
    subpath_start: np.ndarray
    #: Bounding box: (low x, low y, low z, high x, high y, high z).
    box: np.ndarray


def vertex_colors(
    rgbas: np.ndarray,
    gradient: np.ndarray | None,
    points: np.ndarray,
) -> np.ndarray:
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
    return rgbas[low] * (1 - frac) + rgbas[low + 1] * frac


def concatenate(
    geometry: Sequence[Geometry],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pieces of several paths, pieces per path and each path's first piece."""
    counts = np.array([len(g.quads) for g in geometry])
    quads = np.concatenate([g.quads for g in geometry])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    return quads, counts, offsets


def path_colors(
    colors: list[tuple[np.ndarray, np.ndarray | None]],
    points: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """Vertex colors of several paths; ``counts`` vertices per path."""
    first = np.array([rgbas[0] for rgbas, _ in colors])
    result = np.repeat(first, counts, axis=0)
    ends = np.cumsum(counts)
    for (rgbas, gradient), end, count in zip(colors, ends, counts, strict=True):
        if len(rgbas) > 1 and gradient is not None:
            start = end - count
            result[start:end] = vertex_colors(rgbas, gradient, points[start:end])
    return result
