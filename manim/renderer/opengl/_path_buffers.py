"""Vertex and paint data shared by the OpenGL stroke and winding fill passes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import numpy as np

if TYPE_CHECKING:
    import moderngl

    from manim.renderer.opengl._drawing import DrawTarget
    from manim.typing import (
        Box3D,
        FloatRGBA_Array,
        IndexArray,
        Point3D_Array,
        QuadraticBezierPoints_Array,
        Vector3D,
        VertexArray,
    )

__all__ = ["Geometry", "GradientTable", "PathColors", "PathPaints", "concatenate"]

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
    #: Translation already applied to the geometry for a fixed orientation.
    shift: Vector3D | None = None


def concatenate(
    geometry: Sequence[Geometry],
) -> tuple[QuadraticBezierPoints_Array, IndexArray, IndexArray]:
    """All pieces of several paths, pieces per path and each path's first piece."""
    counts = np.array([len(g.quads) for g in geometry])
    quads = np.concatenate([g.quads for g in geometry])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    return quads, counts, offsets


class PathPaints:
    """One draw's solid colors and optional gradient table (see gradient.glsl).

    A gradient occupies one header texel followed by its RGBA stops. The header
    maps fragment coordinates to a position on the projected gradient line, as
    Cairo does. Paths can share a draw regardless of the number of stops.
    """

    def __init__(
        self, target: DrawTarget, geometry: Sequence[Geometry], colors: list[PathColors]
    ) -> None:
        self.colors = np.array([rgbas[0] for rgbas, _ in colors])
        self.offsets = np.zeros(len(colors), dtype=np.float32)
        self.table: list[np.ndarray] = []
        offset = 0
        for i, (rgbas, ends) in enumerate(colors):
            if ends is None or len(rgbas) == 1:
                continue
            shift = geometry[i].shift
            if shift is not None:
                ends = ends + shift
            view = target.view
            points = (ends - view.center) @ view.rotation.T
            depth = view.focal_distance - points[:, 2:3]
            if np.any(depth <= 0):
                continue
            projected = points[:, :2] * (view.focal_distance / depth)
            size = np.asarray(target.size)
            start, end = (projected / view.frame_shape + 0.5) * size
            axis = end - start
            length_sq = axis @ axis
            if length_sq == 0:
                continue
            line = axis / length_sq
            header = np.array([[*line, -start @ line, len(rgbas) - 1]])
            self.table.extend((header, rgbas))
            self.offsets[i] = offset + 1  # Zero denotes a solid color.
            offset += 1 + len(rgbas)

    def write(self, vertices: VertexArray, counts: IndexArray) -> None:
        """Repeat each path's paint for its vertices."""
        vertices["color"] = np.repeat(self.colors, counts, axis=0)
        vertices["gradient"] = np.repeat(self.offsets, counts)


class GradientTable:
    """One scratch texture per drawing context, shared by fills and strokes."""

    def __init__(self) -> None:
        self.texture: moderngl.Texture | None = None

    def bind(self, context: moderngl.Context, paints: PathPaints) -> int:
        """Bind a valid sampler even on solid-only draws, without uploading."""
        unit = 2
        if paints.table:
            data = np.concatenate(paints.table, dtype=np.float32)
            width = min(len(data), context.info["GL_MAX_TEXTURE_SIZE"])
            height = (len(data) + width - 1) // width
            data.resize((height, width, 4))
            if self.texture is None or self.texture.size != (width, height):
                self.release()
                self.texture = context.texture((width, height), 4, dtype="f4")
            self.texture.write(data)
        elif self.texture is None:
            self.texture = context.texture((1, 1), 4, dtype="f4")
        self.texture.use(unit)
        return unit

    def release(self) -> None:
        if self.texture is not None:
            self.texture.release()
            self.texture = None
