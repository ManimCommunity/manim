"""How the paint of a path snapshot becomes colors, for every renderer.

Renderers draw a paint as stop colors, evenly spaced along a line between two points.
:func:`paint_colors` gives both; :func:`lit_color` gives the one color of a lit
(:class:`~.PbrMaterial`) path's fill.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from manim.constants import OUT
from manim.renderer._lighting import lighting_for, shade
from manim.renderer.protocol import CapabilityError
from manim.renderer.snapshot import RColorField, RLinearGradient, RSolidColor
from manim.utils._path_points import path_anchors

if TYPE_CHECKING:
    from manim.renderer.protocol import CameraState, LightState
    from manim.renderer.snapshot import RNode, RPaint, RPath
    from manim.typing import (
        FloatRGBA_Array,
        Point3D_Array,
        Vector3D,
        Vector3D_Array,
    )

__all__ = [
    "check_paint",
    "check_path_paints",
    "lit_color",
    "paint_colors",
    "shows",
]

#: Relative tolerance below which a path's points count as one plane.
_FLAT_TOLERANCE = 1e-9


def check_paint(paint: RPaint, renderer: str) -> None:
    """Raise :class:`.CapabilityError` unless ``paint`` is a snapshot paint the
    built-in renderers draw (:class:`.RSolidColor`, :class:`.RLinearGradient`,
    :class:`.RColorField`); ``renderer`` names the renderer in the message.

    A :class:`~.Paint` of one's own that resolves to something else needs a
    renderer that draws it.
    """
    if not isinstance(paint, (RSolidColor, RLinearGradient, RColorField)):
        raise CapabilityError(
            f"The {renderer} renderer cannot draw the paint {type(paint).__name__}: "
            "it draws RSolidColor, RLinearGradient and RColorField."
        )


def check_path_paints(path: RPath, renderer: str) -> None:
    """:func:`check_paint` for every paint of ``path``: its fill, its stroke and
    its background stroke, if it has one.
    """
    strokes = (path.stroke, path.background_stroke)
    for paint in (path.fill, *(s.paint for s in strokes if s is not None)):
        check_paint(paint, renderer)


def shows(paint: RPaint) -> bool:
    """Whether ``paint`` is visible anywhere (not fully transparent)."""
    if isinstance(paint, RSolidColor):
        return bool(paint.rgba[3] > 0)
    if isinstance(paint, RColorField):
        return paint.opacity > 0 and bool(np.asarray(paint.grid)[..., 3].max() > 0)
    return bool(paint.rgbas[:, 3].max() > 0)


def paint_colors(
    paint: RPaint, lit: FloatRGBA_Array | None = None
) -> tuple[FloatRGBA_Array, Point3D_Array | None]:
    """The stop colors of ``paint`` and the start and end point of the line they are
    spaced along; ``None`` for one color.

    ``lit`` is the lit stop colors of a path's fill (see :func:`lit_color`), which
    replace the paint's; a gradient keeps its line.
    """
    if lit is not None:
        lit = np.asarray(lit, dtype=float).reshape(-1, 4)
        if isinstance(paint, RLinearGradient):
            return lit, np.array([paint.start, paint.end])
        return lit[:1], None
    if isinstance(paint, RColorField):
        # Renderers sample the field where they draw; this color is not used.
        return np.ones((1, 4)), None
    if isinstance(paint, RSolidColor):
        return np.asarray(paint.rgba).reshape(1, 4), None
    return paint.rgbas, np.array([paint.start, paint.end])


def lit_color(
    node: RNode,
    camera: CameraState,
    lights: Sequence[LightState],
    ambient: tuple[float, float, float],
    renderer: str,
) -> FloatRGBA_Array | None:
    """The stop colors of a lit path's fill, as :func:`paint_colors` takes them:
    each stop is :func:`.shade` d at the center of the path's anchors, with the
    normal of their plane (the plane closest to them, for a path that is not
    flat), two-sided. ``None`` for a path that is not lit (:class:`.UnlitMaterial`,
    fixed in the frame, or no lights) and for a fill with a color field, which
    renderers sample where they draw, as it is. ``renderer`` names the renderer in
    error messages.

    Raises
    ------
    CapabilityError
        For a material other than :class:`.PbrMaterial` and :class:`.UnlitMaterial`.
    """
    path: RPath = node.payload  # type: ignore[assignment]
    lighting = lighting_for(node, path.material, camera, lights, renderer)
    if lighting is None:
        return None
    points = np.asarray(path.points, dtype=float)
    if len(points) == 0 or not shows(path.fill):
        return None
    fill = path.fill
    if isinstance(fill, RColorField):
        return None
    rgbas = np.array(
        fill.rgbas if isinstance(fill, RLinearGradient) else [fill.rgba], dtype=float
    ).reshape(-1, 4)
    anchors = path_anchors(points)
    center = anchors.mean(axis=0)
    normal = _plane_normal(anchors - center)
    rgbas[:, :3] = shade(
        rgbas[:, :3],
        np.broadcast_to(normal, (len(rgbas), 3)),
        np.broadcast_to(center, (len(rgbas), 3)),
        lighting[1],
        lighting[0],
        ambient,
        path.material,
    )
    return rgbas


def _plane_normal(offsets: Vector3D_Array) -> Vector3D:
    """The normal of the plane of points (given relative to their center): for
    points that are not in one plane, of the plane closest to them (least
    squares). Up for points on a line or one point.
    """
    scale = max(float(np.abs(offsets).max()), 1.0)
    if np.ptp(offsets[:, 2]) <= _FLAT_TOLERANCE * scale:
        return OUT.copy()
    _, singular, vt = np.linalg.svd(offsets, full_matrices=False)
    if len(singular) < 3 or singular[1] <= _FLAT_TOLERANCE * scale:
        # On a line: no plane of their own.
        return OUT.copy()
    return vt[-1]
