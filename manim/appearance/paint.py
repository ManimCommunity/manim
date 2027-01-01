"""Paints: how an area or a line of a vectorized mobject is colored.

A paint is an immutable value. :class:`SolidColor` is one color;
:class:`LinearGradient` is evenly spaced color stops along a direction, between the
edges of the mobject's own bounding box. Assign one to a mobject's ``fill``,
``stroke`` or ``background_stroke``, or let :meth:`.VMobject.set_fill` and
:meth:`.VMobject.set_stroke` make it::

    square.fill = LinearGradient([RED, BLUE], direction=RIGHT)
    square.set_fill([RED, BLUE], opacity=1)  # the same, with the default direction

Paints of your own subclass :class:`Paint`: :meth:`Paint.resolve` gives what
renderers draw (a render snapshot paint of :mod:`manim.renderer.snapshot`),
:meth:`Paint.interpolate` animates it, and :meth:`Paint.with_opacity` and
:meth:`Paint.with_colors` change it for :meth:`.VMobject.set_fill`, ``fade`` and
the like. A paint that resolves to the built-in snapshot paints is drawn by every
renderer; renderers raise :class:`~.CapabilityError` for snapshot paints they do
not know.

Paints are values: equal paints (of one class, with equal state) compare and hash
equal, as materials do. A paint keeps its state in slots (``__slots__``) or, for a
class without them, in its ``__dict__``; both count.
A gradient's end points are recomputed from the mobject's current points (its own
bounding box projected on ``direction``); :meth:`.VMobject.rotate` turns the
direction, but on a shape that is not square the end points do not turn rigidly
with it.
"""

from __future__ import annotations

import itertools as it
import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

import numpy as np

from manim.constants import UL
from manim.renderer.snapshot import RColorField, RLinearGradient, RSolidColor
from manim.utils._path_points import path_anchors
from manim.utils.color.core import (
    ManimColor,
    ParsableManimColor,
    _are_color_channels,
    re_hex,
)
from manim.utils.color.manim_colors import BLACK

if TYPE_CHECKING:
    from typing import Self

    import numpy.typing as npt

    from manim.renderer.snapshot import RPaint
    from manim.typing import (
        FloatRGBA,
        FloatRGBA_Array,
        FloatRGBALike_Array,
        FloatRGBLike_Array,
        MatrixMN,
        Point3D,
        Point3D_Array,
        Point3DLike_Array,
        Vector3D,
        Vector3DLike,
    )

__all__ = [
    "ColorField",
    "GridId",
    "LinearGradient",
    "Paint",
    "SolidColor",
    "VertexColors",
    "interpolate_paint",
    "painted",
    "sample_paint",
]

#: Identifies the storage of a :class:`ColorField`'s grid: equal ids, the same colors.
GridId: TypeAlias = int
#: Where the next grid id comes from.
_GRID_IDS = it.count(1)


def _frozen_array(
    array: npt.ArrayLike, shape: tuple[int, ...] | None = None
) -> npt.NDArray[np.float64]:
    """``array`` as a new read-only float64 array, reshaped to ``shape`` if given.

    Paints keep their arrays to themselves this way. Unlike
    :func:`manim.utils.versioned_fields._freeze`, it always copies and converts to
    floats: a paint's colors and points never share storage with what it was given.
    """
    result = np.array(array, dtype=np.float64)
    if shape is not None:
        result = result.reshape(shape)
    result.flags.writeable = False
    return result


class Paint:
    """A coloring of an area or a line; immutable.

    See :mod:`manim.appearance.paint`.
    """

    __slots__ = ("_key",)
    _key: tuple[Any, ...]
    #: State that is not part of the paint's value (caches, process-local ids).
    _not_value: frozenset[str] = frozenset({"_key"})

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable.")

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def _state(self) -> dict[str, Any]:
        """What the paint holds: its slots, of every class, and its ``__dict__``
        if it has one. Equality, hashing, pickling and the play cache read it.
        """
        state: dict[str, Any] = {
            name: getattr(self, name)
            for klass in type(self).__mro__
            for name in getattr(klass, "__slots__", ())
            if name != "_key" and hasattr(self, name)
        }
        state.update(getattr(self, "__dict__", {}))
        return state

    def _value_state(self) -> dict[str, Any]:
        """:meth:`_state` without what is not part of the value."""
        return {
            name: value
            for name, value in self._state().items()
            if name not in self._not_value
        }

    def _value_key(self) -> tuple[Any, ...]:
        """The paint as a hashable value (made once: paints are immutable)."""
        try:
            return self._key
        except AttributeError:
            key = (
                type(self),
                *sorted(
                    (name, _hashable(value))
                    for name, value in self._value_state().items()
                ),
            )
            object.__setattr__(self, "_key", key)
            return key

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Paint):
            return NotImplemented
        return self._value_key() == other._value_key()

    def __hash__(self) -> int:
        return hash(self._value_key())

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild, (type(self), self._state()))

    @property
    def rgbas(self) -> FloatRGBA_Array:
        """The paint as color stops: a read-only float array of RGBA rows (one row
        for a :class:`SolidColor`). What the color and opacity getters of mobjects
        (``get_fill_color``, ``get_fill_opacity``) report.

        Subclasses implement it; a :class:`ColorField` gives its mean color.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no color stops: implement Paint.rgbas."
        )

    @property
    def colors(self) -> list[ManimColor]:
        """The colors of the stops (see :attr:`rgbas`)."""
        return [ManimColor(rgb) for rgb in self.rgbas[:, :3]]

    @property
    def opacities(self) -> npt.NDArray[np.float64]:
        """The opacities of the stops (read-only, see :attr:`rgbas`)."""
        return self.rgbas[:, 3]

    def with_opacity(self, opacity: float | Sequence[float | None]) -> Paint:
        """The paint with ``opacity`` (one for all stops, or one per stop; ``None``
        in a list stands for 0), as :meth:`.VMobject.set_fill`, ``fade`` and
        ``set_opacity`` change it.

        Subclasses implement it; the built-in paints keep their kind (a field its
        grid).
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot change its opacity: implement "
            "Paint.with_opacity."
        )

    def faded(self, darkness: float) -> Paint:
        """Scale each opacity by ``1 - darkness``, preserving the colors."""
        if darkness == 0:
            return self
        return self.with_opacity((self.opacities * (1 - darkness)).tolist())

    def with_colors(self, colors: Sequence[ParsableManimColor | None]) -> Paint:
        """The paint with other ``colors`` (a list of more than one makes a
        gradient; ``None`` stands for black), as :meth:`.VMobject.set_fill` and
        ``set_color`` change it.

        Subclasses implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot change its colors: implement "
            "Paint.with_colors."
        )

    def resolve(self, points: Point3D_Array) -> RPaint:
        """What renderers draw for this paint on a path with ``points`` (its own,
        in the scene): a snapshot paint (:data:`~.RPaint`). Called when the path's
        snapshot is made. For a custom mesh paint, this is called at assignment
        with the vertices or face centers instead of path control points.

        Subclasses override it; the built-in paints resolve to
        :class:`~.RSolidColor`, :class:`~.RLinearGradient` and
        :class:`~.RColorField`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not say what renderers draw: override "
            "Paint.resolve."
        )

    def interpolate(self, end: Paint, alpha: float) -> Paint:
        """The paint at progress ``alpha`` (0 to 1) from this one to ``end``.

        By default it switches to ``end`` when ``alpha`` reaches 1; subclasses
        override it to blend. Called by :func:`interpolate_paint` for ``alpha``
        strictly between 0 and 1 and paints that are not equal.
        """
        return end if alpha >= 1 else self

    def transformed(self, matrix: MatrixMN) -> Paint:
        """The paint carried along by the linear map ``matrix`` (3x3) that moves
        the mobject it paints (rotations, reflections, stretches, applied
        matrices). By default the paint itself: colors without a direction stay.
        """
        return self

    @staticmethod
    def _from_rgbas(
        rgbas: FloatRGBALike_Array, direction: Vector3DLike | None = None
    ) -> Paint:
        """A paint from RGBA rows: one row a :class:`SolidColor`, more a
        :class:`LinearGradient` along ``direction`` (default ``UL``).
        """
        rgbas = _frozen_array(rgbas).reshape(-1, 4)
        if len(rgbas) == 1:
            paint: Paint = object.__new__(SolidColor)
        else:
            paint = object.__new__(LinearGradient)
            object.__setattr__(
                paint,
                "_direction",
                _frozen_array(UL if direction is None else direction, (3,)),
            )
        object.__setattr__(paint, "_rgbas", rgbas)
        return paint


def _opacities_of(opacity: float | Sequence[float | None]) -> npt.NDArray[np.float64]:
    """One opacity or a list of them as floats; ``None`` stands for 0."""
    return np.array(
        [
            0.0 if o is None else o
            for o in np.atleast_1d(np.asarray(opacity, dtype=object))
        ],
        dtype=float,
    )


def _stop_rgba(color: ParsableManimColor | None) -> FloatRGBA:
    """Parse one stop, including float32 arrays and mixed tuples like (1, 0, 0, .5)."""
    if isinstance(color, (list, tuple, np.ndarray)):
        channels = np.asarray(color)
        if channels.dtype.kind == "f":
            color = channels.astype(float, copy=False)
    return ManimColor(color).to_rgba()


def _has_alpha(color: ParsableManimColor | None) -> bool:
    """Opaque ManimColor constants like RED count as RGB, not an opacity reset."""
    if isinstance(color, (list, tuple, np.ndarray)):
        return len(color) == 4 and _are_color_channels(color)
    if isinstance(color, str):
        match = re_hex.search(color)
        return match is not None and len(match.group()) in (4, 8)
    return isinstance(color, ManimColor) and bool(color.to_rgba()[3] != 1)


def _recolor(
    colors: Sequence[ParsableManimColor | None], previous: np.ndarray
) -> FloatRGBA_Array:
    """RGB keeps previous opacity, RGBA supplies its own, stop by stop."""
    rgbas = np.array([_stop_rgba(color) for color in colors], dtype=float)
    supplied = np.array([_has_alpha(color) for color in colors], dtype=bool)
    if not supplied.any():
        return _with_opacities(rgbas, previous)
    if not supplied.all():
        missing = np.linspace(0, 1, len(rgbas))[~supplied]
        rgbas[~supplied, 3] = _sample_stops(previous[:, None], missing)[:, 0]
    return rgbas


def _with_opacities(rgbas: FloatRGBA_Array, opacities: np.ndarray) -> FloatRGBA_Array:
    colors, alphas = _align_stops(rgbas[:, :3], opacities[:, None])
    result = np.empty((max(len(colors), len(alphas)), 4))
    result[:, :3] = colors
    result[:, 3:] = alphas
    return result


class _StopPaint(Paint):
    """A paint of color stops (:class:`SolidColor`, :class:`LinearGradient`): its
    opacities and colors change stop by stop, and more stops than it has make a
    gradient along its direction.
    """

    __slots__ = ("_rgbas",)
    _rgbas: FloatRGBA_Array

    @property
    def rgbas(self) -> FloatRGBA_Array:
        return self._rgbas

    def with_opacity(self, opacity: float | Sequence[float | None]) -> Paint:
        rgbas = _with_opacities(self._rgbas, _opacities_of(opacity))
        return Paint._from_rgbas(rgbas, getattr(self, "_direction", None))

    def with_colors(self, colors: Sequence[ParsableManimColor | None]) -> Paint:
        rgbas = _recolor(colors, self.opacities)
        return Paint._from_rgbas(rgbas, getattr(self, "_direction", None))


class SolidColor(_StopPaint):
    """One color.

    Parameters
    ----------
    color
        The color.
    opacity
        Its opacity, overriding the color's alpha. Defaults to that alpha or 1.
    """

    __slots__ = ()

    def __init__(self, color: ParsableManimColor, opacity: float | None = None) -> None:
        rgba = _stop_rgba(color).copy()
        if opacity is not None:
            rgba[3] = opacity
        object.__setattr__(self, "_rgbas", _frozen_array(rgba, (1, 4)))

    @property
    def color(self) -> ManimColor:
        return ManimColor(self._rgbas[0, :3])

    @property
    def opacity(self) -> float:
        return float(self._rgbas[0, 3])

    def resolve(self, points: Point3D_Array) -> RPaint:
        # One color everywhere: the path's points do not matter.
        return RSolidColor(self._rgbas[0])

    def interpolate(self, end: Paint, alpha: float) -> Paint:
        return _blend_stops(self, end, alpha)

    def __repr__(self) -> str:
        return f"SolidColor({self.color.to_hex()!r}, opacity={self.opacity:g})"


class LinearGradient(_StopPaint):
    """Evenly spaced color stops along ``direction``, from one edge of the
    mobject's own bounding box to the other.

    Parameters
    ----------
    colors
        Two or more colors.
    opacities
        One opacity for all stops, or one per stop. Overrides the colors' alpha.
    direction
        The direction the colors change along.
    """

    __slots__ = ("_direction",)
    _direction: Vector3D

    def __init__(
        self,
        colors: Sequence[ParsableManimColor],
        opacities: float | Sequence[float] | None = None,
        direction: Vector3DLike = UL,
    ) -> None:
        colors = list(colors)
        if len(colors) < 2:
            raise ValueError("A LinearGradient has two or more colors; use SolidColor.")
        rgbas = np.array([_stop_rgba(c) for c in colors], dtype=float)
        if opacities is not None:
            rgbas[:, 3] = opacities
        object.__setattr__(self, "_rgbas", _frozen_array(rgbas))
        object.__setattr__(self, "_direction", _frozen_array(direction, (3,)))

    @property
    def direction(self) -> Vector3D:
        """The direction the colors change along (read-only)."""
        return self._direction

    def with_direction(self, direction: Vector3DLike) -> LinearGradient:
        """The same stops along another direction."""
        return Paint._from_rgbas(self._rgbas, direction)  # type: ignore[return-value]

    def transformed(self, matrix: MatrixMN) -> LinearGradient:
        """The stops along the mapped direction, of the same length (a stretch
        turns the direction, it does not shorten it).
        """
        direction = np.asarray(matrix, dtype=float) @ self._direction
        length = float(np.linalg.norm(direction))
        if length == 0:
            return self
        return self.with_direction(direction * np.linalg.norm(self._direction) / length)

    def resolve(self, points: Point3D_Array) -> RPaint:
        """The stops spaced between the edges of the bounding box of the path's
        anchors along :attr:`direction`.
        """
        start, end = _gradient_ends(self._direction, points)
        return RLinearGradient(start, end, self._rgbas)

    def interpolate(self, end: Paint, alpha: float) -> Paint:
        return _blend_stops(self, end, alpha)

    def __repr__(self) -> str:
        colors = [color.to_hex() for color in self.colors]
        return f"LinearGradient({colors}, direction={self._direction.tolist()})"


def _sample_stops(stops: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Piecewise linear values at fractional positions along the gradient."""
    position = np.clip(t, 0, 1) * (len(stops) - 1)
    low = position.astype(int)
    high = np.minimum(low + 1, len(stops) - 1)
    fraction = (position - low)[:, None]
    return (1 - fraction) * stops[low] + fraction * stops[high]


def _align_stops(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample both gradients on an evenly spaced grid containing both sets of
    knots. Bound the cost for large, relatively prime interval counts.
    """
    if len(a) == len(b) or min(len(a), len(b)) == 1:
        return a, b  # A single stop broadcasts.
    intervals = math.lcm(len(a) - 1, len(b) - 1)
    length = min(intervals + 1, max(4097, len(a), len(b)))
    t = np.linspace(0, 1, length)
    return (
        a if len(a) == length else _sample_stops(a, t),
        b if len(b) == length else _sample_stops(b, t),
    )


def _stretched(array: np.ndarray, length: int) -> np.ndarray:
    """``array`` with its rows repeated to ``length`` rows, keeping their order (as
    ``stretch_array_to_length``).
    """
    current = len(array)
    if current == length:
        return np.array(array)
    indices = (np.arange(length) * current / length).astype(int)
    return np.asarray(array)[indices]


def _gradient_ends(
    direction: Vector3D, points: Point3D_Array
) -> tuple[Point3D, Point3D]:
    """Where a path's gradient starts and ends: the edges of the bounding box of
    its anchors (the first and last point of every curve) along ``direction``.
    """
    if len(points) == 0:
        return np.zeros(3), np.zeros(3)
    anchors = path_anchors(points)
    low, high = anchors.min(axis=0), anchors.max(axis=0)
    center = (low + high) / 2
    offset = (high - low) / 2 * np.asarray(direction, dtype=float)
    return center - offset, center + offset


def interpolate_paint(start: Paint, end: Paint, alpha: float) -> Paint:
    """The paint at ``alpha`` between ``start`` and ``end``: the paints themselves
    at 0 and 1, and ``end`` whenever the two are equal (so that a mobject whose
    paint does not change keeps it, and its version); otherwise
    ``start.interpolate(end, alpha)`` (:meth:`Paint.interpolate`).

    Between two built-in color paints (:class:`SolidColor`, :class:`LinearGradient`)
    colors and opacities blend linearly at common positions along the gradient.
    The common grid includes both sets of stops unless that would need more than
    4096 intervals and more than either input, in which case it approximates
    them on the larger of those grids. Opposite directions are aligned by
    reversing one set of stops; otherwise directions interpolate linearly, a
    :class:`SolidColor` taking the other paint's direction. Two :class:`ColorField`
    paints with the same grid and corners interpolate their opacity. Any other pair
    keeps ``start`` until ``alpha`` reaches 1, where it is ``end``.
    """
    if alpha >= 1 or start == end:
        return end
    if alpha <= 0:
        return start
    return start.interpolate(end, alpha)


def _blend_stops(start: _StopPaint, end: Paint, alpha: float) -> Paint:
    """Between two color-stop paints (:class:`SolidColor`, :class:`LinearGradient`),
    stops and directions blended (see :func:`interpolate_paint`); towards any other
    paint, ``start`` until the end.
    """
    if not isinstance(end, (SolidColor, LinearGradient)):
        return Paint.interpolate(start, end, alpha)
    a, b = start._rgbas, end._rgbas
    d0 = start._direction if isinstance(start, LinearGradient) else None
    d1 = end._direction if isinstance(end, LinearGradient) else None
    if d0 is None:
        direction = d1
    elif d1 is None:
        direction = d0
    else:
        # Reversing both the axis and its stops preserves the gradient and
        # avoids shrinking opposite directions to zero during interpolation.
        if d0 @ d1 < 0 and np.allclose(np.cross(d0, d1), 0):
            d1, b = -d1, b[::-1]
        direction = (1 - alpha) * d0 + alpha * d1
    a, b = _align_stops(a, b)
    return Paint._from_rgbas((1 - alpha) * a + alpha * b, direction)


class VertexColors(Paint):
    """One color per vertex of a mesh (or per face outline), as
    :meth:`.MeshMobject.set_vertex_colors` and the colorings of surfaces give them.
    Only meshes are painted with it: it has no meaning on a path.

    Parameters
    ----------
    rgbas
        RGBA colors, shape ``(n, 4)``, one per vertex.
    """

    __slots__ = ("_rgbas",)
    _rgbas: FloatRGBA_Array

    def __init__(self, rgbas: FloatRGBALike_Array) -> None:
        rgbas = _frozen_array(rgbas)
        if rgbas.ndim != 2 or rgbas.shape[1] != 4:
            raise ValueError("VertexColors takes RGBA rows, shape (n, 4).")
        object.__setattr__(self, "_rgbas", rgbas)

    @property
    def rgbas(self) -> FloatRGBA_Array:
        """The colors, one row per vertex (read-only)."""
        return self._rgbas

    def faded(self, darkness: float) -> VertexColors:
        if darkness == 0:
            return self
        rgbas = self._rgbas.copy()
        rgbas[:, 3] *= 1 - darkness
        return VertexColors(rgbas)

    def with_opacity(self, opacity: float | Sequence[float | None]) -> VertexColors:
        """The same colors with one opacity (of a list, the first)."""
        rgbas = self._rgbas.copy()
        rgbas[:, 3] = _opacities_of(opacity)[0]
        return VertexColors(rgbas)

    def with_colors(self, colors: Sequence[ParsableManimColor | None]) -> Paint:
        """Colors replace the vertex colors: one color (of a list, the first) with
        the most opaque vertex's opacity unless the color supplies its own.
        """
        return Paint._from_rgbas(_recolor(colors[:1], np.array([self.opacities.max()])))

    def resolve(self, points: Point3D_Array) -> RPaint:
        raise TypeError(
            "VertexColors paints meshes only; a path takes a SolidColor, a "
            "LinearGradient or a ColorField."
        )

    def interpolate(self, end: Paint, alpha: float) -> Paint:
        """Towards vertex colors of the same count, the colors blend; otherwise the
        paint switches at the end.
        """
        if isinstance(end, VertexColors) and len(end.rgbas) == len(self._rgbas):
            return VertexColors((1 - alpha) * self._rgbas + alpha * end.rgbas)
        return Paint.interpolate(self, end, alpha)

    def __repr__(self) -> str:
        return f"VertexColors({len(self._rgbas)} colors)"


def painted(
    current: Paint | None,
    color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None,
    opacity: float | Iterable[float] | None,
) -> Paint:
    """``current`` with ``color`` and ``opacity`` changed, as ``set_fill`` and
    ``set_stroke`` change paths and meshes.

    ``color`` may be a paint (taken as it is), one color or a list (a gradient,
    along ``current``'s direction); ``None`` keeps the colors. ``opacity`` (one or
    a list) overrides embedded alpha. Without it, RGBA supplies the opacity
    and RGB keeps the existing one. The paint itself changes
    (:meth:`Paint.with_colors`, :meth:`Paint.with_opacity`): a field keeps its grid
    when only the opacity changes, a paint of one's own stays one.
    """
    opacities: float | Sequence[float | None] | None
    if isinstance(opacity, np.ndarray) and opacity.ndim == 0:
        opacities = float(opacity)
    elif isinstance(opacity, Iterable):
        opacities = list(opacity)
    else:
        opacities = opacity
    if isinstance(color, Paint):
        return color if opacities is None else color.with_opacity(opacities)
    paint = _TRANSPARENT_BLACK if current is None else current
    if color is not None:
        paint = paint.with_colors(_color_list(color))
    if opacities is not None:
        paint = paint.with_opacity(opacities)
    return paint


def sample_paint(paint: Paint, points: Point3D_Array) -> FloatRGBA_Array:
    """The colors of ``paint`` at ``points`` (a mesh's vertices or face middles),
    one RGBA row each: a solid color everywhere; a gradient along its direction
    between the ends of the points' bounding box, as on a path; a color field
    where it is; vertex colors as they are (resized to the points).
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if isinstance(paint, VertexColors):
        rgbas = paint.rgbas
        return np.asarray(
            rgbas if len(rgbas) == len(points) else _stretched(rgbas, len(points))
        )
    if not len(points):
        return np.empty((0, 4))
    resolved: RPaint
    if isinstance(paint, LinearGradient):
        # Mesh positions are all samples, not cubic controls with handles.
        low, high = points.min(axis=0), points.max(axis=0)
        center, offset = (low + high) / 2, (high - low) / 2 * paint.direction
        resolved = RLinearGradient(center - offset, center + offset, paint.rgbas)
    else:
        resolved = paint.resolve(points)
    if isinstance(resolved, RSolidColor):
        return np.repeat(np.asarray(resolved.rgba)[None, :], len(points), axis=0)
    if isinstance(resolved, RColorField):
        return _sample_field(resolved, points)
    if isinstance(resolved, RLinearGradient):
        axis = resolved.end - resolved.start
        length = float(axis @ axis)
        t = (
            (points - resolved.start) @ axis / length
            if length > 0
            else np.zeros(len(points))
        )
        return _sample_stops(resolved.rgbas, t)
    raise TypeError(
        f"Cannot sample {type(paint).__name__} on a mesh: resolve() returned "
        f"{type(resolved).__name__}, not a supported snapshot paint."
    )


def _sample_field(field: RColorField, points: Point3D_Array) -> FloatRGBA_Array:
    rows, columns = field.grid.shape[:2]
    upper_left, upper_right, lower_left = field.corners
    eu, ev = upper_right - upper_left, lower_left - upper_left
    offset = points - upper_left
    u = offset @ eu / (eu @ eu)
    v = offset @ ev / (ev @ ev)
    x = np.clip(u * columns - 0.5, 0, columns - 1)
    y = np.clip(v * rows - 0.5, 0, rows - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, columns - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    premultiplied = np.array(field.grid)
    premultiplied[..., :3] *= premultiplied[..., 3:4]
    top = premultiplied[y0, x0] * (1 - fx) + premultiplied[y0, x1] * fx
    bottom = premultiplied[y1, x0] * (1 - fx) + premultiplied[y1, x1] * fx
    out = top * (1 - fy) + bottom * fy
    alpha = out[:, 3:4]
    rgb = np.where(alpha > 0, out[:, :3] / np.where(alpha > 0, alpha, 1), 0.0)
    return np.concatenate([rgb, alpha * field.opacity], axis=1)


class ColorField(Paint):
    """Colors that lie in the scene, not on the mobject: a grid of RGBA colors
    and where it is. A mobject painted with a field shows the field's color
    wherever it is drawn, so moving, trimming or transforming it shows other
    colors (as stream lines flowing through a colored vector field).

    Parameters
    ----------
    grid
        RGBA colors, shape ``(rows, columns, 4)``, floats in ``[0, 1]``,
        straight (not premultiplied) alpha, sRGB; row 0 is the top.
    corners
        Three scene points: the upper left, upper right and lower left corner of
        the grid's outer edges. Texel ``(i, j)`` is centred at
        ``((j + 0.5) / columns, (i + 0.5) / rows)`` between them.
    opacity
        Multiplies the grid's alpha.

    Notes
    -----
    The color at a scene point: its position in the plane of the corners
    (projected orthogonally onto it), clamped to the outermost texel centres,
    bilinear interpolation of premultiplied colors, then unpremultiplied and the
    alpha times ``opacity`` (:meth:`sample`). Renderers sample where they draw.
    The Cairo and OpenGL renderers draw fields in the frame's plane under a flat
    camera, and raise :class:`~.CapabilityError` otherwise, and for mobjects fixed
    in the frame or with a fixed orientation.
    """

    __slots__ = ("_corners", "_grid", "_grid_id", "_opacity")
    # Equal grids are equal fields, whatever storage they have.
    _not_value = frozenset({"_key", "_grid_id"})
    _grid: npt.NDArray[np.float64]
    _corners: Point3D_Array
    _opacity: float
    _grid_id: GridId

    def __init__(
        self,
        grid: npt.ArrayLike,
        corners: Point3DLike_Array,
        opacity: float = 1.0,
    ) -> None:
        grid = _frozen_array(grid)
        if grid.ndim != 3 or grid.shape[2] != 4 or min(grid.shape[:2]) < 1:
            raise ValueError("A ColorField's grid has shape (rows, columns, 4).")
        corners = _frozen_array(corners, (3, 3))
        object.__setattr__(self, "_grid", grid)
        object.__setattr__(self, "_corners", corners)
        object.__setattr__(self, "_opacity", float(opacity))
        object.__setattr__(self, "_grid_id", next(_GRID_IDS))

    @classmethod
    @overload
    def from_function(
        cls,
        func: Callable[[Point3D], ParsableManimColor | npt.ArrayLike],
        x_range: Sequence[float],
        y_range: Sequence[float],
        resolution: tuple[int, int],
        *,
        vectorized: Literal[False] = False,
        z: float = 0.0,
        opacity: float = 1.0,
    ) -> Self: ...

    @classmethod
    @overload
    def from_function(
        cls,
        func: Callable[[Point3D_Array], FloatRGBLike_Array | FloatRGBALike_Array],
        x_range: Sequence[float],
        y_range: Sequence[float],
        resolution: tuple[int, int],
        *,
        vectorized: Literal[True],
        z: float = 0.0,
        opacity: float = 1.0,
    ) -> Self: ...

    @classmethod
    def from_function(
        cls,
        func: Callable[[Point3D], ParsableManimColor | npt.ArrayLike]
        | Callable[[Point3D_Array], FloatRGBLike_Array | FloatRGBALike_Array],
        x_range: Sequence[float],
        y_range: Sequence[float],
        resolution: tuple[int, int],
        *,
        vectorized: bool = False,
        z: float = 0.0,
        opacity: float = 1.0,
    ) -> Self:
        """A field in the plane ``z`` over ``x_range`` x ``y_range``, sampled at
        the centers of ``resolution`` = (columns, rows) texels.

        ``func`` takes one point and returns one RGB or RGBA color (floats in
        ``[0, 1]``, or anything :class:`.ManimColor` takes); with ``vectorized``,
        it takes an ``(n, 3)`` array and returns ``(n, 3)`` or ``(n, 4)`` floats.
        """
        columns, rows = (int(n) for n in resolution)
        if columns < 1 or rows < 1:
            raise ValueError("A ColorField has at least one texel.")
        x0, x1 = float(x_range[0]), float(x_range[1])
        y0, y1 = float(y_range[0]), float(y_range[1])
        xs = x0 + (np.arange(columns) + 0.5) * (x1 - x0) / columns
        ys = y1 - (np.arange(rows) + 0.5) * (y1 - y0) / rows
        gx, gy = np.meshgrid(xs, ys)
        points = np.stack([gx, gy, np.full_like(gx, z)], axis=-1).reshape(-1, 3)
        if vectorized:
            colors = np.asarray(func(points), dtype=float)
        else:
            colors = np.array([_rgba_of(func(point)) for point in points])
        if colors.shape[1] == 3:
            colors = np.column_stack([colors, np.ones(len(colors))])
        return cls(
            colors.reshape(rows, columns, 4),
            [(x0, y1, z), (x1, y1, z), (x0, y0, z)],
            opacity,
        )

    @property
    def grid(self) -> npt.NDArray[np.float64]:
        """The colors (read-only), shape ``(rows, columns, 4)``."""
        return self._grid

    @property
    def corners(self) -> Point3D_Array:
        """Upper left, upper right and lower left corner (read-only)."""
        return self._corners

    @property
    def opacity(self) -> float:
        """Multiplies the grid's alpha: what :meth:`with_opacity` sets."""
        return self._opacity

    @property
    def rgbas(self) -> FloatRGBA_Array:
        """One stop: the grid's mean color, and :attr:`opacity` (the opacity that
        :meth:`with_opacity` sets, so that fading by a factor scales it once).
        """
        mean = self._grid.reshape(-1, 4).mean(axis=0)
        return _frozen_array(np.r_[mean[:3], self._opacity], (1, 4))

    @property
    def grid_id(self) -> GridId:
        """Identifies the grid's storage: equal ids, the same colors."""
        return self._grid_id

    def with_opacity(self, opacity: float | Sequence[float | None]) -> ColorField:
        """The same grid and placement with another ``opacity`` (of a list, the
        first; ``None`` for 0).
        """
        value = float(_opacities_of(opacity)[0])
        field = object.__new__(ColorField)
        for name in ("_grid", "_corners", "_grid_id"):
            object.__setattr__(field, name, getattr(self, name))
        object.__setattr__(field, "_opacity", value)
        return field

    def with_colors(self, colors: Sequence[ParsableManimColor | None]) -> Paint:
        """RGB keeps the field opacity; RGBA supplies its own."""
        return Paint._from_rgbas(_recolor(colors, np.array([self._opacity])))

    def same_grid(self, other: object) -> bool:
        """Whether ``other`` is a field with this grid (the same colors, in this
        storage or another) and placement.
        """
        return (
            isinstance(other, ColorField)
            and np.array_equal(other._corners, self._corners)
            and (
                other._grid_id == self._grid_id
                or np.array_equal(other._grid, self._grid)
            )
        )

    def sample(self, points: Point3DLike_Array) -> FloatRGBA_Array:
        """RGBA (straight alpha) at scene points: the reference every renderer
        follows.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        return _sample_field(self.resolve(points), points)

    def resolve(self, points: Point3D_Array) -> RColorField:
        # The grid is placed by its corners, not by the path's points.
        return RColorField(self._grid, self._corners, self._opacity, self._grid_id)

    def interpolate(self, end: Paint, alpha: float) -> Paint:
        """Towards a field on the same grid, the opacity fades; towards any other
        paint, the field stays until the end.
        """
        if isinstance(end, ColorField) and self.same_grid(end):
            return self.with_opacity((1 - alpha) * self._opacity + alpha * end.opacity)
        return Paint.interpolate(self, end, alpha)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            ColorField,
            (np.array(self._grid), np.array(self._corners), self._opacity),
        )

    def __repr__(self) -> str:
        rows, columns = self._grid.shape[:2]
        return f"ColorField({rows}x{columns}, opacity={self._opacity:g})"


def _rebuild(cls: type[Paint], state: dict[str, Any]) -> Paint:
    """A paint of ``cls`` holding ``state`` (unpickling, see :meth:`Paint._state`)."""
    paint = object.__new__(cls)
    for name, value in state.items():
        # Pickle may restore even a read-only array as writable. Own the
        # storage again without changing the dtype of a custom paint.
        if isinstance(value, np.ndarray):
            value = value.copy()
            value.flags.writeable = False
        object.__setattr__(paint, name, value)
    return paint


def _hashable(value: Any) -> Any:
    """``value`` as something hashable that compares as the value: arrays by
    shape, type and content.
    """
    if isinstance(value, np.ndarray):
        return (value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(item) for item in value)
    return value


def _color_list(
    color: ParsableManimColor | Iterable[ParsableManimColor],
) -> list[ParsableManimColor]:
    """``color`` as a list of colors: one color is a list of one."""
    if isinstance(color, (str, ManimColor, int, np.integer)):
        return [color]
    if isinstance(color, (tuple, list, np.ndarray)) and _are_color_channels(color):
        return [color]
    return list(color)


def _rgba_of(color: ParsableManimColor | npt.ArrayLike) -> FloatRGBA:
    if isinstance(color, (str, ManimColor, int, np.integer)):
        return np.asarray(ManimColor(color).to_rgba(), dtype=float)
    array = np.asarray(color, dtype=float).reshape(-1)
    return array if len(array) == 4 else np.r_[array[:3], 1.0]


#: What :func:`painted` starts from without a paint.
_TRANSPARENT_BLACK = SolidColor(BLACK, 0.0)
