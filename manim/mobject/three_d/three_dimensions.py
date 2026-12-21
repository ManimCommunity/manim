"""Three-dimensional mobjects."""

from __future__ import annotations

__all__ = [
    "ThreeDVMobject",
    "Surface",
    "Sphere",
    "Dot3D",
    "Cube",
    "Prism",
    "Cone",
    "Arrow3D",
    "Cylinder",
    "Line3D",
    "Torus",
]

import itertools as it
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, cast

import numpy as np

from manim._config import logger
from manim.appearance.material import Material, PbrMaterial
from manim.constants import *
from manim.mobject.mobject import *
from manim.mobject.three_d.mesh import MeshMobject, PolygonFace
from manim.mobject.types.vectorized_mobject import VectorizedPoint, VGroup, VMobject
from manim.utils.color import (
    BLUE,
    BLUE_D,
    BLUE_E,
    LIGHT_GREY,
    WHITE,
    ManimColor,
    ParsableManimColor,
    color_to_rgba,
)
from manim.utils.space_ops import normalize, perpendicular_bisector, z_to_vector

if TYPE_CHECKING:
    from manim.mobject.graphing.coordinate_systems import CoordinateSystem
    from manim.typing import (
        FloatRGBA_Array,
        Point3D,
        Point3D_Array,
        Point3DGrid,
        Point3DLike,
        Vector3D,
        Vector3DLike,
    )


class ThreeDVMobject(VMobject):
    u_index: int
    v_index: int
    u1: float
    u2: float
    v1: float
    v2: float

    def __init__(
        self,
        material: Material | None = None,
        sort_by_depth: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            material=PbrMaterial() if material is None else material,
            sort_by_depth=sort_by_depth,
            **kwargs,
        )


T = TypeVar("T")


def _pair(values: Sequence[T], name: str) -> tuple[T, T]:
    """``values`` as a pair; raises if it does not have two entries."""
    if len(values) != 2:
        raise ValueError(f"{name} needs two values, not {len(values)}: {values!r}")
    return values[0], values[1]


class Surface(MeshMobject):
    """A parametric surface: smooth, in one color, without outlines by default.

    The surface is a :class:`.MeshMobject` lit by the scene's lights
    (:mod:`manim.mobject.light`) through its ``material`` (``PbrMaterial()`` by
    default).
    Neighbouring faces share corners, so the surface is lit smoothly and colors
    given per point (:meth:`set_fill_by_value`) blend across faces. With
    ``flat=True`` or ``checkerboard_colors``, each face has its own corners
    and is lit flat. Set ``stroke_width`` to outline the faces.

    Parameters
    ----------
    func
        Maps parameters ``(u, v)`` to a point in space.
    u_range
        The range of the ``u`` variable: ``(u_min, u_max)``.
    v_range
        The range of the ``v`` variable: ``(v_min, v_max)``.
    resolution
        Number of steps in ``u`` and ``v``, or one integer for both.
        For example, ``(2, 3)`` gives six quadrilateral faces.
    fill_color
        The color of the :class:`Surface`. Ignored if ``checkerboard_colors``
        is set.
    fill_opacity
        The opacity of the :class:`Surface`, from 0 being fully transparent
        to 1 being fully opaque. Defaults to the color's alpha, or 1.
    checkerboard_colors
        The colors of alternating faces, for example ``[BLUE_D, BLUE_E]``, or
        ``False`` (the default) for ``fill_color`` throughout.
    stroke_color
        Color of the outline of each face of :class:`Surface`.
    stroke_width
        Width of the outline of each face of :class:`Surface`; 0 (the default)
        for no outlines.
    stroke_opacity
        Opacity of the outline of each face of :class:`Surface`.
    flat
        Give each quad its own vertices for flat shading and per-face colors.
        A checkerboard implies this setting.
    color
        Fill color. Overrides ``fill_color`` when supplied.
    opacity
        Fill opacity, used when ``fill_opacity`` is omitted.
    kwargs
        Further arguments of :class:`.MeshMobject`, such as ``material``,
        ``depth_test`` and ``texture``. On a texture, ``u`` runs left to right
        across the image and ``v`` bottom to top.

    Examples
    --------
    .. manim:: ParaSurface
        :save_last_frame:

        class ParaSurface(ThreeDScene):
            def func(self, u, v):
                return np.array([np.cos(u) * np.cos(v), np.cos(u) * np.sin(v), u])

            def construct(self):
                axes = ThreeDAxes(x_range=[-4,4], x_length=8)
                surface = Surface(
                    lambda u, v: axes.c2p(*self.func(u, v)),
                    u_range=[-PI, PI],
                    v_range=[0, TAU],
                    resolution=8,
                )
                self.set_camera_orientation(theta=70 * DEGREES, phi=75 * DEGREES)
                self.add(axes, surface)
    """

    def __init__(
        self,
        func: Callable[[float, float], Point3DLike],
        u_range: Sequence[float] = (0, 1),
        v_range: Sequence[float] = (0, 1),
        resolution: int | Sequence[int] = 32,
        fill_color: ParsableManimColor = BLUE_D,
        fill_opacity: float | None = None,
        checkerboard_colors: Iterable[ParsableManimColor] | Literal[False] = False,
        stroke_color: ParsableManimColor = LIGHT_GREY,
        stroke_width: float = 0,
        stroke_opacity: float | None = None,
        *,
        flat: bool = False,
        color: ParsableManimColor | None = None,
        opacity: float | None = None,
        **kwargs: Any,
    ) -> None:
        for name in ("points", "triangles", "uvs"):
            if name in kwargs:
                raise TypeError(f"Surface generates its own {name}.")
        self.func = func
        self.u_range: tuple[float, float] = _pair(u_range, "u_range")
        self.v_range: tuple[float, float] = _pair(v_range, "v_range")
        self.resolution: tuple[int, int] = (
            (resolution, resolution)
            if isinstance(resolution, int)
            else _pair(resolution, "resolution")
        )
        self.checkerboard_colors: list[ManimColor] | Literal[False] = (
            False
            if checkerboard_colors is False
            else [ManimColor(c) for c in checkerboard_colors]
        )
        self.flat = flat or bool(self.checkerboard_colors)
        super().__init__(
            color=color if color is not None else fill_color,
            opacity=fill_opacity if fill_opacity is not None else opacity,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
            **kwargs,
        )
        if self.checkerboard_colors:
            self.set_fill_by_checkerboard(*self.checkerboard_colors)

    def set_color(
        self,
        color: ParsableManimColor = BLUE_D,
        alpha: float | None = None,
        family: bool = True,
    ) -> Self:
        """Color the faces and their outlines."""
        super().set_color(color, alpha, family)
        return self.set_stroke(color)

    def _become(self, mobject: Mobject, *, match_style: bool) -> None:
        if not isinstance(mobject, Surface):
            raise TypeError("A parametric surface can only become another surface.")
        super()._become(mobject, match_style=match_style)
        if match_style:
            self.resolution = mobject.resolution
            self.flat = mobject.flat
            self.u_range = mobject.u_range
            self.v_range = mobject.v_range
            self.checkerboard_colors = (
                list(mobject.checkerboard_colors)
                if mobject.checkerboard_colors
                else False
            )

    def generate_points(self) -> Self:
        nu, nv = self.resolution
        us = np.linspace(*self.u_range, nu + 1)
        vs = np.linspace(*self.v_range, nv + 1)
        grid = np.array([[self.func(u, v) for v in vs] for u in us], dtype=float)
        return self._build(grid)

    def _build(self, grid: Point3DGrid) -> Self:
        """Make the mesh through ``grid``, the points at the corners of the parameter
        grid (shape ``(nu + 1, nv + 1, 3)``): smooth, or with :attr:`flat` quads.
        """
        nu, nv = self.resolution
        us = np.linspace(*self.u_range, nu + 1)
        vs = np.linspace(*self.v_range, nv + 1)
        uv = np.stack(np.meshgrid(us, vs, indexing="ij"), axis=-1)
        if self.flat:
            # Four vertices per quad: (u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1).
            quads = [(i, j) for i in range(nu) for j in range(nv)]
            corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
            points = np.array(
                [grid[i + di, j + dj] for i, j in quads for di, dj in corners]
            )
            params = np.array(
                [uv[i + di, j + dj] for i, j in quads for di, dj in corners]
            )
            base = 4 * np.arange(len(quads))[:, None]
            triangles = np.concatenate(
                (base + [0, 1, 2], base + [1, 3, 2]), axis=1
            ).reshape(-1, 3)
            faces = base + [0, 1, 3, 2]
        else:
            points = grid.reshape(-1, 3)
            params = uv.reshape(-1, 2)
            index = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
            a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
            c, d = index[:-1, 1:].ravel(), index[1:, 1:].ravel()
            # Two triangles per quad, in order, so that a quad's triangles stay
            # together when part of the surface is shown.
            triangles = np.stack((a, b, c, b, d, c), axis=1).reshape(-1, 3)
            faces = np.stack((a, b, d, c), axis=1)
        self.points = points
        self.triangles = triangles
        self.faces = faces
        if len(self.texture):
            u0, u1 = self.u_range
            v0, v1 = self.v_range
            self.uvs = np.stack(
                ((params[:, 0] - u0) / (u1 - u0), 1 - (params[:, 1] - v0) / (v1 - v0)),
                axis=1,
            )
        return self

    def set_fill_by_checkerboard(
        self, *colors: ParsableManimColor, opacity: float | None = None
    ) -> Self:
        """Color the quads alternately with ``colors`` (default: two blues).

        A smooth surface gets :attr:`flat` quads through its current points.
        """
        if not self.flat:
            # From the surface as it is now (it may have been moved or deformed),
            # not from ``func``.
            grid = self._grid()
            self.flat = True
            self._build(grid)
        colors = colors or (BLUE_D, BLUE_E)
        alpha = self.rgbas[:, 3].max() if opacity is None else opacity
        nu, nv = self.resolution
        pattern = [
            color_to_rgba(colors[(i + j) % len(colors)], alpha)
            for i, j in it.product(range(nu), range(nv))
        ]
        return self.set_face_colors(pattern)

    def pointwise_become_partial(self, mobject: Mobject, a: float, b: float) -> Self:
        """Show the part of ``mobject`` from proportion ``a`` to ``b``.

        On a smooth surface the interval runs along ``v``. Points outside it
        move onto its edges, keeping the same triangles. Flat surfaces reveal
        triangles in order, as in :meth:`.MeshMobject.pointwise_become_partial`.
        """
        if not isinstance(mobject, Surface):
            raise TypeError("A partial surface requires a Surface.")
        if mobject.flat:
            return super().pointwise_become_partial(mobject, a, b)
        nu, nv = mobject.resolution
        grid = mobject.points.reshape(nu + 1, nv + 1, 3).copy()
        low, high = a * nv, b * nv
        for bound, side in ((low, "low"), (high, "high")):
            index = min(int(bound), nv - 1)
            residue = bound - index
            edge = (1 - residue) * grid[:, index] + residue * grid[:, index + 1]
            if side == "low":
                grid[:, : index + 1] = edge[:, None]
            else:
                grid[:, index + 1 :] = edge[:, None]
        self.points = grid.reshape(-1, 3)
        self.triangles = mobject.triangles
        self.faces = mobject.faces
        return self

    def get_wireframe(
        self, color: ParsableManimColor = LIGHT_GREY, stroke_width: float = 1
    ) -> VGroup:
        """The parameter lines of constant ``u`` and ``v``, through the surface's
        current points.
        """
        grid = self._grid()
        lines = VGroup()
        for line in (*grid, *grid.transpose(1, 0, 2)):
            lines.add(VMobject().set_points_as_corners(line))
        return lines.set_stroke(color, stroke_width)

    def _grid(self) -> Point3DGrid:
        """The surface's current points at the corners of its parameter grid, shape
        ``(nu + 1, nv + 1, 3)``.

        A :attr:`flat` surface has every inner grid point four times, once per
        quad around it: the point is taken from the quad it is the first corner
        of (from the last quads along the far edges).
        """
        nu, nv = self.resolution
        points = self.points
        if not self.flat and len(points) == (nu + 1) * (nv + 1):
            return points.reshape(nu + 1, nv + 1, 3)
        if self.flat and len(points) == 4 * nu * nv:
            quads = points.reshape(nu, nv, 4, 3)
            grid = np.empty((nu + 1, nv + 1, 3))
            grid[:nu, :nv] = quads[:, :, 0]
            grid[nu, :nv] = quads[-1, :, 1]
            grid[:nu, nv] = quads[:, -1, 2]
            grid[nu, nv] = quads[-1, -1, 3]
            return grid
        raise ValueError(
            f"The {len(points)} points of the surface are not those of a "
            f"{'flat' if self.flat else 'smooth'} surface of resolution "
            f"{self.resolution}."
        )

    def _face_middles(self) -> Point3D_Array:
        """For each face, the point halfway around its outline: where
        :meth:`set_fill_by_value` takes its value. Subclasses may take it elsewhere.
        """
        corners = self.points[self.get_faces()]
        sides = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        ends = np.cumsum(sides, axis=1)
        halfway = ends[:, -1:] / 2
        side = np.minimum((ends < halfway).sum(axis=1), corners.shape[1] - 1)
        rows = np.arange(len(corners))
        start = corners[rows, side]
        end = corners[rows, (side + 1) % corners.shape[1]]
        before = np.where(side > 0, ends[rows, side - 1], 0)
        t = (halfway[:, 0] - before) / np.where(
            sides[rows, side] > 0, sides[rows, side], 1
        )
        return start + (end - start) * t[:, None]

    def make_cap(self, radius: float) -> Surface:
        """A disc of ``radius`` around the origin in the xy-plane, as a cap of this
        surface (the base of a :class:`Cone`, the ends of a :class:`Cylinder`): its
        color, opacity and material, as many sectors as the surface has steps in
        ``v``, and no outlines. Subclasses can override it for other caps.
        """
        return Surface(
            lambda r, angle: np.array([r * np.cos(angle), r * np.sin(angle), 0.0]),
            u_range=(0, radius),
            v_range=(0, TAU),
            resolution=(1, self.resolution[1]),
            fill_color=self.fill_color,
            fill_opacity=self.fill_opacity,
            material=self.material,
            stroke_width=0,
        )

    def set_fill_by_value(
        self,
        axes: CoordinateSystem,
        colorscale: Iterable[ParsableManimColor]
        | Iterable[tuple[ParsableManimColor, float]]
        | None = None,
        axis: int = 2,
        **kwargs: Any,
    ) -> Self:
        """Color the surface by the value of its points along an axis, so the
        colors blend smoothly across faces.

        A surface with a checkerboard is colored face by face instead: each face
        by the value of the point halfway around its outline.

        Parameters
        ----------
        axes
            The axes for the parametric surface, which will be used to map
            axis-values to colors.
        colorscale
            A list of colors, ordered from lower axis-values to higher axis-values.
            If a list of tuples is passed containing colors paired with numbers,
            then those numbers will be used as the pivots.
        axis
            The chosen axis to use for the color mapping. (0 = x, 1 = y, 2 = z)

        Returns
        -------
        :class:`~.Surface`
            The parametric surface with a gradient applied by value. For chaining.

        Examples
        --------
        .. manim:: FillByValueExample
            :save_last_frame:

            class FillByValueExample(ThreeDScene):
                def construct(self):
                    resolution_fa = 8
                    self.set_camera_orientation(phi=75 * DEGREES, theta=-160 * DEGREES)
                    axes = ThreeDAxes(x_range=(0, 5, 1), y_range=(0, 5, 1), z_range=(-1, 1, 0.5))
                    def param_surface(u, v):
                        x = u
                        y = v
                        z = np.sin(x) * np.cos(y)
                        return z
                    surface_plane = Surface(
                        lambda u, v: axes.c2p(u, v, param_surface(u, v)),
                        resolution=(resolution_fa, resolution_fa),
                        v_range=[0, 5],
                        u_range=[0, 5],
                        )
                    surface_plane.set_style(fill_opacity=1)
                    surface_plane.set_fill_by_value(axes=axes, colorscale=[(RED, -0.5), (YELLOW, 0), (GREEN, 0.5)], axis=2)
                    self.add(axes, surface_plane)
        """
        if "colors" in kwargs and colorscale is None:
            colorscale = kwargs.pop("colors")
        if kwargs:
            raise ValueError(
                "Unsupported keyword argument(s): "
                f"{', '.join(str(key) for key in kwargs)}"
            )
        if colorscale is None:
            logger.warning(
                "The value passed to the colorscale keyword argument was None, "
                "the surface fill color has not been changed"
            )
            return self
        colorscale_list = list(colorscale)
        new_colors: list[ManimColor]
        if type(colorscale_list[0]) is tuple and len(colorscale_list[0]) == 2:
            pairs = cast("list[tuple[ParsableManimColor, float]]", colorscale_list)
            new_colors = [ManimColor(color) for color, _ in pairs]
            pivots = np.array([pivot for _, pivot in pairs], dtype=float)
        else:
            new_colors = [ManimColor(i) for i in colorscale_list]
            axis_range = getattr(axes, ("x_range", "y_range", "z_range")[axis])
            assert axis_range is not None
            pivot_min, pivot_max = axis_range[:2]
            pivots = np.linspace(pivot_min, pivot_max, len(new_colors))
        rgbs = np.array([color.to_rgb() for color in new_colors])
        opacity = self.fill_opacity

        def colors_at(points: Point3D_Array) -> FloatRGBA_Array:
            values = np.asarray(axes.point_to_coords(points))[:, axis]
            rgb = np.stack(
                [np.interp(values, pivots, rgbs[:, channel]) for channel in range(3)],
                axis=1,
            )
            return np.concatenate((rgb, np.full((len(rgb), 1), opacity)), axis=1)

        if self.checkerboard_colors:
            # One color per face, on corners of its own (the surface is flat).
            fills = colors_at(self._face_middles())
            self.set_face_colors(fills)
        else:
            fills = colors_at(self.points)
            # Each face's outline takes the color halfway around it.
            fills_of_faces = colors_at(self._face_middles())
            self.set_vertex_colors(fills)
            fills = fills_of_faces
        strokes = fills.copy()
        strokes[:, 3] = self.stroke_opacity
        return self.set_outline_colors(strokes)


# Specific shapes


class Sphere(Surface):
    """A three-dimensional sphere.

    Parameters
    ----------
    center
        Center of the :class:`Sphere`.
    radius
        The radius of the :class:`Sphere`.
    resolution
        Number of steps in ``u`` and ``v``, or one integer for both.
        By default, 24 steps around the axis and 12 from pole to pole.
    u_range
        The range of the ``u`` variable: ``(u_min, u_max)``.
    v_range
        The range of the ``v`` variable: ``(v_min, v_max)``.

    Examples
    --------

    .. manim:: ExampleSphere
        :save_last_frame:

        class ExampleSphere(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=PI / 6, theta=PI / 6)
                sphere1 = Sphere(center=(3, 0, 0), radius=1, resolution=(20, 20))
                sphere1.set_color(RED)
                self.add(sphere1)
                sphere2 = Sphere(center=(-1, -3, 0), radius=2, resolution=(18, 18))
                sphere2.set_color(GREEN)
                self.add(sphere2)
                sphere3 = Sphere(center=(-1, 2, 0), radius=2, resolution=(16, 16))
                sphere3.set_color(BLUE)
                self.add(sphere3)

    This example shows that overlapping spheres can intersect with rough transitions.

    .. manim:: ExampleSphereOverlap
        :save_last_frame:

        class ExampleSphereOverlap(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=PI / 4, theta=PI / 4)
                sphere1 = Sphere(center=(0, 0, 0), radius=1, resolution=(20, 20))
                sphere1.set_color(RED)
                self.add(sphere1)
                sphere2 = Sphere(center=(-0.5, -1, 0.5), radius=1.2, resolution=(20, 20))
                sphere2.set_color(GREEN)
                self.add(sphere2)
                sphere3 = Sphere(center=(1, -1, 0), radius=1.1, resolution=(20, 20))
                sphere3.set_color(BLUE)
                self.add(sphere3)

    In this example, by modifying ``u_range`` (the range of the azimuthal angle) and
    ``v_range`` (the range of the polar angle), it is possible to obtain a portion of a
    sphere:

    .. manim:: ExamplePartialSpheres
        :save_last_frame:

        class ExamplePartialSpheres(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=PI / 4)
                sphere1 = Sphere(
                    center=(-3, 0, 0),
                    resolution=(10, 20),
                    u_range=[TAU / 4, 3 * TAU / 4],
                )
                sphere1.set_color(RED)
                self.add(sphere1)
                sphere2 = Sphere(
                    center=(0, 0, 0),
                    resolution=(20, 10),
                    v_range=[0, TAU / 4],
                )
                sphere2.set_color(GREEN)
                self.add(sphere2)
                sphere3 = Sphere(
                    center=(3, 0, 0),
                    resolution=(5, 10),
                    u_range=[3 * TAU / 4, TAU],
                    v_range=[TAU / 4, TAU / 2],
                )
                sphere3.set_color(BLUE)
                self.add(sphere3)
    """

    def __init__(
        self,
        center: Point3DLike = ORIGIN,
        radius: float = 1,
        resolution: int | Sequence[int] = (24, 12),
        u_range: tuple[float, float] = (0, TAU),
        v_range: tuple[float, float] = (0, PI),
        **kwargs: Any,
    ) -> None:
        self.radius = radius

        super().__init__(
            self.func,
            resolution=resolution,
            u_range=u_range,
            v_range=v_range,
            **kwargs,
        )

        self.shift(center)

    def func(self, u: float, v: float) -> Point3D:
        """The z values defining the :class:`Sphere` being plotted.

        Returns
        -------
        :class:`Point3D`
            The z values defining the :class:`Sphere`.
        """
        return self.radius * np.array(
            [np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), -np.cos(v)],
        )


class Dot3D(Sphere):
    """A spherical dot.

    Parameters
    ----------
    point
        The location of the dot.
    radius
        The radius of the dot.
    color
        The color of the :class:`Dot3D`.
    resolution
        Number of steps in ``u`` and ``v``, or one integer for both.
        By default, 8 steps around the axis and 8 from pole to pole.

    Examples
    --------

    .. manim:: Dot3DExample
        :save_last_frame:

        class Dot3DExample(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=75*DEGREES, theta=-45*DEGREES)

                axes = ThreeDAxes()
                dot_1 = Dot3D(point=axes.coords_to_point(0, 0, 1), color=RED)
                dot_2 = Dot3D(point=axes.coords_to_point(2, 0, 0), radius=0.1, color=BLUE)
                dot_3 = Dot3D(point=[0, 0, 0], radius=0.1, color=ORANGE)
                self.add(axes, dot_1, dot_2,dot_3)
    """

    def __init__(
        self,
        point: Point3D = ORIGIN,
        radius: float = DEFAULT_DOT_RADIUS,
        color: ParsableManimColor = WHITE,
        resolution: int | Sequence[int] = (8, 8),
        **kwargs: Any,
    ) -> None:
        super().__init__(center=point, radius=radius, resolution=resolution, **kwargs)
        self.set_color(color)


class Cube(Group):
    """A three-dimensional cube.

    Parameters
    ----------
    side_length
        Length of each side of the :class:`Cube`.
    fill_opacity
        The opacity of the :class:`Cube`, from 0 being fully transparent to 1 being
        fully opaque. Defaults to 0.75.
    fill_color
        The color of the :class:`Cube`.
    stroke_width
        The width of the stroke surrounding each face of the :class:`Cube`.

    Examples
    --------

    .. manim:: CubeExample
        :save_last_frame:

        class CubeExample(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=75*DEGREES, theta=-45*DEGREES)

                axes = ThreeDAxes()
                cube = Cube(side_length=3, fill_opacity=0.7, fill_color=BLUE)
                self.add(cube)
    """

    def __init__(
        self,
        side_length: float = 2,
        fill_opacity: float = 0.75,
        fill_color: ParsableManimColor = BLUE,
        stroke_width: float = 0,
        material: Material | None = None,
        **kwargs: Any,
    ) -> None:
        self.side_length = side_length
        self._face_material = PbrMaterial() if material is None else material
        super().__init__(**kwargs)
        self.set_fill(fill_color, fill_opacity).set_stroke(width=stroke_width)

    def generate_points(self) -> Self:
        """Creates the sides of the :class:`Cube`: square faces, lit by the
        ``material`` (:class:`.PbrMaterial` by default).
        """
        half = self.side_length / 2
        square = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
        for vect in IN, OUT, LEFT, RIGHT, UP, DOWN:
            corners = np.column_stack([square, np.full(4, half)])
            corners = corners @ np.asarray(z_to_vector(vect)).T
            self.add(PolygonFace(*corners, material=self._face_material))
        return self


class Prism(Cube):
    """A right rectangular prism (or rectangular cuboid).
    Defined by the length of each side in ``[x, y, z]`` format.

    Parameters
    ----------
    dimensions
        Dimensions of the :class:`Prism` in ``[x, y, z]`` format.

    Examples
    --------

    .. manim:: ExamplePrism
        :save_last_frame:

        class ExamplePrism(ThreeDScene):
            def construct(self):
                self.set_camera_orientation(phi=60 * DEGREES, theta=150 * DEGREES)
                prismSmall = Prism(dimensions=[1, 2, 3]).rotate(PI / 2)
                prismLarge = Prism(dimensions=[1.5, 3, 4.5]).move_to([2, 0, 0])
                self.add(prismSmall, prismLarge)
    """

    def __init__(
        self,
        dimensions: Vector3DLike = [3, 2, 1],
        **kwargs: Any,
    ) -> None:
        self.dimensions = dimensions
        super().__init__(**kwargs)

    def generate_points(self) -> Self:
        """Creates the sides of the :class:`Prism`."""
        super().generate_points()
        for dim, value in enumerate(self.dimensions):
            self.rescale_to_fit(value, dim, stretch=True)
        return self


class Cone(Surface):
    """A circular cone.
    Can be defined using 2 parameters: its height, and its base radius.
    The polar angle, theta, can be calculated using arctan(base_radius /
    height) The spherical radius, r, is calculated using the pythagorean
    theorem.

    Parameters
    ----------
    base_radius
        The base radius from which the cone tapers.
    height
        The height measured from the plane formed by the base_radius to
        the apex of the cone.
    direction
        The direction of the apex.
    show_base
        Whether to show the base plane or not.
    v_range
        The azimuthal angle to start and end at.
    u_min
        The radius at the apex.
    checkerboard_colors
        Show checkerboard grid texture on the cone.

    Examples
    --------
    .. manim:: ExampleCone
        :save_last_frame:

        class ExampleCone(ThreeDScene):
            def construct(self):
                axes = ThreeDAxes()
                cone = Cone(direction=X_AXIS+Y_AXIS+2*Z_AXIS, resolution=8)
                self.set_camera_orientation(phi=5*PI/11, theta=PI/9)
                self.add(axes, cone)
    """

    def __init__(
        self,
        base_radius: float = 1,
        height: float = 1,
        direction: Vector3DLike = Z_AXIS,
        show_base: bool = False,
        v_range: tuple[float, float] = (0, TAU),
        u_min: float = 0,
        checkerboard_colors: Iterable[ParsableManimColor] | Literal[False] = False,
        **kwargs: Any,
    ) -> None:
        self.direction = np.array(direction)
        self.theta = PI - np.arctan(base_radius / height)

        super().__init__(
            self.func,
            v_range=v_range,
            u_range=(u_min, np.sqrt(base_radius**2 + height**2)),
            checkerboard_colors=checkerboard_colors,
            **kwargs,
        )
        # used for rotations
        self.new_height = height
        self._current_theta = 0
        self._current_phi = 0
        self.base_circle = self.make_cap(base_radius)
        self.base_circle.shift(height * IN)
        self._set_start_and_end_attributes(direction)
        if show_base:
            self.add(self.base_circle)

        self._rotate_to_direction()

    def func(self, u: float, v: float) -> Point3D:
        """Converts from spherical coordinates to cartesian.

        Parameters
        ----------
        u
            The radius.
        v
            The azimuthal angle.

        Returns
        -------
        :class:`numpy.array`
            Points defining the :class:`Cone`.
        """
        r = u
        phi = v
        return np.array(
            [
                r * np.sin(self.theta) * np.cos(phi),
                r * np.sin(self.theta) * np.sin(phi),
                r * np.cos(self.theta),
            ],
        )

    def get_start(self) -> Point3D:
        return self.start_point.get_center()

    def get_end(self) -> Point3D:
        return self.end_point.get_center()

    def _rotate_to_direction(self) -> None:
        x, y, z = self.direction

        r = np.sqrt(x**2 + y**2 + z**2)
        theta = np.arccos(z / r) if r > 0 else 0

        if x == 0:
            if y == 0:  # along the z axis
                phi = 0
            else:
                phi = np.arctan(np.inf)
                if y < 0:
                    phi += PI
        else:
            phi = np.arctan(y / x)
        if x < 0:
            phi += PI

        # Undo old rotation (in reverse order)
        self.rotate(-self._current_phi, Z_AXIS, about_point=ORIGIN)
        self.rotate(-self._current_theta, Y_AXIS, about_point=ORIGIN)

        # Do new rotation
        self.rotate(theta, Y_AXIS, about_point=ORIGIN)
        self.rotate(phi, Z_AXIS, about_point=ORIGIN)

        # Store values
        self._current_theta = theta
        self._current_phi = phi

    def set_direction(self, direction: Vector3DLike) -> Self:
        """Changes the direction of the apex of the :class:`Cone`.

        Parameters
        ----------
        direction
            The direction of the apex.
        """
        self.direction = np.array(direction)
        self._rotate_to_direction()
        return self

    def get_direction(self) -> Vector3D:
        """Returns the current direction of the apex of the :class:`Cone`.

        Returns
        -------
        direction : :class:`numpy.array`
            The direction of the apex.
        """
        return self.direction

    def _set_start_and_end_attributes(self, direction: Vector3D) -> None:
        normalized_direction = direction * np.linalg.norm(direction)

        start = self.base_circle.get_center()
        end = start + normalized_direction * self.new_height
        self.start_point = VectorizedPoint(start)
        self.end_point = VectorizedPoint(end)
        self.add(self.start_point, self.end_point)


class Cylinder(Surface):
    """A cylinder, defined by its height, radius and direction,

    Parameters
    ----------
    radius
        The radius of the cylinder.
    height
        The height of the cylinder.
    direction
        The direction of the central axis of the cylinder.
    v_range
        The height along the height axis (given by direction) to start and end on.
    show_ends
        Whether to show the end caps or not.
    resolution
        The number of samples taken of the :class:`Cylinder`. A tuple can be used
        to define different resolutions for ``u`` and ``v`` respectively.

    Examples
    --------
    .. manim:: ExampleCylinder
        :save_last_frame:

        class ExampleCylinder(ThreeDScene):
            def construct(self):
                axes = ThreeDAxes()
                cylinder = Cylinder(radius=2, height=3)
                self.set_camera_orientation(phi=75 * DEGREES, theta=30 * DEGREES)
                self.add(axes, cylinder)
    """

    def __init__(
        self,
        radius: float = 1,
        height: float = 2,
        direction: Vector3DLike = Z_AXIS,
        v_range: tuple[float, float] = (0, TAU),
        show_ends: bool = True,
        resolution: int | tuple[int, int] = (24, 24),
        **kwargs: Any,
    ) -> None:
        self._height = height
        self.radius = radius
        super().__init__(
            self.func,
            resolution=resolution,
            u_range=(-self._height / 2, self._height / 2),
            v_range=v_range,
            **kwargs,
        )
        if show_ends:
            self.add_bases()
        self._current_phi = 0
        self._current_theta = 0
        self.set_direction(direction)

    def func(self, u: float, v: float) -> np.ndarray:
        """Converts from cylindrical coordinates to cartesian.

        Parameters
        ----------
        u
            The height.
        v
            The azimuthal angle.

        Returns
        -------
        :class:`numpy.ndarray`
            Points defining the :class:`Cylinder`.
        """
        height = u
        phi = v
        r = self.radius
        return np.array([r * np.cos(phi), r * np.sin(phi), height])

    def add_bases(self) -> Self:
        """Adds the end caps of the cylinder: discs lit as the side is."""
        self.base_top = self.make_cap(self.radius)
        self.base_top.shift(self.u_range[1] * IN)
        self.base_bottom = self.make_cap(self.radius)
        self.base_bottom.shift(self.u_range[0] * IN)
        self.add(self.base_top, self.base_bottom)
        return self

    def _rotate_to_direction(self) -> None:
        x, y, z = self.direction

        r = np.sqrt(x**2 + y**2 + z**2)
        theta = np.arccos(z / r) if r > 0 else 0

        if x == 0:
            if y == 0:  # along the z axis
                phi = 0
            else:  # along the x axis
                phi = np.arctan(np.inf)
                if y < 0:
                    phi += PI
        else:
            phi = np.arctan(y / x)
        if x < 0:
            phi += PI

        # undo old rotation (in reverse direction)
        self.rotate(-self._current_phi, Z_AXIS, about_point=ORIGIN)
        self.rotate(-self._current_theta, Y_AXIS, about_point=ORIGIN)

        # do new rotation
        self.rotate(theta, Y_AXIS, about_point=ORIGIN)
        self.rotate(phi, Z_AXIS, about_point=ORIGIN)

        # store new values
        self._current_theta = theta
        self._current_phi = phi

    def set_direction(self, direction: Vector3DLike) -> Self:
        """Sets the direction of the central axis of the :class:`Cylinder`.

        Parameters
        ----------
        direction : :class:`numpy.array`
            The direction of the central axis of the :class:`Cylinder`.
        """
        # if get_norm(direction) is get_norm(self.direction):
        #     pass
        self.direction = direction
        self._rotate_to_direction()
        return self

    def get_direction(self) -> np.ndarray:
        """Returns the direction of the central axis of the :class:`Cylinder`.

        Returns
        -------
        direction : :class:`numpy.array`
            The direction of the central axis of the :class:`Cylinder`.
        """
        return self.direction


class Line3D(Cylinder):
    """A cylindrical line, for use in ThreeDScene.

    Parameters
    ----------
    start
        The start point of the line.
    end
        The end point of the line.
    thickness
        The thickness of the line.
    color
        The color of the line; white, as for :class:`.Line`, unless ``fill_color``
        or ``checkerboard_colors`` is given.
    resolution
        The resolution of the line.
        By default this value is the number of points the line will sampled at.
        A tuple ``(u, v)`` sets the steps along the line and around it.

    Examples
    --------
    .. manim:: ExampleLine3D
        :save_last_frame:

        class ExampleLine3D(ThreeDScene):
            def construct(self):
                axes = ThreeDAxes()
                line = Line3D(start=np.array([0, 0, 0]), end=np.array([2, 2, 2]))
                self.set_camera_orientation(phi=75 * DEGREES, theta=30 * DEGREES)
                self.add(axes, line)
    """

    def __init__(
        self,
        start: Point3DLike = LEFT,
        end: Point3DLike = RIGHT,
        thickness: float = 0.02,
        color: ParsableManimColor | None = None,
        resolution: int | tuple[int, int] = 24,
        **kwargs: Any,
    ):
        # White, as Line, unless a fill color or a checkerboard is given.
        if (
            color is None
            and "fill_color" not in kwargs
            and not kwargs.get("checkerboard_colors")
        ):
            color = WHITE
        self.thickness = thickness
        self.resolution: tuple[int, int] = (
            (2, resolution) if isinstance(resolution, int) else resolution
        )

        start = np.array(start, dtype=np.float64)
        end = np.array(end, dtype=np.float64)

        self.set_start_and_end_attrs(start, end, **kwargs)
        if color is not None:
            self.set_color(color)

    def set_start_and_end_attrs(
        self, start: Point3DLike, end: Point3DLike, **kwargs: Any
    ) -> Self:
        """Sets the start and end points of the line.

        If either ``start`` or ``end`` are :class:`Mobjects <.Mobject>`,
        this gives their centers.

        Parameters
        ----------
        start
            Starting point or :class:`Mobject`.
        end
            Ending point or :class:`Mobject`.
        """
        rough_start = self.pointify(start)
        rough_end = self.pointify(end)
        self.vect = rough_end - rough_start
        self.length = np.linalg.norm(self.vect)
        self.direction: Vector3D = normalize(self.vect)
        # Now that we know the direction between them,
        # we can the appropriate boundary point from
        # start and end, if they're mobjects
        self.start = self.pointify(start, self.direction)
        self.end = self.pointify(end, -self.direction)
        super().__init__(
            height=np.linalg.norm(self.vect),
            radius=self.thickness,
            direction=self.direction,
            resolution=self.resolution,
            **kwargs,
        )
        self.shift((self.start + self.end) / 2)
        return self

    def pointify(
        self,
        mob_or_point: Mobject | Point3DLike,
        direction: Vector3DLike | None = None,
    ) -> Point3D:
        """Gets a point representing the center of the :class:`Mobjects <.Mobject>`.

        Parameters
        ----------
        mob_or_point
            :class:`Mobjects <.Mobject>` or point whose center should be returned.
        direction
            If an edge of a :class:`Mobjects <.Mobject>` should be returned, the direction of the edge.

        Returns
        -------
        :class:`numpy.array`
            Center of the :class:`Mobjects <.Mobject>` or point, or edge if direction is given.
        """
        if isinstance(mob_or_point, Mobject):
            mob = mob_or_point
            if direction is None:
                return mob.get_center()
            else:
                return mob.get_boundary_point(direction)
        return np.array(mob_or_point)

    def get_start(self) -> Point3D:
        """Returns the starting point of the :class:`Line3D`.

        Returns
        -------
        start : :class:`numpy.array`
            Starting point of the :class:`Line3D`.
        """
        return self.start

    def get_end(self) -> Point3D:
        """Returns the ending point of the :class:`Line3D`.

        Returns
        -------
        end : :class:`numpy.array`
            Ending point of the :class:`Line3D`.
        """
        return self.end

    @classmethod
    def parallel_to(
        cls,
        line: Line3D,
        point: Point3DLike = ORIGIN,
        length: float = 5,
        **kwargs: Any,
    ) -> Line3D:
        """Returns a line parallel to another line going through
        a given point.

        Parameters
        ----------
        line
            The line to be parallel to.
        point
            The point to pass through.
        length
            Length of the parallel line.
        kwargs
            Additional parameters to be passed to the class.

        Returns
        -------
        :class:`Line3D`
            Line parallel to ``line``.

        Examples
        --------
        .. manim:: ParallelLineExample
            :save_last_frame:

            class ParallelLineExample(ThreeDScene):
                def construct(self):
                    self.set_camera_orientation(PI / 3, -PI / 4)
                    ax = ThreeDAxes((-5, 5), (-5, 5), (-5, 5), 10, 10, 10)
                    line1 = Line3D(RIGHT * 2, UP + OUT, color=RED)
                    line2 = Line3D.parallel_to(line1, color=YELLOW)
                    self.add(ax, line1, line2)
        """
        np_point = np.asarray(point)
        vect = normalize(line.vect)
        return cls(
            np_point + vect * length / 2,
            np_point - vect * length / 2,
            **kwargs,
        )

    @classmethod
    def perpendicular_to(
        cls,
        line: Line3D,
        point: Point3DLike = ORIGIN,
        length: float = 5,
        **kwargs: Any,
    ) -> Line3D:
        """Returns a line perpendicular to another line going through
        a given point.

        Parameters
        ----------
        line
            The line to be perpendicular to.
        point
            The point to pass through.
        length
            Length of the perpendicular line.
        kwargs
            Additional parameters to be passed to the class.

        Returns
        -------
        :class:`Line3D`
            Line perpendicular to ``line``.

        Examples
        --------
        .. manim:: PerpLineExample
            :save_last_frame:

            class PerpLineExample(ThreeDScene):
                def construct(self):
                    self.set_camera_orientation(PI / 3, -PI / 4)
                    ax = ThreeDAxes((-5, 5), (-5, 5), (-5, 5), 10, 10, 10)
                    line1 = Line3D(RIGHT * 2, UP + OUT, color=RED)
                    line2 = Line3D.perpendicular_to(line1, color=BLUE)
                    self.add(ax, line1, line2)
        """
        np_point = np.asarray(point)

        norm = np.cross(line.vect, np_point - line.start)
        if all(np.linalg.norm(norm) == np.zeros(3)):
            raise ValueError("Could not find the perpendicular.")

        start, end = perpendicular_bisector([line.start, line.end], norm)
        vect = normalize(end - start)
        return cls(
            np_point + vect * length / 2,
            np_point - vect * length / 2,
            **kwargs,
        )


class Arrow3D(Line3D):
    """An arrow made out of a cylindrical line and a conical tip.

    Parameters
    ----------
    start
        The start position of the arrow.
    end
        The end position of the arrow.
    thickness
        The thickness of the arrow.
    height
        The height of the conical tip.
    base_radius
        The base radius of the conical tip.
    color
        The color of the arrow.
    resolution
        The resolution of the arrow line.

    Examples
    --------
    .. manim:: ExampleArrow3D
        :save_last_frame:

        class ExampleArrow3D(ThreeDScene):
            def construct(self):
                axes = ThreeDAxes()
                arrow = Arrow3D(
                    start=np.array([0, 0, 0]),
                    end=np.array([2, 2, 2]),
                    resolution=8
                )
                self.set_camera_orientation(phi=75 * DEGREES, theta=30 * DEGREES)
                self.add(axes, arrow)
    """

    def __init__(
        self,
        start: Point3DLike = LEFT,
        end: Point3DLike = RIGHT,
        thickness: float = 0.02,
        height: float = 0.3,
        base_radius: float = 0.08,
        color: ParsableManimColor = WHITE,
        resolution: int | tuple[int, int] = 24,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            start=start,
            end=end,
            thickness=thickness,
            color=color,
            resolution=resolution,
            **kwargs,
        )

        self.length = np.linalg.norm(self.vect)
        self.set_start_and_end_attrs(
            self.start,
            self.end - height * self.direction,
            **kwargs,
        )
        self.cone = Cone(
            direction=self.direction,
            base_radius=base_radius,
            height=height,
            **kwargs,
        )
        np_end = np.asarray(end, dtype=np.float64)
        self.cone.shift(np_end)
        self.end_point = VectorizedPoint(np_end)
        self.add(self.end_point, self.cone)
        self.set_color(color)

    def get_end(self) -> np.ndarray:
        return self.end_point.get_center()


class Torus(Surface):
    """A torus.

    Parameters
    ----------
    major_radius
        Distance from the center of the tube to the center of the torus.
    minor_radius
        Radius of the tube.
    u_range
        The range of the ``u`` variable: ``(u_min, u_max)``.
    v_range
        The range of the ``v`` variable: ``(v_min, v_max)``.
    resolution
        Number of steps in ``u`` and ``v``, or one integer for both.
        By default, 24 steps around the ring and 24 around its tube.

    Examples
    --------
    .. manim :: ExampleTorus
        :save_last_frame:

        class ExampleTorus(ThreeDScene):
            def construct(self):
                axes = ThreeDAxes()
                torus = Torus()
                self.set_camera_orientation(phi=75 * DEGREES, theta=30 * DEGREES)
                self.add(axes, torus)
    """

    def __init__(
        self,
        major_radius: float = 3,
        minor_radius: float = 1,
        u_range: tuple[float, float] = (0, TAU),
        v_range: tuple[float, float] = (0, TAU),
        resolution: int | Sequence[int] = (24, 24),
        **kwargs: Any,
    ) -> None:
        self.R = major_radius
        self.r = minor_radius
        super().__init__(
            self.func,
            u_range=u_range,
            v_range=v_range,
            resolution=resolution,
            **kwargs,
        )

    def func(self, u: float, v: float) -> Point3D:
        """The z values defining the :class:`Torus` being plotted.

        Returns
        -------
        :class:`numpy.ndarray`
            The z values defining the :class:`Torus`.
        """
        P = np.array([np.cos(u), np.sin(u), 0])
        return (self.R - self.r * np.cos(v)) * P - self.r * np.sin(v) * OUT
