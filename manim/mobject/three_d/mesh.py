"""Mobjects made of triangles: surfaces with lighting and textures.

The OpenGL renderer draws them as meshes, with depth testing and lighting per pixel;
the Cairo renderer as one polygon per face, sorted far to near and lit per face.
:class:`.Surface` and the 3D primitives (:class:`.Sphere`, :class:`.Torus`, ...) are
parametric surfaces of this kind.

A mesh has a :mod:`material <manim.appearance.material>`: :class:`.PbrMaterial` (the default) lights it
by the scene's lights (:mod:`manim.appearance.light`), :class:`.UnlitMaterial` shows its colors as they
are.
"""

from __future__ import annotations

import itertools as it
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from PIL import Image

from manim.appearance.material import Material, PbrMaterial
from manim.mobject.mobject import (
    Mobject,
    _match_submobject_styles,
    _parts_supporting,
    _supports,
)
from manim.mobject.types.vectorized_mobject import VGroup, VMobject
from manim.utils._mesh_faces import faces_or_triangles
from manim.utils.color import (
    BLUE_D,
    BLUE_E,
    LIGHT_GREY,
    PURE_YELLOW,
    ManimColor,
    ParsableManimColor,
    color_to_rgba,
)
from manim.utils.color.core import _are_color_channels
from manim.utils.images import get_full_raster_image_path
from manim.utils.iterables import stretch_array_to_length
from manim.utils.versioned_fields import (
    ArrayField,
    CoercedField,
    Field,
    _non_negative_float,
)

if TYPE_CHECKING:
    from typing import Self

    from manim.mobject.graphing.coordinate_systems import CoordinateSystem
    from manim.typing import (
        Face_Array,
        FloatArray,
        FloatRGBA_Array,
        FloatRGBALike_Array,
        PixelArray,
        Point3D_Array,
        Point3DGrid,
        Point3DLike,
        TriangleIndices_Array,
        UV_Array,
        UVLike_Array,
        Vector3DLike,
    )

__all__ = ["MeshMobject", "ParametricSurface", "PolygonFace"]

T = TypeVar("T")


def _first_color(
    color: ParsableManimColor | Iterable[ParsableManimColor] | None,
) -> ParsableManimColor | None:
    """One color, or the first stop of a gradient."""
    if color is None or isinstance(color, (str, ManimColor, int)):
        return color
    if isinstance(color, (tuple, list, np.ndarray)) and _are_color_channels(color):
        return color
    return next(iter(color), None)


def _first_opacity(opacity: float | Iterable[float] | None) -> float | None:
    """One opacity, or the first stop of a gradient."""
    if opacity is None:
        return None
    if isinstance(opacity, np.ndarray) and opacity.ndim == 0:
        return float(opacity)
    if isinstance(opacity, Iterable):
        return next(iter(opacity), None)
    return float(opacity)


class MeshMobject(Mobject):
    """A mobject made of triangles.

    Parameters
    ----------
    points
        The vertices, shape ``(n, 3)``.
    triangles
        Indices into ``points``, three per triangle, shape ``(m, 3)``.
    color, opacity
        One color for the whole mesh. :meth:`set_vertex_colors` sets one per vertex.
    material
        How the mesh is lit: :class:`.PbrMaterial` (by default ``PbrMaterial()``) or
        :class:`.UnlitMaterial`.
    depth_test
        Whether the mesh hides what is behind it, independently of drawing order.
    texture
        An image drawn onto the mesh, a path or an RGBA pixel array. Needs ``uvs``.
    uvs
        Texture coordinates of the vertices, shape ``(n, 2)``, from ``(0, 0)`` at the
        upper left of the image to ``(1, 1)`` at the lower right.
    stroke_color, stroke_width, stroke_opacity
        The outlines of the faces (see :attr:`faces`); no outlines by default.
    """

    #: Vertex indices, three per triangle (int32, as renderers upload them).
    triangles: ArrayField[TriangleIndices_Array] = ArrayField(np.int32)
    #: Polygons, as vertex indices in order around each, that the mesh is made of
    #: (quads for parametric surfaces). Empty means the triangles.
    faces: ArrayField[Face_Array] = ArrayField(np.int32)
    #: Colors: one row for the whole mesh, or one per vertex.
    rgbas: ArrayField[FloatRGBA_Array] = ArrayField(np.float64)
    uvs: ArrayField[UV_Array] = ArrayField(np.float64)
    #: RGBA pixels, one byte per channel; empty without a texture.
    texture: ArrayField[PixelArray] = ArrayField(np.uint8)
    material: Field[Material] = Field()
    depth_test: Field[bool] = Field()
    #: Outline colors of the faces: one for all, or one per face.
    stroke_rgbas: ArrayField[FloatRGBA_Array] = ArrayField(np.float64)
    stroke_width: Field[float] = CoercedField(_non_negative_float)

    def __init__(
        self,
        points: Point3D_Array | None = None,
        triangles: TriangleIndices_Array | None = None,
        color: ParsableManimColor = BLUE_D,
        opacity: float = 1.0,
        material: Material | None = None,
        depth_test: bool = True,
        texture: str | Path | PixelArray | None = None,
        uvs: UVLike_Array | None = None,
        stroke_color: ParsableManimColor = LIGHT_GREY,
        stroke_width: float = 0,
        stroke_opacity: float = 1.0,
        **kwargs: Any,
    ) -> None:
        self.triangles = np.zeros((0, 3)) if triangles is None else triangles
        self.faces = np.zeros((0, 3))
        self.stroke_rgbas = [color_to_rgba(stroke_color, stroke_opacity)]
        self.stroke_width = stroke_width
        self.rgbas = [color_to_rgba(color, opacity)]
        self.uvs = np.zeros((0, 2)) if uvs is None else np.asarray(uvs)
        self.texture = _load_texture(texture)
        self.material = PbrMaterial() if material is None else material
        self.depth_test = depth_test
        super().__init__(color=color, **kwargs)
        if points is not None:
            self.points = points

    # Colors

    def _parts(self, method: str) -> list[Mobject]:
        """The submobjects that have ``method`` (paths and meshes; a cylinder's
        caps), looking into the submobjects of those that do not.
        """
        return _parts_supporting(self, method)

    def set_fill(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None = None,
        opacity: float | Iterable[float] | None = None,
        family: bool = True,
    ) -> Self:
        """Set one color, or one opacity, for the whole mesh (and, with ``family``,
        its submobjects). Of a list of colors or opacities (a gradient of a
        :class:`.VMobject`), the mesh takes the first. Without an opacity, the mesh
        keeps that of its most opaque vertex.
        """
        if isinstance(color, Iterator):
            color = list(color)
        if isinstance(opacity, Iterator):
            opacity = list(opacity)
        if family:
            for part in self._parts("set_fill"):
                part.set_fill(color, opacity, family=True)
        first_color = _first_color(color)
        first_opacity = _first_opacity(opacity)
        if first_color is not None:
            kept = (
                float(self.rgbas[:, 3].max())
                if first_opacity is None
                else first_opacity
            )
            self.rgbas = [color_to_rgba(first_color, kept)]
            self.color = ManimColor(first_color)
        elif first_opacity is not None:
            rgbas = np.array(self.rgbas)
            rgbas[:, 3] = first_opacity
            self.rgbas = rgbas
        return self

    def set_stroke(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None = None,
        width: float | None = None,
        opacity: float | Iterable[float] | None = None,
        background: bool = False,
        family: bool = True,
    ) -> Self:
        """Set the outlines of the faces (and, with ``family``, those of the
        submobjects). Meshes have no outline behind their fill: with
        ``background``, only the submobjects change. Of a list of colors or
        opacities (a gradient), the mesh takes the first.
        """
        if isinstance(color, Iterator):
            color = list(color)
        if isinstance(opacity, Iterator):
            opacity = list(opacity)
        if family:
            for part in self._parts("set_stroke"):
                part.set_stroke(color, width, opacity, background, family=True)
        if background:
            return self
        color, opacity = _first_color(color), _first_opacity(opacity)
        if color is not None or opacity is not None:
            rgbas = np.array(self.stroke_rgbas)
            if color is not None:
                rgbas = np.repeat([color_to_rgba(color)], len(rgbas), axis=0)
                rgbas[:, 3] = self.stroke_rgbas[:, 3]
            if opacity is not None:
                rgbas[:, 3] = opacity
            self.stroke_rgbas = rgbas
        if width is not None:
            self.stroke_width = width
        return self

    def set_style(
        self,
        fill_color: ParsableManimColor | None = None,
        fill_opacity: float | None = None,
        stroke_color: ParsableManimColor | None = None,
        stroke_width: float | None = None,
        stroke_opacity: float | None = None,
        family: bool = True,
        **vmobject_style: Any,
    ) -> Self:
        """Set the fill and the outlines of the faces.

        Takes the style of a :class:`.VMobject` as :meth:`.VMobject.get_style`
        gives it (see :meth:`set_fill` for gradients). The other arguments of
        :meth:`.VMobject.set_style` (background strokes, sheen, background images)
        have no effect on meshes.
        """
        self.set_fill(fill_color, fill_opacity, family=family)
        return self.set_stroke(
            stroke_color, stroke_width, stroke_opacity, family=family
        )

    def get_style(self, simple: bool = False) -> dict[str, Any]:
        """The fill and outline, as :meth:`set_style` takes them. ``simple`` makes
        no difference: a mesh has one color and one opacity per style.
        """
        return {
            "fill_color": self.fill_color,
            "fill_opacity": self.fill_opacity,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
            "stroke_opacity": self.stroke_opacity,
        }

    def match_style(self, mobject: Mobject, family: bool = True) -> Self:
        """Take the fill and outline of ``mobject`` (a path, a mesh or a group of
        them); with ``family``, match up the submobjects as well as possible.
        """
        self.set_style(**mobject.get_style(simple=True), family=False)
        if family:
            _match_submobject_styles(self.submobjects, mobject)
        return self

    def set_color(
        self,
        color: ParsableManimColor = PURE_YELLOW,
        alpha: float | None = None,
        family: bool = True,
    ) -> Self:
        """Set the color of the faces and their outlines (and, with ``family``,
        of the submobjects); ``alpha`` sets the opacity of the faces.
        """
        self.set_fill(color, alpha, family=False)
        self.set_stroke(color, family=False)
        if family:
            for submob in self.submobjects:
                submob.set_color(color, family=True)
                if alpha is not None and _supports(submob, "set_fill"):
                    submob.set_fill(opacity=alpha, family=True)
        return self

    def set_opacity(self, opacity: float, family: bool = True) -> Self:
        """Set the opacity of the faces and their outlines (and, with ``family``,
        of the submobjects).
        """
        self.set_fill(opacity=opacity, family=False)
        self.set_stroke(opacity=opacity, family=False)
        if family:
            for part in self._parts("set_opacity"):
                part.set_opacity(opacity, family=True)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        """Scale the opacity of every vertex color and outline color by
        ``1 - darkness`` (and, with ``family``, fade the submobjects).
        """
        for name in ("rgbas", "stroke_rgbas"):
            rgbas = np.array(getattr(self, name))
            rgbas[:, 3] *= 1 - darkness
            setattr(self, name, rgbas)
        return super().fade(darkness, family)

    def _scale_own_stroke(self, factor: float) -> None:
        self.stroke_width *= factor

    def scale(
        self,
        scale_factor: float,
        scale_stroke: bool = False,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        """Scale the size by a factor (see :meth:`.Mobject.scale`). With
        ``scale_stroke``, the outlines scale too, as for :meth:`.VMobject.scale`.
        """
        if scale_stroke:
            self._scale_stroke_widths(abs(scale_factor))
        return super().scale(
            scale_factor, about_point=about_point, about_edge=about_edge
        )

    def get_fill_color(self) -> ManimColor:
        """The fill color (of the first vertex)."""
        return self.fill_color

    def get_fill_opacity(self) -> float:
        """The fill opacity (the highest of the vertices)."""
        return self.fill_opacity

    def get_stroke_color(self) -> ManimColor:
        """The outline color (of the first face)."""
        return self.stroke_color

    def get_stroke_width(self, background: bool = False) -> float:
        """The outline width; 0 with ``background``: meshes have no outline behind
        their fill.
        """
        return 0.0 if background else float(self.stroke_width)

    def get_stroke_opacity(self) -> float:
        """The outline opacity (the highest of the faces)."""
        return self.stroke_opacity

    @property
    def fill_color(self) -> ManimColor:
        """The color of the first vertex."""
        return ManimColor(self.rgbas[0, :3])

    @fill_color.setter
    def fill_color(self, color: ParsableManimColor) -> None:
        self.set_fill(color)

    @property
    def fill_opacity(self) -> float:
        """The highest opacity of the vertices: what :meth:`set_fill` keeps when it
        is given no opacity, so that recoloring a mesh whose vertices fade out
        keeps it as opaque as its most opaque vertex.
        """
        return float(self.rgbas[:, 3].max())

    @fill_opacity.setter
    def fill_opacity(self, opacity: float) -> None:
        self.set_fill(opacity=opacity)

    @property
    def stroke_color(self) -> ManimColor:
        """The color of the first face's outline."""
        return ManimColor(self.stroke_rgbas[0, :3])

    @stroke_color.setter
    def stroke_color(self, color: ParsableManimColor) -> None:
        self.set_stroke(color)

    @property
    def stroke_opacity(self) -> float:
        """The highest opacity of the outlines."""
        return float(self.stroke_rgbas[:, 3].max())

    @stroke_opacity.setter
    def stroke_opacity(self, opacity: float) -> None:
        self.set_stroke(opacity=opacity)

    def get_faces(self) -> Face_Array:
        """The polygons of the mesh: :attr:`faces`, or else the triangles (see
        ``faces_or_triangles``, which the renderers use too).
        """
        return faces_or_triangles(self.faces, self.triangles)

    def set_face_colors(self, rgbas: FloatRGBALike_Array) -> Self:
        """Give every face (see :meth:`get_faces`) one color, as an ``(m, 4)`` array
        of RGBA values, one row per face.

        Each face needs corners of its own (as the flat quads of a
        :class:`.ParametricSurface` have); a :class:`ValueError` says when faces share one.
        """
        faces = self.get_faces()
        colors = np.asarray(rgbas, dtype=float)
        if colors.shape != (len(faces), 4):
            raise ValueError(
                f"Expected one RGBA color per face, shape ({len(faces)}, 4); "
                f"got shape {colors.shape}."
            )
        if (np.bincount(faces.ravel(), minlength=len(self.points)) > 1).any():
            raise ValueError(
                "Faces share corners, so they cannot have colors of their own."
            )
        vertex_colors = np.array(stretch_array_to_length(self.rgbas, len(self.points)))
        vertex_colors[faces] = colors[:, None]
        return self.set_vertex_colors(vertex_colors)

    def set_vertex_colors(self, rgbas: FloatRGBALike_Array) -> Self:
        """Give every vertex its own color, as an ``(n, 4)`` array of RGBA values."""
        self.rgbas = np.asarray(rgbas)
        return self

    def set_color_by_xyz_func(
        self,
        func: Callable[[Point3D_Array], FloatArray],
        colorscale: Sequence[ParsableManimColor],
        min_value: float = 0.0,
        max_value: float = 1.0,
    ) -> Self:
        """Color the vertices by a function of their position.

        Parameters
        ----------
        func
            Maps the vertices, shape ``(n, 3)``, to one value each.
        colorscale
            Colors evenly spread from ``min_value`` to ``max_value``.
        """
        values = np.asarray(func(self.points), dtype=float)
        return self.set_vertex_colors(
            _colorscale(values, colorscale, min_value, max_value, self.rgbas[0, 3])
        )

    # Animation

    def _become(self, mobject: Mobject, *, match_style: bool) -> None:
        if not isinstance(mobject, MeshMobject):
            raise TypeError("A mesh can only become another mesh.")
        if not match_style:
            # match_points keeps the colors and UVs indexed by these vertices.
            self.align_points(mobject)
        else:
            # Replace, don't interpolate: even the vertex count may change.
            self.triangles = mobject.triangles
            self.faces = mobject.faces
            self.stroke_width = mobject.stroke_width
            self.stroke_rgbas = mobject.stroke_rgbas
            self.uvs = mobject.uvs
            self.texture = mobject.texture
            self.depth_test = mobject.depth_test
            self.material = mobject.material
            self.rgbas = mobject.rgbas
            self.color = ManimColor(mobject.color)
        self.points = mobject.points

    def align_points(self, mobject: Mobject) -> Self:
        if not isinstance(mobject, MeshMobject) or (
            self.points.shape != mobject.points.shape
            or not np.array_equal(self.triangles, mobject.triangles)
        ):
            raise ValueError(
                "Meshes can only be transformed into meshes with the same triangles "
                "(for parametric surfaces: the same resolution)."
            )
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        assert isinstance(mobject1, MeshMobject)
        assert isinstance(mobject2, MeshMobject)
        self.rgbas = _mixed_rgbas(mobject1.rgbas, mobject2.rgbas, alpha)
        self.stroke_rgbas = _mixed_rgbas(
            mobject1.stroke_rgbas, mobject2.stroke_rgbas, alpha
        )
        start_width, end_width = mobject1.stroke_width, mobject2.stroke_width
        # Equal widths stay the value they are: mixing them can round it.
        self.stroke_width = (
            end_width
            if start_width == end_width
            else float((1 - alpha) * start_width + alpha * end_width)
        )
        self.material = _interpolate_material(
            mobject1.material, mobject2.material, alpha
        )
        return self

    def set_material(self, material: Material, family: bool = True) -> Self:
        """Set how the mesh (and, with ``family``, its submeshes) is lit."""
        for mob in self.get_family() if family else [self]:
            if isinstance(mob, MeshMobject):
                mob.material = material
        return self

    def pointwise_become_partial(self, mobject: Mobject, a: float, b: float) -> Self:
        """Show the triangles of ``mobject`` from proportion ``a`` to ``b``, in order."""
        assert isinstance(mobject, MeshMobject)
        count = len(mobject.triangles)
        low, high = int(a * count), int(np.ceil(b * count))
        self.points = mobject.points
        self.triangles = mobject.triangles[low:high]
        faces = mobject.faces
        if len(faces):
            # Faces made of triangles in order, the same number each.
            per_face = count // len(faces)
            shown = slice(low // per_face, -(-high // per_face))
            self.faces = faces[shown]
            if len(mobject.stroke_rgbas) == len(faces) > 1:
                self.stroke_rgbas = mobject.stroke_rgbas[shown]
        return self

    # Shape

    def get_wireframe(
        self, color: ParsableManimColor = LIGHT_GREY, stroke_width: float = 1
    ) -> VGroup:
        """The edges of the triangles, as lines drawn by both renderers."""
        edges = np.sort(self.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        lines = VGroup()
        for start, end in np.unique(edges, axis=0):
            lines.add(VMobject().set_points_as_corners(self.points[[start, end]]))
        return lines.set_stroke(color, stroke_width)


class ParametricSurface(MeshMobject):
    """A surface given by a function of two parameters, drawn as a smooth mesh.

    Parameters
    ----------
    func
        Maps parameters ``(u, v)`` to a point in space.
    u_range, v_range
        The ranges of the parameters.
    resolution
        Number of steps in ``u`` and ``v``.
    flat
        Give every quad its own vertices, so that faces can have their own color
        (needed for checkerboards) and are shaded flat.
    texture
        An image drawn onto the surface: ``u`` runs left to right across it, ``v``
        bottom to top.

    Examples
    --------
    .. code-block:: python

        sphere = ParametricSurface(
            lambda u, v: [np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)],
            u_range=[0, TAU],
            v_range=[0, PI],
        )
    """

    def __init__(
        self,
        func: Callable[[float, float], Point3DLike],
        u_range: Sequence[float] = (0, 1),
        v_range: Sequence[float] = (0, 1),
        resolution: int | Sequence[int] = 32,
        flat: bool = False,
        **kwargs: Any,
    ) -> None:
        self.func = func
        self.u_range: tuple[float, float] = _pair(u_range, "u_range")
        self.v_range: tuple[float, float] = _pair(v_range, "v_range")
        self.resolution: tuple[int, int] = (
            (resolution, resolution)
            if isinstance(resolution, int)
            else _pair(resolution, "resolution")
        )
        self.flat = flat
        super().__init__(**kwargs)

    def _become(self, mobject: Mobject, *, match_style: bool) -> None:
        if not isinstance(mobject, ParametricSurface):
            raise TypeError("A parametric surface can only become another surface.")
        super()._become(mobject, match_style=match_style)
        if match_style:
            self.resolution = mobject.resolution
            self.flat = mobject.flat
            self.u_range = mobject.u_range
            self.v_range = mobject.v_range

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

    def set_fill_by_value(
        self,
        axes: CoordinateSystem,
        colorscale: Sequence[ParsableManimColor],
        axis: int = 2,
    ) -> Self:
        """Color the surface by one coordinate of its points, measured on ``axes``.

        Parameters
        ----------
        axes
            The axes the surface is plotted on.
        colorscale
            Colors evenly spread over the range of that coordinate on the axes.
        axis
            The coordinate: 0, 1 or 2 for x, y or z.
        """
        values = np.asarray(axes.point_to_coords(self.points))[:, axis]
        low, high = getattr(axes, ("x_range", "y_range", "z_range")[axis])[:2]
        return self.set_vertex_colors(
            _colorscale(values, colorscale, low, high, self.rgbas[0, 3])
        )

    def pointwise_become_partial(self, mobject: Mobject, a: float, b: float) -> Self:
        """Show the part of ``mobject`` from proportion ``a`` to ``b`` of ``v``.

        Points outside are moved onto the edge of the shown part, so the triangles stay
        the same and the partial surface can be animated like the whole one.
        """
        if not isinstance(mobject, ParametricSurface):
            raise TypeError("A partial surface requires a ParametricSurface.")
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


class PolygonFace(MeshMobject):
    """A flat polygon as a mesh: one face, its corners in order around it.

    The faces of :class:`.Cube`, :class:`.Prism` and the polyhedra are of this kind.
    Fill and outline are set as for other meshes.

    Parameters
    ----------
    corners
        The corners of the polygon, in order around it.
    kwargs
        Further arguments of :class:`MeshMobject`, for example ``color``, ``opacity``
        or ``material``.
    """

    def __init__(self, *corners: Point3DLike, **kwargs: Any) -> None:
        corners_array = np.asarray(corners, dtype=float)
        count = len(corners_array)
        # A fan of triangles from the first corner (the polygon is convex).
        triangles = np.array([[0, i, i + 1] for i in range(1, count - 1)])
        super().__init__(points=corners_array, triangles=triangles, **kwargs)
        self.faces = np.arange(count)[None, :]

    def set_corners(self, *corners: Point3DLike) -> Self:
        """Move the corners of the polygon, keeping their number."""
        self.points = np.asarray(corners, dtype=float)
        return self


def _interpolate_material(start: Material, end: Material, alpha: float) -> Material:
    """The material at progress ``alpha`` from ``start`` to ``end``.

    Two :class:`.PbrMaterial` materials interpolate their parameters; at ``alpha`` 1 the
    result is ``end`` itself. Between other materials, the material switches to
    ``end`` when ``alpha`` reaches 1.
    """
    if alpha >= 1 or start == end:
        return end
    if isinstance(start, PbrMaterial) and isinstance(end, PbrMaterial):
        if alpha <= 0:
            return start
        return PbrMaterial(
            roughness=(1 - alpha) * start.roughness + alpha * end.roughness,
            metallic=(1 - alpha) * start.metallic + alpha * end.metallic,
            emissive=(
                (1 - alpha) * start.emissive[0] + alpha * end.emissive[0],
                (1 - alpha) * start.emissive[1] + alpha * end.emissive[1],
                (1 - alpha) * start.emissive[2] + alpha * end.emissive[2],
            ),
        )
    return start


def _pair(values: Sequence[T], name: str) -> tuple[T, T]:
    """``values`` as a pair; raises if it does not have two entries."""
    if len(values) != 2:
        raise ValueError(f"{name} needs two values, not {len(values)}: {values!r}")
    return values[0], values[1]


def _mixed_rgbas(
    start: FloatRGBA_Array, end: FloatRGBA_Array, alpha: float
) -> FloatRGBA_Array:
    """The colors at progress ``alpha`` from ``start`` to ``end``; the value itself
    where both are the same array, so assigning it keeps a field's version.
    """
    if start is end:
        return end
    if len(start) != len(end):
        length = max(len(start), len(end))
        start = stretch_array_to_length(start, length)
        end = stretch_array_to_length(end, length)
    return (1 - alpha) * start + alpha * end


def _load_texture(texture: str | Path | PixelArray | None) -> PixelArray:
    if texture is None:
        return np.zeros((0, 0, 4), dtype=np.uint8)
    if isinstance(texture, (str, Path)):
        path = get_full_raster_image_path(texture)
        return np.asarray(Image.open(path).convert("RGBA"))
    pixels = np.asarray(texture)
    if pixels.ndim == 3 and pixels.shape[2] == 3:
        alpha = np.full(pixels.shape[:2] + (1,), 255, dtype=pixels.dtype)
        pixels = np.concatenate((pixels, alpha), axis=2)
    return pixels


def _colorscale(
    values: FloatArray,
    colorscale: Iterable[ParsableManimColor],
    low: float,
    high: float,
    alpha: float,
) -> FloatRGBA_Array:
    """RGBA values for ``values``, from colors evenly spread from ``low`` to ``high``
    (values beyond them get the first or last color). With ``low == high``, values up
    to it get the first color and values above it the last.
    """
    stops = np.array([color_to_rgba(color) for color in colorscale], dtype=float)
    values = np.asarray(values, dtype=float)
    if len(stops) == 1:
        rgbas = np.repeat(stops, len(values), axis=0)
    else:
        if high == low:
            t = (values > high).astype(float)
        else:
            t = np.clip((values - low) / (high - low), 0, 1)
        t = t * (len(stops) - 1)
        index = np.minimum(t.astype(int), len(stops) - 2)
        fraction = (t - index)[:, None]
        # As interpolate_color: the stops' RGBA values mixed linearly.
        rgbas = (1 - fraction) * stops[index] + fraction * stops[index + 1]
    rgbas[:, 3] = alpha
    return rgbas
