"""Mobjects made of triangles: surfaces with lighting and textures.

The OpenGL renderer draws them as meshes, with depth testing and lighting per pixel;
the Cairo renderer as one polygon per face, sorted far to near and lit per face.
:class:`.Surface` and the 3D primitives (:class:`.Sphere`, :class:`.Torus`, ...) are
parametric surfaces of this kind.

A mesh has a :mod:`material <manim.appearance.material>`: :class:`.PbrMaterial` (the default)
lights it by the scene's lights (:mod:`manim.mobject.light`), :class:`.UnlitMaterial` shows its
colors as they are.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from PIL import Image

from manim.appearance.material import Material, PbrMaterial, interpolate_material
from manim.appearance.paint import (
    Paint,
    SolidColor,
    VertexColors,
    interpolate_paint,
    painted,
    sample_paint,
)
from manim.mobject.mobject import (
    Mobject,
    _match_submobject_styles,
    _parts_supporting,
    _supports,
)
from manim.mobject.types.vectorized_mobject import VGroup, VMobject
from manim.utils._mesh_faces import faces_or_triangles
from manim.utils.color import (
    BLACK,
    BLUE_D,
    LIGHT_GREY,
    PURE_YELLOW,
    ManimColor,
    ParsableManimColor,
    color_to_rgba,
)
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

    from manim.typing import (
        Face_Array,
        FloatArray,
        FloatRGBA_Array,
        FloatRGBALike_Array,
        PixelArray,
        Point3D_Array,
        Point3DLike,
        TriangleIndices_Array,
        UV_Array,
        UVLike_Array,
        Vector3DLike,
    )

__all__ = ["MeshMobject", "PolygonFace"]


class _MeshPaint(NamedTuple):
    """The paint given to a mesh and the colors attached to it at that time.

    Both travel together through copies, replacement and interpolation.
    Moving the mesh does not move its colors to other vertices.
    """

    paint: Paint
    samples: Paint
    # For opacity stops on a gradient or a field, keep the original sampling
    # locations, not the positions after a move. Solids need no locations.
    locations: Point3D_Array | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> _MeshPaint:
        return self

    @classmethod
    def sample(cls, paint: Paint, points: Point3D_Array) -> _MeshPaint:
        if isinstance(paint, SolidColor) or not len(points):
            return cls(paint, paint)
        if isinstance(paint, VertexColors) and len(paint.rgbas) == len(points):
            return cls(paint, paint)
        points.flags.writeable = False
        return cls(paint, VertexColors(sample_paint(paint, points)), points)

    def with_opacity(self, opacity: float | Iterable[float] | None) -> _MeshPaint:
        paint = painted(self.paint, None, opacity)
        if self.locations is not None:
            return self.sample(paint, self.locations)
        if self.samples is self.paint:
            return _MeshPaint(paint, paint)
        return _MeshPaint(paint, self.samples.with_opacity(paint.opacities.tolist()))

    def faded(self, darkness: float) -> _MeshPaint:
        if darkness == 0:
            return self
        paint = self.paint.faded(darkness)
        samples = paint if self.paint is self.samples else self.samples.faded(darkness)
        return _MeshPaint(paint, samples, self.locations)

    def interpolate(self, end: _MeshPaint, alpha: float) -> _MeshPaint:
        if alpha == 0 or (self.paint is end.paint and self.samples is end.samples):
            return self
        if alpha == 1:
            return end
        paint = interpolate_paint(self.paint, end.paint, alpha)
        colors = _mixed_rgbas(self.samples.rgbas, end.samples.rgbas, alpha)
        return _MeshPaint(paint, VertexColors(colors))


class MeshMobject(Mobject):
    """A mobject made of triangles.

    Parameters
    ----------
    points
        The vertices, shape ``(n, 3)``.
    triangles
        Indices into ``points``, three per triangle, shape ``(m, 3)``.
    fill_color, fill_opacity
        The fill, as :meth:`set_fill` takes it: one color and opacity for the whole
        mesh, or several for a gradient. The opacity defaults to the color's alpha, or
        1. :meth:`set_vertex_colors` sets one color per vertex.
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
        The outlines of the faces (see :attr:`faces`), as :meth:`set_stroke` takes
        them; no outlines by default.
    color
        The color of the fill and the outlines. As for a :class:`.VMobject`,
        ``fill_color`` and ``stroke_color`` take precedence.
    """

    #: Vertex indices, three per triangle (int32, as renderers upload them).
    triangles: ArrayField[TriangleIndices_Array] = ArrayField(np.int32)
    #: Polygons, as vertex indices in order around each, that the mesh is made of
    #: (quads for parametric surfaces). Empty means the triangles.
    faces: ArrayField[Face_Array] = ArrayField(np.int32)
    _fill: Field[_MeshPaint] = Field()
    uvs: ArrayField[UV_Array] = ArrayField(np.float64)
    #: RGBA pixels, one byte per channel; empty without a texture.
    texture: ArrayField[PixelArray] = ArrayField(np.uint8)
    material: Field[Material] = Field()
    depth_test: Field[bool] = Field()
    _stroke: Field[_MeshPaint] = Field()
    stroke_width: Field[float] = CoercedField(_non_negative_float)

    def __init__(
        self,
        points: Point3D_Array | None = None,
        triangles: TriangleIndices_Array | None = None,
        fill_color: ParsableManimColor
        | Iterable[ParsableManimColor]
        | Paint
        | None = None,
        fill_opacity: float | Iterable[float] | None = None,
        material: Material | None = None,
        depth_test: bool = True,
        texture: str | Path | PixelArray | None = None,
        uvs: UVLike_Array | None = None,
        stroke_color: ParsableManimColor
        | Iterable[ParsableManimColor]
        | Paint
        | None = None,
        stroke_width: float = 0,
        stroke_opacity: float | Iterable[float] | None = None,
        color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(color, Iterator):
            color = list(color)  # used twice
        if fill_color is None:
            fill_color = BLUE_D if color is None else color
        if stroke_color is None:
            stroke_color = LIGHT_GREY if color is None else color
        self.triangles = np.zeros((0, 3)) if triangles is None else triangles
        self.faces = np.zeros((0, 3))
        self.stroke_width = stroke_width
        # Paints are sampled at the vertices when set (see fill): they stay on the
        # vertices as the mesh moves. There are none yet: see _sample_paints.
        opaque = SolidColor(BLACK)
        self.stroke = painted(opaque, stroke_color, stroke_opacity)
        self.fill = painted(opaque, fill_color, fill_opacity)
        self.uvs = np.zeros((0, 2)) if uvs is None else np.asarray(uvs)
        self.texture = _load_texture(texture)
        self.material = PbrMaterial() if material is None else material
        self.depth_test = depth_test
        super().__init__(color=self.fill.colors[0], **kwargs)
        if points is not None:
            self.points = points
            self._sample_paints()

    # Colors

    def init_colors(self, propagate_colors: bool = True) -> Self:
        """Put the paints the constructor was given on the generated points."""
        self._sample_paints()
        return self

    def _sample_paints(self) -> None:
        """Sample the paints of the constructor, which were set before there were
        points to sample them at.
        """
        if not isinstance(self.fill, SolidColor):
            self.fill = self.fill
        if not isinstance(self.stroke, SolidColor):
            self.stroke = self.stroke

    def _parts(self, method: str) -> list[Mobject]:
        """The submobjects that have ``method`` (paths and meshes; a cylinder's
        caps), looking into the submobjects of those that do not.
        """
        return _parts_supporting(self, method)

    def _own_points(self) -> Point3D_Array:
        """The points, or none while the constructor has not set them yet."""
        points: Point3D_Array | None = self.__dict__.get("points")
        return np.zeros((0, 3)) if points is None else points

    @property
    def fill(self) -> Paint:
        """The fill paint. Assignment samples it at the current vertices."""
        return self._fill.paint

    @fill.setter
    def fill(self, paint: Paint) -> None:
        self._fill = _MeshPaint.sample(paint, self._own_points())
        if len(self.rgbas):
            self.color = ManimColor(self.rgbas[0, :3])

    @property
    def stroke(self) -> Paint:
        """The outline paint. Assignment samples it at the face centers."""
        return self._stroke.paint

    @stroke.setter
    def stroke(self, paint: Paint) -> None:
        points = self._own_points()
        if len(points) and not isinstance(paint, SolidColor):
            faces = self.get_faces()
            if len(faces):
                points = points[faces].mean(axis=1)
        self._stroke = _MeshPaint.sample(paint, points)

    @property
    def rgbas(self) -> FloatRGBA_Array:
        """The fill colors: one row for the whole mesh or one per vertex."""
        return self._fill.samples.rgbas

    @rgbas.setter
    def rgbas(self, colors: FloatRGBALike_Array) -> None:
        self.set_vertex_colors(colors)

    @property
    def stroke_rgbas(self) -> FloatRGBA_Array:
        """The outline colors: one row for the whole mesh or one per face."""
        return self._stroke.samples.rgbas

    @stroke_rgbas.setter
    def stroke_rgbas(self, colors: FloatRGBALike_Array) -> None:
        self.set_outline_colors(colors)

    def set_fill(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None = None,
        opacity: float | Iterable[float] | None = None,
        family: bool = True,
    ) -> Self:
        """Set the fill (and, with ``family``, that of the submobjects) as paths
        take it (see :func:`.painted`): a color, a list of colors (a gradient) or a
        paint, sampled at the vertices.
        """
        if isinstance(color, Iterator):
            color = list(color)
        if isinstance(opacity, Iterator):
            opacity = list(opacity)
        if family:
            for part in self._parts("set_fill"):
                part.set_fill(color, opacity, family=True)
        if color is None and opacity is None:
            return self
        # A list of opacities can turn a solid into a gradient, which
        # needs its first sampling. Existing gradients keep their locations.
        if color is None and not isinstance(self.fill, SolidColor):
            self._fill = self._fill.with_opacity(opacity)
        else:
            self.fill = painted(self.fill, color, opacity)
        return self

    def set_stroke(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None = None,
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
        if color is not None or (
            opacity is not None and isinstance(self.stroke, SolidColor)
        ):
            self.stroke = painted(self.stroke, color, opacity)
        elif opacity is not None:
            self._stroke = self._stroke.with_opacity(opacity)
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
        *,
        fill: Paint | None = None,
        stroke: Paint | None = None,
        **vmobject_style: Any,
    ) -> Self:
        """Set the fill and the outlines of the faces.

        Takes the style of a :class:`.VMobject` as :meth:`.VMobject.get_style`
        gives it: the paints ``fill`` and ``stroke`` take the place of the colors.
        The other arguments of :meth:`.VMobject.set_style` (background strokes) have
        no effect on meshes.
        """
        self.set_fill(
            fill if fill is not None else fill_color, fill_opacity, family=family
        )
        return self.set_stroke(
            stroke if stroke is not None else stroke_color,
            stroke_width,
            stroke_opacity,
            family=family,
        )

    def get_style(self, simple: bool = False) -> dict[str, Any]:
        """The fill and outline, as :meth:`set_style` takes them: with ``simple``,
        one color and opacity each; otherwise the paints (``fill``, ``stroke``) and
        the width, as for paths.
        """
        if not simple:
            return {
                "fill": self.fill,
                "stroke": self.stroke,
                "stroke_width": self.stroke_width,
            }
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
        self.set_style(**mobject.get_style(), family=False)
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
        self._fill = self._fill.faded(darkness)
        self._stroke = self._stroke.faded(darkness)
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

    def set_material(self, material: Material, family: bool = True) -> Self:
        """Set how the mesh (and, with ``family``, the submobjects that have a
        material) is lit: :class:`.PbrMaterial` by the scene's lights,
        :class:`.UnlitMaterial` in its colors as they are.
        """
        self.material = material
        if family:
            for part in self._parts("set_material"):
                part.set_material(material, family=True)
        return self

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
        :class:`.Surface` have); a :class:`ValueError` says when faces share one.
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

    def set_outline_colors(self, rgbas: FloatRGBALike_Array) -> Self:
        """Give every face's outline its own color, as an ``(m, 4)`` array of RGBA
        values, one row per face (the stroke becomes :class:`.VertexColors`).
        """
        colors = VertexColors(rgbas)
        self._stroke = _MeshPaint(colors, colors)
        return self

    def set_vertex_colors(self, rgbas: FloatRGBALike_Array) -> Self:
        """Give every vertex its own color, as an ``(n, 4)`` array of RGBA values
        (the fill becomes :class:`.VertexColors`).
        """
        self.fill = VertexColors(rgbas)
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
            self._stroke = mobject._stroke
            self.uvs = mobject.uvs
            self.texture = mobject.texture
            self.depth_test = mobject.depth_test
            self.material = mobject.material
            self._fill = mobject._fill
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
        self._fill = mobject1._fill.interpolate(mobject2._fill, alpha)
        self._stroke = mobject1._stroke.interpolate(mobject2._stroke, alpha)
        start_width, end_width = mobject1.stroke_width, mobject2.stroke_width
        # Equal widths stay the value they are: mixing them can round it.
        self.stroke_width = (
            end_width
            if start_width == end_width
            else float((1 - alpha) * start_width + alpha * end_width)
        )
        self.material = interpolate_material(
            mobject1.material, mobject2.material, alpha
        )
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
                self.set_outline_colors(mobject.stroke_rgbas[shown])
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


class PolygonFace(MeshMobject):
    """A flat polygon as a mesh: one face, its corners in order around it.

    The faces of :class:`.Cube`, :class:`.Prism` and the polyhedra are of this kind.
    Fill and outline are set as for other meshes.

    Parameters
    ----------
    corners
        The corners of the polygon, in order around it.
    kwargs
        Further arguments of :class:`MeshMobject`, for example ``fill_color``,
        ``fill_opacity`` or ``material``.
    """

    def __init__(self, *corners: Point3DLike, **kwargs: Any) -> None:
        corners_array = np.asarray(corners, dtype=float)
        count = len(corners_array)
        # A fan of triangles from the first corner (the polygon is convex).
        triangles = np.array([[0, i, i + 1] for i in range(1, count - 1)])
        super().__init__(points=corners_array, triangles=triangles, **kwargs)
        self.faces = np.arange(count)[None, :]
        # The outline is that of the polygon now, not those of the triangles.
        self._sample_paints()

    def set_corners(self, *corners: Point3DLike) -> Self:
        """Move the corners of the polygon, keeping their number."""
        self.points = np.asarray(corners, dtype=float)
        return self


def _mixed_rgbas(
    start: FloatRGBA_Array, end: FloatRGBA_Array, alpha: float
) -> FloatRGBA_Array:
    """Blend vertex colors, expanding a single color to the other mesh's count."""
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
