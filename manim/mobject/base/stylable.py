"""Mobjects with a fill, an outline and a material: paths and meshes."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from manim.mobject.mobject import Mobject
from manim.utils.color import PURE_YELLOW
from manim.utils.iterables import make_even

if TYPE_CHECKING:
    from typing import Self

    from manim.utils.color import ManimColor, ParsableManimColor

__all__ = ["Stylable", "stylable_members"]


class Stylable(Mobject):
    """A mobject with a fill, an outline and a material: :class:`.VMobject` (paths)
    and :class:`.MeshMobject` (meshes).

    The styling methods are written once here. With ``family``, each applies to this
    mobject and to the :class:`Stylable` mobjects of its family; other mobjects in it
    (images, point clouds, plain groups) are passed over, and their own
    :class:`Stylable` members are reached. Without it, only to this mobject.

    A subclass says how it keeps its own style by implementing the private methods
    ``_set_own_fill``, ``_set_own_stroke`` and ``_own_style``; the public methods
    call them for each mobject they reach.
    """

    # What a subclass implements: its own style, not its family's.

    def _set_own_fill(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None,
        opacity: float | Iterable[float] | None,
    ) -> None:
        """Set this mobject's fill color and opacity (``None``: keep it)."""
        raise NotImplementedError(f"{type(self).__name__} must implement _set_own_fill")

    def _set_own_stroke(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None,
        width: float | None,
        opacity: float | Iterable[float] | None,
        background: bool,
    ) -> None:
        """Set this mobject's outline (``None``: keep it); with ``background``, the
        outline drawn behind the fill, if it has one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _set_own_stroke"
        )

    def _own_style(self, simple: bool) -> dict[str, Any]:
        """This mobject's style, as :meth:`set_style` takes it."""
        raise NotImplementedError(f"{type(self).__name__} must implement _own_style")

    def _set_own_style(self, **style: Any) -> None:
        """Set this mobject's style from what :meth:`get_style` gives; a subclass with
        more than a fill and an outline extends it (and calls this).
        """
        self._set_own_fill(style.get("fill_color"), style.get("fill_opacity"))
        self._set_own_stroke(
            style.get("stroke_color"),
            style.get("stroke_width"),
            style.get("stroke_opacity"),
            background=False,
        )

    def _fade_own(self, factor: float) -> None:
        """Scale this mobject's fill and outline opacities by ``factor``."""
        self._set_own_fill(None, factor * self.get_fill_opacity())
        self._set_own_stroke(
            None, None, factor * self.get_stroke_opacity(), background=False
        )
        background = self._background_stroke()
        if background is not None:
            self._set_own_stroke(None, None, factor * background[1], background=True)

    def _background_stroke(self) -> tuple[float, float] | None:
        """The width and opacity of the outline drawn behind the fill, or ``None``
        without one (meshes).
        """
        return None

    # The family

    def _styled(self, family: bool) -> list[Stylable]:
        """This mobject and, with ``family``, the :class:`Stylable` mobjects of its
        family (see :func:`stylable_members`).
        """
        return stylable_members(self) if family else [self]

    def _others(self, family: bool) -> list[Mobject]:
        """With ``family``, the mobjects of the family that are not
        :class:`Stylable` (images, point clouds) and style themselves their own way.
        """
        if not family:
            return []
        return [mob for mob in self.get_family()[1:] if not isinstance(mob, Stylable)]

    # Public styling methods

    def set_fill(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None = None,
        opacity: float | Iterable[float] | None = None,
        family: bool = True,
    ) -> Self:
        """Set the fill color and opacity (and, with ``family``, those of the
        :class:`Stylable` mobjects of the family). A list of colors or opacities is a
        gradient; meshes take its first stop.
        """
        for mob in self._styled(family):
            mob._set_own_fill(color, opacity)
        return self

    def set_stroke(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | None = None,
        width: float | None = None,
        opacity: float | Iterable[float] | None = None,
        background: bool = False,
        family: bool = True,
    ) -> Self:
        """Set the outline: color, width and opacity (and, with ``family``, those of
        the :class:`Stylable` mobjects of the family). With ``background``, the
        outline drawn behind the fill (paths have one, meshes do not).
        """
        for mob in self._styled(family):
            mob._set_own_stroke(color, width, opacity, background)
        return self

    def set_style(self, family: bool = True, **style: Any) -> Self:
        """Set the fill and the outline, as :meth:`get_style` gives them (and, with
        ``family``, those of the :class:`Stylable` mobjects of the family). Keys a
        mobject has no use for are passed over.
        """
        for mob in self._styled(family):
            mob._set_own_style(**style)
        return self

    def get_style(self, simple: bool = False) -> dict[str, Any]:
        """The style, as :meth:`set_style` takes it. With ``simple``, one color and
        opacity each.
        """
        return self._own_style(simple)

    def match_style(self, mobject: Mobject, family: bool = True) -> Self:
        """Take the style of ``mobject`` (and, with ``family``, give the submobjects
        the styles of ``mobject``'s submobjects, paired as well as possible).
        """
        source = _style_source(mobject)
        if source is not None:
            self._set_own_style(**source.get_style())
        if family:
            _match_submobject_styles(self.submobjects, mobject)
        return self

    def set_color(
        self,
        color: ParsableManimColor = PURE_YELLOW,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        """Set the fill and outline color (and, with ``family``, those of the
        :class:`Stylable` mobjects of the family). ``alpha`` sets the fill's opacity.
        """
        for mob in self._styled(family):
            mob._set_own_fill(color, alpha)
            mob._set_own_stroke(color, None, None, background=False)
        # Other mobjects of the family (images, point clouds) take the color their
        # own way, each on its own: the family is walked once.
        for other in self._others(family):
            other.set_color(color, family=False)
        return self

    def set_opacity(self, opacity: float, family: bool = True) -> Self:
        """Set the fill and outline opacity (and, with ``family``, those of the
        other mobjects of the family).
        """
        for mob in self._styled(family):
            mob._set_own_fill(None, opacity)
            mob._set_own_stroke(None, None, opacity, background=False)
            mob._set_own_stroke(None, None, opacity, background=True)
        for other in self._others(family):
            if hasattr(type(other), "set_opacity"):
                other.set_opacity(opacity, family=False)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        """Scale the fill and outline opacities by ``1 - darkness`` (and, with
        ``family``, those of the other mobjects of the family).
        """
        for mob in self._styled(family):
            mob._fade_own(1.0 - darkness)
        for other in self._others(family):
            other.fade(darkness, family=False)
        return self

    def get_fill_color(self) -> ManimColor | None:
        """The fill color (of a gradient, the first)."""
        color: ManimColor | None = self._own_style(simple=True)["fill_color"]
        return color

    def get_fill_opacity(self) -> float:
        """The fill opacity (of several, the first)."""
        return float(self._own_style(simple=True)["fill_opacity"])

    def get_stroke_color(self) -> ManimColor | None:
        """The outline color (of a gradient, the first)."""
        color: ManimColor | None = self._own_style(simple=True)["stroke_color"]
        return color

    def get_stroke_width(self) -> float:
        """The outline width."""
        return float(self._own_style(simple=True)["stroke_width"])

    def get_stroke_opacity(self) -> float:
        """The outline opacity (of several, the first)."""
        return float(self._own_style(simple=True)["stroke_opacity"])


def stylable_members(mobject: Mobject, outermost: bool = False) -> list[Stylable]:
    """The :class:`Stylable` mobjects of ``mobject``'s family, in family order
    (``mobject`` itself first, if it is one). With ``outermost``, only those not
    inside another :class:`Stylable` member: each of them styles its own family.
    """
    if not outermost:
        return [mob for mob in mobject.get_family() if isinstance(mob, Stylable)]
    found: list[Stylable] = []
    pending = [mobject]
    while pending:
        mob = pending.pop(0)
        if isinstance(mob, Stylable):
            found.append(mob)
        else:
            pending[:0] = mob.submobjects
    return found


def _style_source(mobject: Mobject) -> Stylable | None:
    """The mobject whose style ``mobject`` has: itself if :class:`Stylable`, else
    the first :class:`Stylable` of its family, preferring one with points (a plain
    group of paths). :meth:`.Group.get_style` reads the same one.
    """
    members = stylable_members(mobject)
    if not members:
        return None
    return next((mob for mob in members if mob.has_points()), members[0])


def _match_submobject_styles(submobjects: list[Mobject], other: Mobject) -> None:
    """Match the styles of ``submobjects`` to those of ``other``'s submobjects, or to
    ``other`` itself if it has none (the family part of
    :meth:`Stylable.match_style`). Submobjects without a style are passed over.
    """
    if not submobjects:
        return
    others = other.submobjects or [other]
    for sm1, sm2 in zip(*make_even(submobjects, others), strict=True):
        if isinstance(sm1, Stylable):
            sm1.match_style(sm2)
        elif sm1.submobjects:
            _match_submobject_styles(sm1.submobjects, sm2)


def _scale_strokes(mobjects: Iterable[Mobject], factor: float) -> None:
    """Scale the outline widths of the :class:`Stylable` mobjects among
    ``mobjects`` by ``factor`` (``scale(..., scale_stroke=True)``); each keeps its
    width relative to its size, and an outline of width 0 stays 0.
    """
    for mob in mobjects:
        if not isinstance(mob, Stylable):
            continue
        mob._set_own_stroke(
            None, factor * mob.get_stroke_width(), None, background=False
        )
        background = mob._background_stroke()
        if background is not None:
            mob._set_own_stroke(None, factor * background[0], None, background=True)
