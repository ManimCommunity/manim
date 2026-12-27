"""Base classes for objects that can be displayed."""

from __future__ import annotations

__all__ = ["Mobject", "Group", "override_animate"]


import copy
import functools
import inspect
import itertools as it
import math
import operator as op
import random
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, MutableSet, Sequence
from contextlib import suppress
from functools import partialmethod, reduce
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, cast, overload

import numpy as np
from typing_extensions import TypeVar

from manim.data_structures import MethodWithArgs

from .._config import config, logger
from ..appearance.paint import Paint
from ..constants import *
from ..utils.color import (
    BLACK,
    PURE_YELLOW,
    WHITE,
    ManimColor,
    ParsableManimColor,
    color_gradient,
    interpolate_color,
)
from ..utils.exceptions import MultiAnimationOverrideException
from ..utils.iterables import (
    list_difference_update,
    make_even,
    remove_list_redundancies,
)
from ..utils.paths import straight_path
from ..utils.simple_functions import clip
from ..utils.space_ops import angle_between_vectors, normalize, rotation_matrix
from ..utils.versioned_fields import (
    ArrayField,
    Field,
    check_assigned_fields,
    check_overridden_fields,
    copy_versions,
    is_immutable,
    restore_fields,
)

if TYPE_CHECKING:
    from typing import Self, TypeAlias

    import numpy.typing as npt
    from PIL import Image

    from manim.mobject.types.point_cloud_mobject import Point
    from manim.typing import (
        FunctionOverride,
        MappingFunction,
        MatrixMN,
        MultiMappingFunction,
        PathFuncType,
        Point3D,
        Point3D_Array,
        Point3DLike,
        Point3DLike_Array,
        Vector3D,
        Vector3DLike,
    )

    from ..animation.animation import Animation
    from ..appearance.material import Material
    from ..camera import Camera
    from ..renderer.protocol import RendererFactory


#: The type of the submobjects of a :class:`Mobject`.
M = TypeVar("M", bound="Mobject[Any]", default="Mobject[Any]", covariant=True)

_TimeBasedUpdater: TypeAlias = Callable[["Mobject", float], object]
_NonTimeBasedUpdater: TypeAlias = Callable[["Mobject"], object]
_Updater: TypeAlias = _NonTimeBasedUpdater | _TimeBasedUpdater


_UIDS = it.count(1)


class _FixedOrientation:
    """How a mobject with a fixed orientation is placed: by the point it keeps
    facing the camera from (see :meth:`Mobject.fix_orientation`).

    One of:

    - ``center_of``: the center of a mobject, followed as it moves (the mobject
      itself, or the group it was fixed with);
    - ``point``: a point that does not move (``use_static_center_func``);
    - ``func``: a function giving the point (``center_func``).

    A copy behaves as the copied object: the center of a mobject copied along (a
    whole group) becomes the center of that mobject's copy, and the center of a
    mobject not copied along (a member copied alone) becomes the copy's own center.
    Points and functions stay as they are.
    """

    __slots__ = ("center_of", "func", "owner", "point")

    def __init__(
        self,
        owner: Mobject,
        *,
        center_of: Mobject | None = None,
        point: Point3D | None = None,
        func: Callable[[], Point3D] | None = None,
    ) -> None:
        #: The mobject this anchor places: a copy of it decides what the copy follows.
        self.owner = owner
        self.center_of = center_of
        self.point = point
        self.func = func

    def anchor(self) -> Point3D:
        """The point the mobject faces the camera from, now."""
        if self.center_of is not None:
            return self.center_of.get_center()
        if self.point is not None:
            return self.point
        assert self.func is not None
        return self.func()

    def _hash_state(self) -> dict[str, Any]:
        """Include the mobject we follow, even if it is not a scene root.

        The play cache numbers repeated references, so a group can refer back
        to this member without hashing it a second time.
        """
        return {"point": self.point, "func": self.func, "center_of": self.center_of}

    def __deepcopy__(self, clone_from_id: dict[int, Any]) -> _FixedOrientation:
        # Mobject.__deepcopy__ registers the copy before copying attributes.
        owner_copy = clone_from_id.get(id(self.owner), self.owner)
        if self.center_of is None:
            return _FixedOrientation(owner_copy, point=self.point, func=self.func)
        followed = clone_from_id.get(id(self.center_of), owner_copy)
        return _FixedOrientation(owner_copy, center_of=followed)


def _checking_fields(
    owner: type[Mobject], init: Callable[..., None]
) -> Callable[..., None]:
    """``init``, the ``__init__`` of ``owner``, run with
    :func:`~.check_assigned_fields` when it finishes an object's construction: when
    ``owner`` is the most derived class of the object that defines ``__init__``. So a
    subclass may assign fields after calling ``super().__init__()``.
    """

    @functools.wraps(init)
    def __init__(self: Mobject, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        cls: type = type(self)
        if _init_owner(cls) is owner:
            check_assigned_fields(self)

    return __init__


@functools.cache
def _init_owner(cls: type) -> type:
    """The most derived class of ``cls`` that defines ``__init__``."""
    return next(k for k in cls.__mro__ if "__init__" in vars(k))


class Mobject(Generic[M]):
    """Mathematical Object: base class for objects that can be displayed on screen.

    Attributes
    ----------
    submobjects : List[:class:`Mobject`]
        The contained objects.
    uid : :class:`int`
        Identifies the mobject within the running process; copies get a new one.
    points : :class:`numpy.ndarray`
        The points of the objects. The array is read-only: to change the points,
        assign a new array.

        .. seealso::

            :class:`~.VMobject`

    """

    submobjects: list[M]
    points: ArrayField[Point3D_Array] = ArrayField(np.float64)
    z_index: Field[float] = Field()
    #: Whether the mobject is drawn as if the camera were at its default position
    #: (see :meth:`fix_in_frame`).
    is_fixed_in_frame: Field[bool] = Field()
    # ``None``, or how the mobject keeps facing the camera (see
    # :meth:`fix_orientation`).
    _fixed_orientation: Field[_FixedOrientation | None] = Field()
    #: Whether the mobject is drawn from its fields alone. A class that draws from
    #: other state (computed pixels, another camera's view) sets this to ``False``,
    #: and renderers then draw it anew every frame. A subclass that overrides one of
    #: :attr:`_snapshot_methods` without setting this flag itself is taken as
    #: drawing from other state.
    _drawn_from_fields: ClassVar[bool] = True
    #: The methods a render snapshot of the mobject calls (see
    #: :mod:`manim.renderer.extract`), such as ``get_pixel_array`` of images.
    _snapshot_methods: ClassVar[tuple[str, ...]] = ()
    # uid depends on construction order; versions on edit history. ``Group[Square]()``
    # sets __orig_class__, which only matters to type checkers.
    _hash_excluded_attributes = frozenset({"uid", "_field_versions", "__orig_class__"})

    #: Attributes whose values are never modified after construction, so copies of
    #: the mobject share them instead of copying them.
    _shared_on_copy: ClassVar[frozenset[str]] = frozenset()

    original_id: str
    _original__init__: Callable[..., None]
    animation_overrides: dict[
        type[Animation],
        FunctionOverride,
    ] = {}

    @classmethod
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        check_overridden_fields(cls)
        if "_drawn_from_fields" not in cls.__dict__ and any(
            name in cls.__dict__ for name in cls._snapshot_methods
        ):
            # What it overrides may compute what is drawn: draw it anew every frame.
            cls._drawn_from_fields = False

        cls.animation_overrides = {}
        cls._add_intrinsic_animation_overrides()
        if "__init__" in cls.__dict__:
            # An __init__ that leaves a field unassigned raises when it returns.
            cls.__init__ = _checking_fields(cls, cls.__dict__["__init__"])
        cls._original__init__ = cls.__init__

    def __init__(
        self,
        color: ParsableManimColor | list[ParsableManimColor] = WHITE,
        name: str | None = None,
        dim: int = 3,
        target: Mobject | None = None,
        z_index: float = 0,
    ):
        self.uid = next(_UIDS)
        self.name = self.__class__.__name__ if name is None else name
        self.dim = dim
        self.target = target
        self.z_index = z_index
        self.is_fixed_in_frame = False
        self._fixed_orientation = None
        self.point_hash = None
        self.submobjects = []
        self.updaters: list[_Updater] = []
        self.updating_suspended = False
        self.color = ManimColor.parse(color)

        self.reset_points()
        self.generate_points()
        self.init_colors()

    def _assert_valid_submobjects(self, submobjects: Iterable[Mobject]) -> Self:
        """Check that all submobjects are actually instances of
        :class:`Mobject`, and that none of them is ``self`` (a
        :class:`Mobject` cannot contain itself).

        This is an auxiliary function called when adding Mobjects to the
        :attr:`submobjects` list.

        Parameters
        ----------
        submobjects
            The list containing values to validate.

        Returns
        -------
        :class:`Mobject`
            The Mobject itself.

        Raises
        ------
        TypeError
            If any of the values in `submobjects` is not a :class:`Mobject`.
        ValueError
            If there was an attempt to add a :class:`Mobject` as its own
            submobject.
        """
        for i, submob in enumerate(submobjects):
            if not isinstance(submob, Mobject):
                error_message = (
                    "Only values of type Mobject can be added "
                    f"as submobjects of {type(self).__name__}, but the value "
                    f"{submob} (at index {i}) is of type "
                    f"{type(submob).__name__}."
                )
                raise TypeError(error_message)
            if submob is self:
                raise ValueError(
                    f"Cannot add {type(self).__name__} as a submobject of "
                    f"itself (at index {i})."
                )
        return self

    @classmethod
    def animation_override_for(
        cls,
        animation_class: type[Animation],
    ) -> FunctionOverride | None:
        """Returns the function defining a specific animation override for this class.

        Parameters
        ----------
        animation_class
            The animation class for which the override function should be returned.

        Returns
        -------
        Optional[Callable[[Mobject, ...], Animation]]
            The function returning the override animation or ``None`` if no such animation
            override is defined.
        """
        if animation_class in cls.animation_overrides:
            return cls.animation_overrides[animation_class]

        return None

    @classmethod
    def _add_intrinsic_animation_overrides(cls) -> None:
        """Initializes animation overrides marked with the :func:`~.override_animation`
        decorator.
        """
        for method_name in dir(cls):
            # Ignore dunder methods
            if method_name.startswith("__"):
                continue

            method = getattr(cls, method_name)
            if hasattr(method, "_override_animation"):
                animation_class = method._override_animation
                cls.add_animation_override(animation_class, method)

    @classmethod
    def add_animation_override(
        cls,
        animation_class: type[Animation],
        override_func: FunctionOverride,
    ) -> None:
        """Add an animation override.

        This does not apply to subclasses.

        Parameters
        ----------
        animation_class
            The animation type to be overridden
        override_func
            The function returning an animation replacing the default animation. It gets
            passed the parameters given to the animation constructor.

        Raises
        ------
        MultiAnimationOverrideException
            If the overridden animation was already overridden.
        """
        if animation_class not in cls.animation_overrides:
            cls.animation_overrides[animation_class] = override_func
        else:
            raise MultiAnimationOverrideException(
                f"The animation {animation_class.__name__} for "
                f"{cls.__name__} is overridden by more than one method: "
                f"{cls.animation_overrides[animation_class].__qualname__} and "
                f"{override_func.__qualname__}.",
            )

    @classmethod
    def set_default(cls, **kwargs: Any) -> None:
        """Sets the default values of keyword arguments.

        If this method is called without any additional keyword
        arguments, the original default values of the initialization
        method of this class are restored.

        Parameters
        ----------

        kwargs
            Passing any keyword argument will update the default
            values of the keyword arguments of the initialization
            function of this class.

        Examples
        --------

        ::

            >>> from manim import Square, GREEN
            >>> Square.set_default(color=GREEN, fill_opacity=0.25)
            >>> s = Square(); s.color, s.fill_opacity
            (ManimColor('#83C167'), 0.25)
            >>> Square.set_default()
            >>> s = Square(); s.color, s.fill_opacity
            (ManimColor('#FFFFFF'), 0.0)

        .. manim:: ChangedDefaultTextcolor
            :save_last_frame:

            config.background_color = WHITE

            class ChangedDefaultTextcolor(Scene):
                def construct(self):
                    Text.set_default(color=BLACK)
                    self.add(Text("Changing default values is easy!"))

                    # we revert the colour back to the default to prevent a bug in the docs.
                    Text.set_default(color=WHITE)

        """
        if kwargs:
            # Apparently mypy does not correctly understand `partialmethod`:
            #   see https://github.com/python/mypy/issues/8619
            cls.__init__ = partialmethod(cls.__init__, **kwargs)  # type: ignore[assignment]
        else:
            # error: Cannot assign to a method  [method-assign]
            cls.__init__ = cls._original__init__

    @property
    def animate(self) -> _AnimationBuilder | Self:
        """Used to animate the application of any method of :code:`self`.

        Any method called on :code:`animate` is converted to an animation of applying
        that method on the mobject itself.

        For example, :code:`square.set_fill(WHITE)` sets the fill color of a square,
        while :code:`square.animate.set_fill(WHITE)` animates this action.

        Multiple methods can be put in a single animation once via chaining:

        ::

            self.play(my_mobject.animate.shift(RIGHT).rotate(PI))

        .. warning::

            Passing multiple animations for the same :class:`Mobject` in one
            call to :meth:`~.Scene.play` is discouraged and will most likely
            not work properly. Instead of writing an animation like

            ::

                self.play(
                    my_mobject.animate.shift(RIGHT), my_mobject.animate.rotate(PI)
                )

            make use of method chaining.

            Doing the same with multiple animations for a :class:`Mobject` and
            one of its submobjects, such as with this animation::

                group = VGroup(mobject1, mobject2)
                self.play(
                    group.animate.shift(RIGHT),
                    mobject1.animate.set_opacity(0.5),
                )

            is also discouraged.

        Keyword arguments that can be passed to :meth:`.Scene.play` can be passed
        directly after accessing ``.animate``, like so::

            self.play(my_mobject.animate(rate_func=linear).shift(RIGHT))

        This is especially useful when animating simultaneous ``.animate`` calls that
        you want to behave differently::

            self.play(
                mobject1.animate(run_time=2).rotate(PI),
                mobject2.animate(rate_func=there_and_back).shift(RIGHT),
            )

        .. seealso::

            :func:`override_animate`


        Examples
        --------

        .. manim:: AnimateExample

            class AnimateExample(Scene):
                def construct(self):
                    s = Square()
                    self.play(Create(s))
                    self.play(s.animate.shift(RIGHT))
                    self.play(s.animate.scale(2))
                    self.play(s.animate.rotate(PI / 2))
                    self.play(Uncreate(s))


        .. manim:: AnimateChainExample

            class AnimateChainExample(Scene):
                def construct(self):
                    s = Square()
                    self.play(Create(s))
                    self.play(s.animate.shift(RIGHT).scale(2).rotate(PI / 2))
                    self.play(Uncreate(s))

        .. manim:: AnimateWithArgsExample

            class AnimateWithArgsExample(Scene):
                def construct(self):
                    s = Square()
                    c = Circle()

                    VGroup(s, c).arrange(RIGHT, buff=2)
                    self.add(s, c)

                    self.play(
                        s.animate(run_time=2).rotate(PI / 2),
                        c.animate(rate_func=there_and_back).shift(RIGHT),
                    )

        .. warning::

            ``.animate``
             will interpolate the :class:`~.Mobject` between its points prior to
             ``.animate`` and its points after applying ``.animate`` to it. This may
             result in unexpected behavior when attempting to interpolate along paths,
             or rotations (see :meth:`.rotate`).
             If you want animations to consider the points between, consider using
             :class:`~.ValueTracker` with updaters instead (see :meth:`.add_updater`).

        """
        return _AnimationBuilder(self)

    @property
    def always(self) -> Self:
        """Call a method on a mobject every frame.

        This is syntactic sugar for ``mob.add_updater(lambda m: m.method(*args, **kwargs), call_updater=True)``.
        Note that this will call the method immediately. If this behavior is not
        desired, you should use :meth:`add_updater` directly.

        .. warning::

            Chaining of methods is allowed, but each method will be added
            as its own updater. If you are chaining methods, make sure they
            do not interfere with each other or you may get unexpected results.

        .. warning::

            :attr:`always` is not compatible with :meth:`.ValueTracker.get_value`, because
            the value will be computed once and then never updated again. Use :meth:`add_updater`
            if you would like to use a :class:`~.ValueTracker` to update the value.

        Example
        -------

            .. manim:: AlwaysExample

                class AlwaysExample(Scene):
                    def construct(self):
                        sq = Square().to_edge(LEFT)
                        t = Text("Hello World!")
                        t.always.next_to(sq, UP)
                        self.add(sq, t)
                        self.play(sq.animate.to_edge(RIGHT))
        """
        # can't use typing.cast because Self is under TYPE_CHECKING
        return _UpdaterBuilder(self)  # type: ignore[return-value]

    def __deepcopy__(self, clone_from_id: dict[int, Mobject]) -> Self:
        cls = self.__class__
        result = cls.__new__(cls)
        clone_from_id[id(self)] = result
        attributes = result.__dict__
        shared = cls._shared_on_copy
        # Values that cannot change are shared with the copy (see is_immutable),
        # and so are the attributes a class lists in _shared_on_copy.
        # Writing to __dict__ directly keeps field versions.
        for k, v in self.__dict__.items():
            # Paints are values that cannot change either.
            if k in shared or is_immutable(v) or isinstance(v, Paint):
                attributes[k] = v
            elif k != "_field_versions":
                attributes[k] = copy.deepcopy(v, clone_from_id)
        copy_versions(self, result)
        result.original_id = str(id(self))
        result.uid = next(_UIDS)
        return result

    def __setstate__(
        self, state: dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]
    ) -> None:
        # Pickle includes a second dictionary for subclasses with slots.
        if isinstance(state, tuple):
            state, slots = state
            for name, value in slots.items():
                setattr(self, name, value)
        vars(self).update(state)
        self.uid = next(_UIDS)
        restore_fields(self)

    def __copy__(self) -> Self:
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)
        copy_versions(self, result)
        result.uid = next(_UIDS)
        return result

    def __repr__(self) -> str:
        return str(self.name)

    def reset_points(self) -> Self:
        """Sets :attr:`points` to be an empty array."""
        self.points = np.zeros((0, self.dim))
        return self

    def init_colors(self, propagate_colors: bool = True) -> Self:
        """Initializes the colors.

        Gets called upon creation. This is an empty method that can be implemented by
        subclasses.
        """
        return self

    def generate_points(self) -> Self:
        """Initializes :attr:`points` and therefore the shape.

        Gets called upon creation. This is an empty method that can be implemented by
        subclasses.
        """
        return self

    def _insert_submobjects(self, index: int, mobjects: Sequence[M]) -> Self:
        """Common backing implementation for :meth:`add`, :meth:`add_to_back`, and
        :meth:`insert`.

        Inserts ``mobjects`` into :attr:`submobjects` such that they end up starting
        at ``index`` (following the semantics of :meth:`list.insert`). Mobjects that
        are already present are moved to the new position instead of being duplicated.
        """
        # Already-present submobjects move when reinserted, and input is deduplicated
        # by keeping the *last* (rightmost) occurrence of an element.

        self._assert_valid_submobjects(mobjects)

        if not mobjects:
            return self

        unique_mobjects = remove_list_redundancies(mobjects)
        if len(mobjects) != len(unique_mobjects):
            logger.warning(
                "Attempted adding some Mobject as a child more than once, "
                "this is not possible. Repetitions are ignored.",
            )

        if not self.submobjects:
            self.submobjects = unique_mobjects
            return self

        n = len(self.submobjects)

        # Normalize the index to be in the range [0, n] following the semantics of list.insert
        norm_index = clip(index if index >= 0 else n + index, 0, n)

        # Shortcut for the common case of adding a single mobject
        if len(unique_mobjects) == 1:
            mobject = unique_mobjects[0]
            # If the mobject is already present at or next to the provided index, we
            # don't need to do anything
            if any(
                self.submobjects[j] is mobject
                for j in (norm_index - 1, norm_index)
                if 0 <= j < n
            ):
                return self

            try:
                old_index = self.submobjects.index(mobject)
            except ValueError:  # mobject isn't already present
                self.submobjects.insert(norm_index, mobject)
                return self

            # Compensate for list shifting after popping
            new_index = norm_index if norm_index < old_index else norm_index - 1
            self.submobjects.pop(old_index)
            self.submobjects.insert(new_index, mobject)
            return self

        if norm_index >= len(self.submobjects):
            # Skip one list difference since we're just extending the list
            self.submobjects = [
                *list_difference_update(self.submobjects, unique_mobjects),
                *unique_mobjects,
            ]
        else:
            head = list_difference_update(
                it.islice(self.submobjects, norm_index), unique_mobjects
            )
            tail = list_difference_update(
                it.islice(self.submobjects, norm_index, None), unique_mobjects
            )

            self.submobjects = [*head, *unique_mobjects, *tail]
        return self

    def add(self, *mobjects: M) -> Self:  # type: ignore[misc]
        """Add mobjects as submobjects.

        The mobjects are added to :attr:`submobjects`. If a mobject to be added is
        already a submobject of ``self``, it will be moved to its new position.

        Subclasses of mobject may implement ``+`` and ``+=`` dunder methods.

        Parameters
        ----------
        mobjects
            The mobjects to add.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Raises
        ------
        :class:`ValueError`
            When a mobject tries to add itself.
        :class:`TypeError`
            When trying to add an object that is not an instance of :class:`Mobject`.

        Notes
        -----
        A mobject cannot contain itself, and it cannot contain a submobject
        more than once. The ``mobjects`` list will be deduplicated before its contents
        are added; the last (rightmost) occurrence of a duplicate mobject will be the
        one that is kept.
        If the parent mobject is displayed, the newly-added
        submobjects will also be displayed (i.e. they are automatically added
        to the parent Scene).

        See Also
        --------
        :meth:`add_to_back`
        :meth:`insert`
        :meth:`remove`

        Examples
        --------
        ::

            >>> outer = Mobject()
            >>> inner = Mobject()
            >>> outer = outer.add(inner)

        Duplicates are not added again::

            >>> outer = outer.add(inner)
            >>> len(outer.submobjects)
            1

        Only Mobjects can be added::

            >>> outer.add(3)
            Traceback (most recent call last):
            ...
            TypeError: Only values of type Mobject can be added as submobjects of Mobject, but the value 3 (at index 0) is of type int.

        Adding an object to itself raises an error::

            >>> outer.add(outer)
            Traceback (most recent call last):
            ...
            ValueError: Cannot add Mobject as a submobject of itself (at index 0).

        A given mobject cannot be added as a submobject
        twice to some parent::

            >>> parent = Mobject(name="parent")
            >>> child = Mobject(name="child")
            >>> parent.add(child, child)
            [...] WARNING  ...
            parent
            >>> parent.submobjects
            [child]

        """
        return self._insert_submobjects(len(self.submobjects), mobjects)

    # TODO: Since the addition of the private _insert_submobjects method, it has been
    # possible to insert multiple mobjects into the submobjects list at once. In the
    # future, the signature of `insert` should be changed to:
    #   def insert(
    #       self, index: int, *mobjects: Mobject
    #   ) -> Self:
    # This can either be done as part of a larger breaking change or as a gradual
    # change with a period of supporting both argument names and appropriate deprecation
    # warnings for use of the singular "mobject" keyword.

    def insert(self, index: int, mobject: M) -> Self:  # type: ignore[misc]
        """Inserts a mobject at a specific position into the submobjects list.

        If ``mobject`` is already a submobject of ``self``, it will be moved to the new
        position.

        Parameters
        ----------
        index
            The index at which
        mobject
            The mobject to be inserted.


        .. note::
            ``mobject`` will be inserted at position ``index``, but there is no
            guarantee that this will be its final position in :attr:`submobjects`, since
            the list will shift if ``mobject`` was already present at a lower index than
            ``index``.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Raises
        ------
        :class:`ValueError`
            When a mobject tries to add itself.
        :class:`TypeError`
            When trying to add an object that is not an instance of :class:`Mobject`.

        Notes
        -----
        A mobject cannot contain itself, and it cannot contain a submobject
        more than once.
        If the parent mobject is displayed, the newly-added
        submobject will also be displayed (i.e. it is automatically added
        to the parent Scene).

        See Also
        --------
        :meth:`add`
        :meth:`add_to_back`
        :meth:`remove`
        """
        return self._insert_submobjects(index, (mobject,))

    def add_to_back(self, *mobjects: M) -> Self:  # type: ignore[misc]
        """Add all passed mobjects to the back of the submobjects.

        If :attr:`submobjects` already contains any of the given mobjects, they just get moved
        to the back instead.

        Parameters
        ----------
        mobjects
            The mobjects to add.

        Returns
        -------
        :class:`Mobject`
            ``self``


        .. note::

            Technically, this is done by adding (or moving) the mobjects to
            the head of :attr:`submobjects`. The head of this list is rendered
            first, which places the corresponding mobjects behind the
            subsequent list members.

        Raises
        ------
        :class:`ValueError`
            When a mobject tries to add itself.
        :class:`TypeError`
            When trying to add an object that is not an instance of :class:`Mobject`.

        Notes
        -----
        A mobject cannot contain itself, and it cannot contain a submobject
        more than once. The ``mobjects`` list will be deduplicated before its contents
        are added; the last (rightmost) occurrence of a duplicate mobject will be the
        one that is kept.
        If the parent mobject is displayed, the newly-added
        submobjects will also be displayed (i.e. they are automatically added
        to the parent Scene).

        See Also
        --------
        :meth:`add`
        :meth:`insert`
        :meth:`remove`

        """
        return self._insert_submobjects(0, mobjects)

    def remove(self, *mobjects: Mobject) -> Self:
        """Remove submobjects.

        The mobjects are removed from :attr:`submobjects`, if they exist.

        Subclasses of mobject may implement ``-`` and ``-=`` dunder methods.

        Parameters
        ----------
        mobjects
            The mobjects to remove.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See Also
        --------
        :meth:`add`

        """
        if not self.submobjects:
            return self

        if len(mobjects) == 1:
            with suppress(ValueError):
                self.submobjects.remove(cast("M", mobjects[0]))
            return self
        self.submobjects = list_difference_update(self.submobjects, mobjects)
        return self

    def set(self, **kwargs: Any) -> Self:
        """Sets attributes.

        I.e. ``my_mobject.set(foo=1)`` applies ``my_mobject.foo = 1``.

        This is a convenience to be used along with :attr:`animate` to
        animate setting attributes.

        Parameters
        ----------
        **kwargs
            The attributes and corresponding values to set.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        ::

            >>> mob = Mobject()
            >>> mob.set(foo=0)
            Mobject
            >>> mob.foo
            0
        """
        for attr, value in kwargs.items():
            setattr(self, attr, value)

        return self

    @property
    def width(self) -> float:
        """The width of the mobject.

        Returns
        -------
        :class:`float`

        Examples
        --------
        .. manim:: WidthExample

            class WidthExample(Scene):
                def construct(self):
                    decimal = DecimalNumber().to_edge(UP)
                    rect = Rectangle(color=BLUE)
                    rect_copy = rect.copy().set_stroke(GRAY, opacity=0.5)

                    decimal.add_updater(lambda d: d.set_value(rect.width))

                    self.add(rect_copy, rect, decimal)
                    self.play(rect.animate.set(width=7))
                    self.wait()

        See also
        --------
        :meth:`length_over_dim`

        """
        # Get the length across the X dimension
        return self.length_over_dim(0)

    @width.setter
    def width(self, value: float) -> None:
        self.scale_to_fit_width(value)

    @property
    def height(self) -> float:
        """The height of the mobject.

        Returns
        -------
        :class:`float`

        Examples
        --------
        .. manim:: HeightExample

            class HeightExample(Scene):
                def construct(self):
                    decimal = DecimalNumber().to_edge(UP)
                    rect = Rectangle(color=BLUE)
                    rect_copy = rect.copy().set_stroke(GRAY, opacity=0.5)

                    decimal.add_updater(lambda d: d.set_value(rect.height))

                    self.add(rect_copy, rect, decimal)
                    self.play(rect.animate.set(height=5))
                    self.wait()

        See also
        --------
        :meth:`length_over_dim`

        """
        # Get the length across the Y dimension
        return self.length_over_dim(1)

    @height.setter
    def height(self, value: float) -> None:
        self.scale_to_fit_height(value)

    @property
    def depth(self) -> float:
        """The depth of the mobject.

        Returns
        -------
        :class:`float`

        See also
        --------
        :meth:`length_over_dim`

        """
        # Get the length across the Z dimension
        return self.length_over_dim(2)

    @depth.setter
    def depth(self, value: float) -> None:
        self.scale_to_fit_depth(value)

    # Can't be staticmethod because of point_cloud_mobject.py
    def get_array_attrs(self) -> list[str]:
        return ["points"]

    def apply_over_attr_arrays(self, func: MultiMappingFunction) -> Self:
        for attr in self.get_array_attrs():
            setattr(self, attr, func(getattr(self, attr)))
        return self

    # Displaying
    def get_image(
        self,
        camera: Camera | None = None,
        renderer: str | RendererType | RendererFactory | None = None,
    ) -> Image.Image:
        """Draw this mobject and its submobjects and return a PIL image.

        Parameters
        ----------
        camera
            The view to draw; by default a new :class:`.Camera`. To use a scene's
            current view, pass ``camera=scene.camera``.
        renderer
            The renderer to draw with: a name (``"cairo"``, ``"opengl"``), a
            :class:`.RendererType` or a renderer factory, as for :class:`.Scene`. By
            default the one ``config.renderer`` names. For an image of a whole scene
            with the renderer it renders with, use :meth:`.Scene.get_image`.
        """
        from PIL import Image

        # Drawing is composed above the mobjects (manim.renderer.backends).
        from manim.renderer.backends import image_of

        return Image.fromarray(image_of([self], camera, renderer))

    def show(
        self,
        camera: Camera | None = None,
        renderer: str | RendererType | RendererFactory | None = None,
    ) -> None:
        """Draw this mobject as :meth:`get_image` does and open the image in PIL's
        image viewer.
        """
        self.get_image(camera=camera, renderer=renderer).show()

    def save_image(self, name: str | None = None) -> None:
        """Saves an image of only this :class:`Mobject` at its position to a png
        file.
        """
        self.get_image().save(
            Path(config.get_dir("video_dir")).joinpath((name or str(self)) + ".png"),
        )

    def copy(self) -> Self:
        """Create and return an identical copy of the :class:`Mobject` including all
        :attr:`submobjects`.

        Returns
        -------
        :class:`Mobject`
            The copy.

        Note
        ----
        The clone is initially not visible in the Scene, even if the original was.
        """
        return copy.deepcopy(self)

    def generate_target(self, use_deepcopy: bool = False) -> Self:
        self.target = None  # Prevent unbounded linear recursion
        if use_deepcopy:
            self.target = copy.deepcopy(self)
        else:
            self.target = self.copy()
        return self.target

    # Updating

    def update(self, dt: float = 0, recursive: bool = True) -> Self:
        """Apply all updaters.

        Does nothing if updating is suspended.

        Parameters
        ----------
        dt
            The parameter ``dt`` to pass to the update functions. Usually this is the
            time in seconds since the last call of ``update``.
        recursive
            Whether to recursively update all submobjects.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See Also
        --------
        :meth:`add_updater`
        :meth:`get_updaters`

        """
        if self.updating_suspended:
            return self
        for updater in self.updaters:
            if "dt" in inspect.signature(updater).parameters:
                time_based_updater = cast(_TimeBasedUpdater, updater)
                time_based_updater(self, dt)
            else:
                non_time_based_updater = cast(_NonTimeBasedUpdater, updater)
                non_time_based_updater(self)
        if recursive:
            for submob in self.submobjects:
                submob.update(dt, recursive=recursive)
        return self

    def get_time_based_updaters(self) -> list[_TimeBasedUpdater]:
        """Return all updaters using the ``dt`` parameter.

        The updaters use this parameter as the input for difference in time.

        Returns
        -------
        List[:class:`Callable`]
            The list of time based updaters.

        See Also
        --------
        :meth:`get_updaters`
        :meth:`has_time_based_updater`

        """
        rv: list[_TimeBasedUpdater] = []
        for updater in self.updaters:
            if "dt" in inspect.signature(updater).parameters:
                time_based_updater = cast(_TimeBasedUpdater, updater)
                rv.append(time_based_updater)
        return rv

    def has_time_based_updater(self) -> bool:
        """Test if ``self`` has a time based updater.

        Returns
        -------
        :class:`bool`
            ``True`` if at least one updater uses the ``dt`` parameter, ``False``
            otherwise.

        See Also
        --------
        :meth:`get_time_based_updaters`

        """
        return any(
            "dt" in inspect.signature(updater).parameters for updater in self.updaters
        )

    def get_updaters(self) -> list[_Updater]:
        """Return all updaters.

        Returns
        -------
        List[:class:`Callable`]
            The list of updaters.

        See Also
        --------
        :meth:`add_updater`
        :meth:`get_time_based_updaters`

        """
        return self.updaters

    def get_family_updaters(self) -> list[_Updater]:
        return list(it.chain(*(sm.get_updaters() for sm in self.get_family())))

    def add_updater(
        self,
        update_function: _Updater,
        index: int | None = None,
        call_updater: bool = False,
    ) -> Self:
        """Add an update function to this mobject.

        Update functions, or updaters in short, are functions that are applied to the
        Mobject in every frame.

        Parameters
        ----------
        update_function
            The update function to be added.
            Whenever :meth:`update` is called, this update function gets called using
            ``self`` as the first parameter.
            The updater can have a second parameter ``dt``. If it uses this parameter,
            it gets called using a second value ``dt``, usually representing the time
            in seconds since the last call of :meth:`update`.
        index
            The index at which the new updater should be added in ``self.updaters``.
            In case ``index`` is ``None`` the updater will be added at the end.
        call_updater
            Whether or not to call the updater initially. If ``True``, the updater will
            be called using ``dt=0``.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        .. manim:: NextToUpdater

            class NextToUpdater(Scene):
                def construct(self):
                    def update_label(mobject):
                        mobject.set_value(dot.get_center()[0])
                        mobject.next_to(dot)

                    dot = Dot(RIGHT*3)
                    label = DecimalNumber()
                    label.add_updater(update_label)
                    self.add(dot, label)

                    self.play(Rotating(dot, angle=TAU, about_point=ORIGIN, run_time=TAU, rate_func=linear))

        .. manim:: DtUpdater

            class DtUpdater(Scene):
                def construct(self):
                    square = Square()

                    #Let the square rotate 90° per second
                    square.add_updater(lambda mobject, dt: mobject.rotate(dt*90*DEGREES))
                    self.add(square)
                    self.wait(2)

        See also
        --------
        :meth:`get_updaters`
        :meth:`remove_updater`
        :class:`~.UpdateFromFunc`
        :class:`~.Rotating`
        :meth:`rotate`
        :attr:`~.Mobject.animate`
        """
        if index is None:
            self.updaters.append(update_function)
        else:
            self.updaters.insert(index, update_function)
        if call_updater:
            parameters = inspect.signature(update_function).parameters
            if "dt" in parameters:
                time_based_updater = cast(_TimeBasedUpdater, update_function)
                time_based_updater(self, 0)
            else:
                non_time_based_updater = cast(_NonTimeBasedUpdater, update_function)
                non_time_based_updater(self)

        return self

    def remove_updater(self, update_function: _Updater) -> Self:
        """Remove an updater.

        If the same updater is applied multiple times, every instance gets removed.

        Parameters
        ----------
        update_function
            The update function to be removed.


        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`clear_updaters`
        :meth:`add_updater`
        :meth:`get_updaters`

        """
        self.updaters = list_difference_update(self.updaters, [update_function])
        return self

    def clear_updaters(self, recursive: bool = True) -> Self:
        """Remove every updater.

        Parameters
        ----------
        recursive
            Whether to recursively call ``clear_updaters`` on all submobjects.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`remove_updater`
        :meth:`add_updater`
        :meth:`get_updaters`

        """
        self.updaters = []
        if recursive:
            for submob in self.submobjects:
                submob.clear_updaters()
        return self

    def match_updaters(self, mobject: Mobject) -> Self:
        """Match the updaters of the given mobject.

        Parameters
        ----------
        mobject
            The mobject whose updaters get matched.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Note
        ----
        All updaters from submobjects are removed, but only updaters of the given
        mobject are matched, not those of it's submobjects.

        See also
        --------
        :meth:`add_updater`
        :meth:`clear_updaters`

        """
        self.clear_updaters()
        for updater in mobject.get_updaters():
            self.add_updater(updater)
        return self

    def suspend_updating(self, recursive: bool = True) -> Self:
        """Disable updating from updaters and animations.


        Parameters
        ----------
        recursive
            Whether to recursively suspend updating on all submobjects.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`resume_updating`
        :meth:`add_updater`

        """
        self.updating_suspended = True
        if recursive:
            for submob in self.submobjects:
                submob.suspend_updating(recursive)
        return self

    def resume_updating(self, recursive: bool = True) -> Self:
        """Enable updating from updaters and animations.

        Parameters
        ----------
        recursive
            Whether to recursively enable updating on all submobjects.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`suspend_updating`
        :meth:`add_updater`

        """
        self.updating_suspended = False
        if recursive:
            for submob in self.submobjects:
                submob.resume_updating(recursive)
        self.update(dt=0, recursive=recursive)
        return self

    # Transforming operations

    def apply_to_family(self, func: Callable[[Mobject], None]) -> Self:
        """Apply a function to ``self`` and every submobject with points recursively.

        Parameters
        ----------
        func
            The function to apply to each mobject. ``func`` gets passed the respective
            (sub)mobject as parameter.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`family_members_with_points`

        """
        for mob in self.family_members_with_points():
            func(mob)

        return self

    def shift(self, *vectors: Vector3DLike) -> Self:
        """Shift by the given vectors.

        Parameters
        ----------
        vectors
            Vectors to shift by. If multiple vectors are given, they are added
            together.

        Returns
        -------
        :class:`Mobject`
            ``self``

        See also
        --------
        :meth:`move_to`
        """
        total_vector = reduce(op.add, vectors)
        for mob in self.family_members_with_points():
            mob.points = mob.points + total_vector

        return self

    def scale(
        self,
        scale_factor: float,
        scale_stroke: bool = False,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        r"""Scale the size by a factor.

        Default behavior is to scale about the center of the mobject.

        Parameters
        ----------
        scale_factor
            The scaling factor :math:`\alpha`. If :math:`0 < |\alpha| < 1`, the mobject
            will shrink, and for :math:`|\alpha| > 1` it will grow. Furthermore,
            if :math:`\alpha < 0`, the mobject is also flipped.
        scale_stroke
            Scale the outlines of the family along with the geometry.
        about_point
            The point about which to apply the scaling.
        about_edge
            The edge about which to apply the scaling.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------

        .. manim:: MobjectScaleExample
            :save_last_frame:

            class MobjectScaleExample(Scene):
                def construct(self):
                    f1 = Text("F")
                    f2 = Text("F").scale(2)
                    f3 = Text("F").scale(0.5)
                    f4 = Text("F").scale(-1)

                    vgroup = VGroup(f1, f2, f3, f4).arrange(6 * RIGHT)
                    self.add(vgroup)

        .. manim:: MobjectScaleExample
            :save_last_frame:

            class MobjectScaleExample(Scene):
                def construct(self):
                    c1 = Circle(1, RED).set_x(-1)
                    c2 = Circle(1, GREEN).set_x(1)

                    vg = VGroup(c1, c2)
                    vg.set_stroke(width=50)
                    self.add(vg)

                    self.play(
                        c1.animate.scale(.25),
                        c2.animate.scale(.25,
                            scale_stroke=True)
                    )

        See also
        --------
        :meth:`move_to`

        """
        if scale_stroke:
            self._scale_stroke_widths(abs(scale_factor))
        self.apply_points_function_about_point(
            lambda points: scale_factor * points, about_point, about_edge
        )
        return self

    def _scale_stroke_widths(self, factor: float) -> None:
        for mob in self.get_family():
            mob._scale_own_stroke(factor)

    def _scale_own_stroke(self, factor: float) -> None:
        """Scale only this member's outline, if it has one.

        A point cloud's stroke width, for example, is a dot size, not an outline.
        """

    def rotate_about_origin(self, angle: float, axis: Vector3DLike = OUT) -> Self:
        """Rotates the :class:`~.Mobject` about the ORIGIN, which is at [0,0,0]."""
        return self.rotate(angle, axis, about_point=ORIGIN)

    def rotate(
        self,
        angle: float,
        axis: Vector3DLike = OUT,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
        **kwargs: Any,
    ) -> Self:
        """Rotates the :class:`~.Mobject` around a specified axis and point.

        Parameters
        ----------
        angle
            The angle of rotation in radians. Predefined constants such as ``DEGREES``
            can also be used to specify the angle in degrees.
        axis
            The rotation axis (see :class:`~.Rotating` for more).
        about_point
            The point about which the mobject rotates. If ``None``, rotation occurs around
            the center of the mobject.
        about_edge
            The edge about which to apply the scaling.

        Returns
        -------
        :class:`Mobject`
            ``self`` (for method chaining)


        .. note::
            To animate a rotation, use :class:`~.Rotating` or :class:`~.Rotate`
            instead of ``.animate.rotate(...)``.
            The ``.animate.rotate(...)`` syntax only applies a transformation
            from the initial state to the final rotated state
            (interpolation between the two states), without showing proper rotational motion
            based on the angle (from 0 to the given angle).

        Examples
        --------

        .. manim:: RotateMethodExample
            :save_last_frame:

            class RotateMethodExample(Scene):
                def construct(self):
                    circle = Circle(radius=1, color=BLUE)
                    line = Line(start=ORIGIN, end=RIGHT)
                    arrow1 = Arrow(start=ORIGIN, end=RIGHT, buff=0, color=GOLD)
                    group1 = VGroup(circle, line, arrow1)

                    group2 = group1.copy()
                    arrow2 = group2[2]
                    arrow2.rotate(angle=PI / 4, about_point=arrow2.get_start())

                    group3 = group1.copy()
                    arrow3 = group3[2]
                    arrow3.rotate(angle=120 * DEGREES, about_point=arrow3.get_start())

                    self.add(VGroup(group1, group2, group3).arrange(RIGHT, buff=1))

        See also
        --------
        :class:`~.Rotating`, :class:`~.Rotate`, :attr:`~.Mobject.animate`, :meth:`apply_points_function_about_point`

        """
        rot_matrix = rotation_matrix(angle, axis)
        self._transform_paints(rot_matrix)
        self.apply_points_function_about_point(
            lambda points: np.dot(points, rot_matrix.T), about_point, about_edge
        )
        return self

    def _transform_paints(self, matrix: MatrixMN) -> None:
        """Carry the colors of the family that have a direction along the linear
        map ``matrix`` (3x3), as part of :meth:`rotate`, :meth:`stretch` and
        :meth:`apply_matrix` (see :meth:`.Paint.transformed`).
        """
        for mob in self.get_family():
            mob._transform_own_paints(matrix)

    def _transform_own_paints(self, matrix: MatrixMN) -> None:
        """Carry this mobject's own colors along ``matrix``; mobjects with paints
        override this.
        """

    def flip(
        self,
        axis: Vector3DLike = UP,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        """Flips/Mirrors an mobject about its center.

        Examples
        --------

        .. manim:: FlipExample
            :save_last_frame:

            class FlipExample(Scene):
                def construct(self):
                    s= Line(LEFT, RIGHT+UP).shift(4*LEFT)
                    self.add(s)
                    s2= s.copy().flip()
                    self.add(s2)

        """
        return self.rotate(
            TAU / 2, axis, about_point=about_point, about_edge=about_edge
        )

    def stretch(
        self,
        factor: float,
        dim: int,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        def func(points: Point3D_Array) -> Point3D_Array:
            points[:, dim] *= factor
            return points

        stretching = np.identity(3)
        stretching[dim, dim] = factor
        self._transform_paints(stretching)
        self.apply_points_function_about_point(func, about_point, about_edge)
        return self

    def apply_function(
        self,
        function: MappingFunction,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if about_point is None and about_edge is None:
            about_point = ORIGIN

        def multi_mapping_function(points: Point3D_Array) -> Point3D_Array:
            result: Point3D_Array = np.apply_along_axis(function, 1, points)
            return result

        self.apply_points_function_about_point(
            multi_mapping_function,
            about_point,
            about_edge,
        )
        return self

    def apply_function_to_position(self, function: MappingFunction) -> Self:
        self.move_to(function(self.get_center()))
        return self

    def apply_function_to_submobject_positions(self, function: MappingFunction) -> Self:
        for submob in self.submobjects:
            submob.apply_function_to_position(function)
        return self

    def apply_matrix(
        self,
        matrix: MatrixMN,
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if about_point is None and about_edge is None:
            about_point = ORIGIN
        full_matrix = np.identity(self.dim)
        matrix = np.array(matrix)
        full_matrix[: matrix.shape[0], : matrix.shape[1]] = matrix
        self._transform_paints(full_matrix)
        self.apply_points_function_about_point(
            lambda points: np.dot(points, full_matrix.T), about_point, about_edge
        )
        return self

    def apply_complex_function(
        self,
        function: Callable[[complex], complex],
        *,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        """Applies a complex function to a :class:`Mobject`.
        The x and y Point3Ds correspond to the real and imaginary parts respectively.

        Example
        -------

        .. manim:: ApplyFuncExample

            class ApplyFuncExample(Scene):
                def construct(self):
                    circ = Circle().scale(1.5)
                    circ_ref = circ.copy()
                    circ.apply_complex_function(
                        lambda x: np.exp(x*1j)
                    )
                    t = ValueTracker(0)
                    circ.add_updater(
                        lambda x: x.become(circ_ref.copy().apply_complex_function(
                            lambda x: np.exp(x+t.get_value()*1j)
                        )).set_color(BLUE)
                    )
                    self.add(circ_ref)
                    self.play(TransformFromCopy(circ_ref, circ))
                    self.play(t.animate.set_value(TAU), run_time=3)
        """

        def R3_func(point: Point3D) -> Point3D:
            x, y, z = point
            xy_complex = function(complex(x, y))
            return np.array([xy_complex.real, xy_complex.imag, z])

        return self.apply_function(
            R3_func, about_point=about_point, about_edge=about_edge
        )

    def reverse_points(self) -> Self:
        for mob in self.family_members_with_points():
            mob.apply_over_attr_arrays(lambda arr: np.array(list(reversed(arr))))
        return self

    def repeat(self, count: int) -> Self:
        """This can make transition animations nicer"""

        def repeat_array(array: Point3D_Array) -> Point3D_Array:
            return reduce(lambda a1, a2: np.append(a1, a2, axis=0), [array] * count)

        for mob in self.family_members_with_points():
            mob.apply_over_attr_arrays(repeat_array)
        return self

    # In place operations.
    # Note, much of these are now redundant with default behavior of
    # above methods

    def apply_points_function_about_point(
        self,
        func: MultiMappingFunction,
        about_point: Point3DLike | None = None,
        about_edge: Vector3DLike | None = None,
    ) -> Self:
        if about_point is None:
            if about_edge is None:
                about_edge = ORIGIN
            about_point = self.get_critical_point(about_edge)
        # Make a copy to prevent mutation of the original array if about_point is a view
        about_point = np.array(about_point, copy=True)
        for mob in self.family_members_with_points():
            mob.points = func(mob.points - about_point) + about_point
        return self

    def pose_at_angle(self, **kwargs: Any) -> Self:
        self.rotate(TAU / 14, RIGHT + UP, **kwargs)
        return self

    # Positioning methods

    def center(self) -> Self:
        """Moves the center of the mobject to the center of the scene.

        Returns
        -------
        :class:`.Mobject`
            The centered mobject.
        """
        self.shift(-self.get_center())
        return self

    def align_on_border(
        self, direction: Vector3DLike, buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFFER
    ) -> Self:
        """Direction just needs to be a vector pointing towards side or
        corner in the 2d plane.
        """
        target_point = np.sign(direction) * (
            config["frame_x_radius"],
            config["frame_y_radius"],
            0,
        )
        point_to_align = self.get_critical_point(direction)
        shift_val = target_point - point_to_align - buff * np.array(direction)
        shift_val = shift_val * abs(np.sign(direction))
        self.shift(shift_val)
        return self

    def to_corner(
        self, corner: Vector3DLike = DL, buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFFER
    ) -> Self:
        """Moves this :class:`~.Mobject` to the given corner of the screen.

        Returns
        -------
        :class:`.Mobject`
            The newly positioned mobject.

        Examples
        --------

        .. manim:: ToCornerExample
            :save_last_frame:

            class ToCornerExample(Scene):
                def construct(self):
                    c = Circle()
                    c.to_corner(UR)
                    t = Tex("To the corner!")
                    t2 = MathTex("x^3").shift(DOWN)
                    self.add(c,t,t2)
                    t.to_corner(DL, buff=0)
                    t2.to_corner(UL, buff=1.5)
        """
        return self.align_on_border(corner, buff)

    def to_edge(
        self, edge: Vector3DLike = LEFT, buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFFER
    ) -> Self:
        """Moves this :class:`~.Mobject` to the given edge of the screen,
        without affecting its position in the other dimension.

        Returns
        -------
        :class:`.Mobject`
            The newly positioned mobject.

        Examples
        --------

        .. manim:: ToEdgeExample
            :save_last_frame:

            class ToEdgeExample(Scene):
                def construct(self):
                    tex_top = Tex("I am at the top!")
                    tex_top.to_edge(UP)
                    tex_side = Tex("I am moving to the side!")
                    c = Circle().shift(2*DOWN)
                    self.add(tex_top, tex_side, c)
                    tex_side.to_edge(LEFT)
                    c.to_edge(RIGHT, buff=0)

        """
        return self.align_on_border(edge, buff)

    def next_to(
        self,
        mobject_or_point: Mobject | Point3DLike,
        direction: Vector3DLike = RIGHT,
        buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFFER,
        aligned_edge: Vector3DLike = ORIGIN,
        submobject_to_align: Mobject | None = None,
        index_of_submobject_to_align: int | None = None,
        coor_mask: Vector3DLike = np.array([1, 1, 1]),
    ) -> Self:
        """Move this :class:`~.Mobject` next to another's :class:`~.Mobject` or Point3D.

        Examples
        --------

        .. manim:: GeometricShapes
            :save_last_frame:

            class GeometricShapes(Scene):
                def construct(self):
                    d = Dot()
                    c = Circle()
                    s = Square()
                    t = Triangle()
                    d.next_to(c, RIGHT)
                    s.next_to(c, LEFT)
                    t.next_to(c, DOWN)
                    self.add(d, c, s, t)

        """
        np_direction = np.asarray(direction)
        np_aligned_edge = np.asarray(aligned_edge)

        if isinstance(mobject_or_point, Mobject):
            mob = mobject_or_point
            if index_of_submobject_to_align is not None:
                target_aligner = mob[index_of_submobject_to_align]
            else:
                target_aligner = mob
            target_point = target_aligner.get_critical_point(
                np_aligned_edge + np_direction
            )
        else:
            target_point = mobject_or_point
        if submobject_to_align is not None:
            aligner = submobject_to_align
        elif index_of_submobject_to_align is not None:
            aligner = self[index_of_submobject_to_align]
        else:
            aligner = self
        point_to_align = aligner.get_critical_point(np_aligned_edge - np_direction)
        self.shift((target_point - point_to_align + buff * np_direction) * coor_mask)
        return self

    def shift_onto_screen(self, **kwargs: Any) -> Self:
        space_lengths = [config["frame_x_radius"], config["frame_y_radius"]]
        for vect in UP, DOWN, LEFT, RIGHT:
            dim = np.argmax(np.abs(vect))
            buff = kwargs.get("buff", DEFAULT_MOBJECT_TO_EDGE_BUFFER)
            max_val = space_lengths[dim] - buff
            edge_center = self.get_edge_center(vect)
            if np.dot(edge_center, vect) > max_val:
                self.to_edge(vect, **kwargs)
        return self

    def is_off_screen(self) -> bool:
        if self.get_left()[0] > config["frame_x_radius"]:
            return True
        if self.get_right()[0] < -config["frame_x_radius"]:
            return True
        if self.get_bottom()[1] > config["frame_y_radius"]:
            return True
        rv: bool = self.get_top()[1] < -config["frame_y_radius"]
        return rv

    def stretch_about_point(self, factor: float, dim: int, point: Point3DLike) -> Self:
        return self.stretch(factor, dim, about_point=point)

    def rescale_to_fit(
        self, length: float, dim: int, stretch: bool = False, **kwargs: Any
    ) -> Self:
        old_length = self.length_over_dim(dim)
        if old_length == 0:
            return self
        if stretch:
            self.stretch(length / old_length, dim, **kwargs)
        else:
            self.scale(length / old_length, **kwargs)
        return self

    def scale_to_fit_width(self, width: float, **kwargs: Any) -> Self:
        """Scales the :class:`~.Mobject` to fit a width while keeping height/depth proportional.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        ::

            >>> from manim import *
            >>> sq = Square()
            >>> sq.height
            np.float64(2.0)
            >>> sq.scale_to_fit_width(5)
            Square
            >>> sq.width
            np.float64(5.0)
            >>> sq.height
            np.float64(5.0)
        """
        return self.rescale_to_fit(width, 0, stretch=False, **kwargs)

    def stretch_to_fit_width(self, width: float, **kwargs: Any) -> Self:
        """Stretches the :class:`~.Mobject` to fit a width, not keeping height/depth proportional.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        ::

            >>> from manim import *
            >>> sq = Square()
            >>> sq.height
            np.float64(2.0)
            >>> sq.stretch_to_fit_width(5)
            Square
            >>> sq.width
            np.float64(5.0)
            >>> sq.height
            np.float64(2.0)
        """
        return self.rescale_to_fit(width, 0, stretch=True, **kwargs)

    def scale_to_fit_height(self, height: float, **kwargs: Any) -> Self:
        """Scales the :class:`~.Mobject` to fit a height while keeping width/depth proportional.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        ::

            >>> from manim import *
            >>> sq = Square()
            >>> sq.width
            np.float64(2.0)
            >>> sq.scale_to_fit_height(5)
            Square
            >>> sq.height
            np.float64(5.0)
            >>> sq.width
            np.float64(5.0)
        """
        return self.rescale_to_fit(height, 1, stretch=False, **kwargs)

    def stretch_to_fit_height(self, height: float, **kwargs: Any) -> Self:
        """Stretches the :class:`~.Mobject` to fit a height, not keeping width/depth proportional.

        Returns
        -------
        :class:`Mobject`
            ``self``

        Examples
        --------
        ::

            >>> from manim import *
            >>> sq = Square()
            >>> sq.width
            np.float64(2.0)
            >>> sq.stretch_to_fit_height(5)
            Square
            >>> sq.height
            np.float64(5.0)
            >>> sq.width
            np.float64(2.0)
        """
        return self.rescale_to_fit(height, 1, stretch=True, **kwargs)

    def scale_to_fit_depth(self, depth: float, **kwargs: Any) -> Self:
        """Scales the :class:`~.Mobject` to fit a depth while keeping width/height proportional."""
        return self.rescale_to_fit(depth, 2, stretch=False, **kwargs)

    def stretch_to_fit_depth(self, depth: float, **kwargs: Any) -> Self:
        """Stretches the :class:`~.Mobject` to fit a depth, not keeping width/height proportional."""
        return self.rescale_to_fit(depth, 2, stretch=True, **kwargs)

    def set_coord(
        self, value: float, dim: int, direction: Vector3DLike = ORIGIN
    ) -> Self:
        curr = self.get_coord(dim, direction)
        shift_vect = np.zeros(self.dim)
        shift_vect[dim] = value - curr
        self.shift(shift_vect)
        return self

    def set_x(self, x: float, direction: Vector3DLike = ORIGIN) -> Self:
        """Set x value of the center of the :class:`~.Mobject` (``int`` or ``float``)"""
        return self.set_coord(x, 0, direction)

    def set_y(self, y: float, direction: Vector3DLike = ORIGIN) -> Self:
        """Set y value of the center of the :class:`~.Mobject` (``int`` or ``float``)"""
        return self.set_coord(y, 1, direction)

    def set_z(self, z: float, direction: Vector3DLike = ORIGIN) -> Self:
        """Set z value of the center of the :class:`~.Mobject` (``int`` or ``float``)"""
        return self.set_coord(z, 2, direction)

    def space_out_submobjects(self, factor: float = 1.5, **kwargs: Any) -> Self:
        self.scale(factor, **kwargs)
        for submob in self.submobjects:
            submob.scale(1.0 / factor)
        return self

    def move_to(
        self,
        point_or_mobject: Point3DLike | Mobject,
        aligned_edge: Vector3DLike = ORIGIN,
        coor_mask: Vector3DLike = np.array([1, 1, 1]),
    ) -> Self:
        """Move center of the :class:`~.Mobject` to certain Point3D."""
        if isinstance(point_or_mobject, Mobject):
            target = point_or_mobject.get_critical_point(aligned_edge)
        else:
            target = point_or_mobject
        point_to_align = self.get_critical_point(aligned_edge)
        self.shift((target - point_to_align) * coor_mask)
        return self

    def replace(
        self, mobject: Mobject, dim_to_match: int = 0, stretch: bool = False
    ) -> Self:
        if not mobject.get_num_points() and not mobject.submobjects:
            raise Warning("Attempting to replace mobject with no points")
        if stretch:
            self.stretch_to_fit_width(mobject.width)
            self.stretch_to_fit_height(mobject.height)
        else:
            self.rescale_to_fit(
                mobject.length_over_dim(dim_to_match),
                dim_to_match,
                stretch=False,
            )
        self.shift(mobject.get_center() - self.get_center())
        return self

    def surround(
        self,
        mobject: Mobject,
        dim_to_match: int = 0,
        stretch: bool = False,
        buff: float = MED_SMALL_BUFF,
    ) -> Self:
        self.replace(mobject, dim_to_match, stretch)
        length = mobject.length_over_dim(dim_to_match)
        self.scale((length + buff) / length)
        return self

    def put_start_and_end_on(self, start: Point3DLike, end: Point3DLike) -> Self:
        current_start, current_end = self.get_start_and_end()
        current_vector = current_end - current_start
        if np.all(current_vector == 0):
            warnings.warn(
                "put_start_and_end_on has been called on a closed loop or zero-length mobject. "
                f"{type(self).__name__} will be shifted to start point instead.",
                stacklevel=2,
            )
            self.shift(np.asarray(start) - current_start)
            return self

        target_vector = np.asarray(end) - np.asarray(start)
        axis = (
            normalize(np.cross(current_vector, target_vector))
            if np.linalg.norm(np.cross(current_vector, target_vector)) != 0
            else OUT
        )
        self.scale(
            np.linalg.norm(target_vector) / np.linalg.norm(current_vector),
            about_point=current_start,
        )
        self.rotate(
            angle_between_vectors(current_vector, target_vector),
            about_point=current_start,
            axis=axis,
        )
        self.shift(np.asarray(start) - current_start)
        return self

    # Background rectangle
    def add_background_rectangle(
        self,
        color: ParsableManimColor | None = None,
        opacity: float = 0.75,
        **kwargs: Any,
    ) -> Self:
        """Add a BackgroundRectangle as submobject.

        The BackgroundRectangle is added behind other submobjects.

        This can be used to increase the mobjects visibility in front of a noisy background.

        Parameters
        ----------
        color
            The color of the BackgroundRectangle
        opacity
            The opacity of the BackgroundRectangle
        kwargs
            Additional keyword arguments passed to the BackgroundRectangle constructor


        Returns
        -------
        :class:`Mobject`
            ``self``

        See Also
        --------
        :meth:`add_to_back`
        :class:`~.BackgroundRectangle`

        """
        # TODO, this does not behave well when the mobject has points,
        # since it gets displayed on top
        from manim.mobject.geometry.shape_matchers import BackgroundRectangle

        self.background_rectangle = BackgroundRectangle(
            self, color=color, fill_opacity=opacity, **kwargs
        )
        self.add_to_back(cast("M", self.background_rectangle))
        return self

    def add_background_rectangle_to_submobjects(self, **kwargs: Any) -> Self:
        for submobject in self.submobjects:
            submobject.add_background_rectangle(**kwargs)
        return self

    def add_background_rectangle_to_family_members_with_points(
        self, **kwargs: Any
    ) -> Self:
        for mob in self.family_members_with_points():
            mob.add_background_rectangle(**kwargs)
        return self

    # Color functions

    def set_color(
        self,
        color: ParsableManimColor = PURE_YELLOW,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        """Set the color of this mobject and, by default, its family."""
        self.color = ManimColor.parse(color)
        if family:
            self._color_children(color)
        return self

    def _color_children(self, color: ParsableManimColor) -> None:
        for mob in self.get_family():
            if mob is not self and not isinstance(mob, Group):
                mob.set_color(color, family=False)

    def set_color_by_gradient(self, *colors: ParsableManimColor) -> Self:
        """
        Parameters
        ----------
        colors
            The colors to use for the gradient. Use like `set_color_by_gradient(RED, BLUE, GREEN)`.

        self.color = ManimColor.parse(color)
        return self
        """
        self.set_submobject_colors_by_gradient(*colors)
        return self

    def set_colors_by_radial_gradient(
        self,
        center: Point3DLike | None = None,
        radius: float = 1,
        inner_color: ParsableManimColor = WHITE,
        outer_color: ParsableManimColor = BLACK,
    ) -> Self:
        self.set_submobject_colors_by_radial_gradient(
            center,
            radius,
            inner_color,
            outer_color,
        )
        return self

    def set_submobject_colors_by_gradient(self, *colors: ParsableManimColor) -> Self:
        if len(colors) == 0:
            raise ValueError("Need at least one color")
        elif len(colors) == 1:
            return self.set_color(*colors)

        mobs = self.family_members_with_points()
        new_colors = color_gradient(colors, len(mobs))

        for mob, color in zip(mobs, new_colors, strict=True):
            mob.set_color(color, family=False)
        return self

    def set_submobject_colors_by_radial_gradient(
        self,
        center: Point3DLike | None = None,
        radius: float = 1,
        inner_color: ParsableManimColor = WHITE,
        outer_color: ParsableManimColor = BLACK,
    ) -> Self:
        if center is None:
            center = self.get_center()

        for mob in self.family_members_with_points():
            t = np.linalg.norm(mob.get_center() - center) / radius
            t = min(t, 1)
            mob_color = interpolate_color(
                ManimColor(inner_color), ManimColor(outer_color), t
            )
            mob.set_color(mob_color, family=False)

        return self

    def to_original_color(self) -> Self:
        self.set_color(self.color)
        return self

    def fade_to(
        self, color: ParsableManimColor, alpha: float, family: bool = True
    ) -> Self:
        if self.get_num_points() > 0:
            new_color = interpolate_color(self.get_color(), ManimColor(color), alpha)
            self.set_color(new_color, family=False)
        if family:
            for submob in self.get_family():
                if submob is not self and not isinstance(submob, Group):
                    submob.fade_to(color, alpha, family=False)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        if family:
            for submob in self.get_family():
                if submob is not self and not isinstance(submob, Group):
                    submob.fade(darkness, family=False)
        return self

    def _style_members(self, method: str, family: bool = True) -> Iterator[Mobject]:
        """Members implementing a style operation locally, each at most once.

        The caller handles its own style. Invoke overrides with ``family=False``
        so shared descendants are not styled again via a second parent.
        """
        if family and self.submobjects:
            for mob in self.get_family():
                if mob is not self and _supports(mob, method):
                    yield mob

    def _apply_style(
        self, method: str, *args: Any, family: bool, **kwargs: Any
    ) -> Self:
        # A generator of colors or opacities must give every member the same stops.
        args = tuple(list(arg) if isinstance(arg, Iterator) else arg for arg in args)
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        applied = False
        for mob in self._style_members(method, family):
            getattr(mob, method)(*args, family=False, **kwargs)
            applied = True
        if not applied and not _supports(self, method):
            self._check_style(method, family)
        return self

    def _check_style(self, method: str, family: bool) -> None:
        # A selection can be empty, including a group of empty groups.
        if family and all(isinstance(m, Group) for m in self.get_family()):
            return
        raise TypeError(
            f"{type(self).__name__} has no {method.removeprefix('set_')}"
            f"{' (nor do its submobjects)' if family else ''}: {method}() does not apply to it."
        )

    def _first_styled(self, method: str) -> Mobject:
        # Prefer a drawable member over e.g. an empty path used as a container.
        first = None
        for member in self._style_members(method):
            if member.has_points():
                return member
            if first is None:
                first = member
        if first is None:
            raise TypeError(
                f"{type(self).__name__} has no member supporting {method}()"
            )
        return first

    def set_fill(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None = None,
        opacity: float | Iterable[float] | None = None,
        family: bool = True,
    ) -> Self:
        """Set the fill of the mobjects of the family that have one (paths, meshes);
        a group fills its members.

        Raises
        ------
        TypeError
            If no mobject of the family has a fill.
        """
        return self._apply_style("set_fill", color, opacity, family=family)

    def set_stroke(
        self,
        color: ParsableManimColor | Iterable[ParsableManimColor] | Paint | None = None,
        width: float | None = None,
        opacity: float | Iterable[float] | None = None,
        background: bool = False,
        family: bool = True,
    ) -> Self:
        """Set the outline of the mobjects of the family that have one."""
        return self._apply_style(
            "set_stroke", color, width, opacity, background, family=family
        )

    def set_cap_style(self, cap_style: CapStyleType, family: bool = True) -> Self:
        """Set the line cap of the vector paths in the family."""
        return self._apply_style("set_cap_style", cap_style, family=family)

    def set_background_stroke(self, **kwargs: Any) -> Self:
        """Set the background outline of the mobjects of the family that have one."""
        return self.set_stroke(**kwargs, background=True)

    def set_style(
        self,
        *,
        fill_color: ParsableManimColor | None = None,
        fill_opacity: float | None = None,
        stroke_color: ParsableManimColor | None = None,
        stroke_width: float | None = None,
        stroke_opacity: float | None = None,
        background_stroke_color: ParsableManimColor | None = None,
        background_stroke_width: float | None = None,
        background_stroke_opacity: float | None = None,
        family: bool = True,
        fill: Paint | None = None,
        stroke: Paint | None = None,
        background_stroke: Paint | None = None,
    ) -> Self:
        """Set fill and outline (as :meth:`get_style` gives them) on the mobjects of
        the family that have a style.
        """
        return self._apply_style(
            "set_style",
            family=family,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
            background_stroke_color=background_stroke_color,
            background_stroke_width=background_stroke_width,
            background_stroke_opacity=background_stroke_opacity,
            fill=fill,
            stroke=stroke,
            background_stroke=background_stroke,
        )

    def get_style(self, simple: bool = False) -> dict[str, Any]:
        """The first member's fill and outline accepted by :meth:`set_style`."""
        return self._first_styled("set_style").get_style(simple=simple)

    def match_style(self, mobject: Mobject, family: bool = True) -> Self:
        """Take the style of ``mobject``: each submobject that of the matching
        submobject of ``mobject`` (or of ``mobject`` itself, if it has none).
        """
        if not family or not _match_submobject_styles(self.submobjects, mobject):
            self._check_style("match_style", family)
        return self

    def set_opacity(self, opacity: float, family: bool = True) -> Self:
        """Set the opacity of the mobjects of the family that have one."""
        return self._apply_style("set_opacity", opacity, family=family)

    def set_material(self, material: Material, family: bool = True) -> Self:
        """Set how the mobjects of the family that are lit (paths, meshes) are lit."""
        return self._apply_style("set_material", material, family=family)

    def set_sort_by_depth(self, value: bool = True, family: bool = True) -> Self:
        """Let a perspective camera order the paths of the family by depth (see
        :meth:`.VMobject.set_sort_by_depth`).
        """
        return self._apply_style("set_sort_by_depth", value, family=family)

    def get_fill_color(self) -> ManimColor | None:
        """The fill color of the first mobject of the family that has a fill."""
        return self._first_styled("get_fill_color").get_fill_color()

    def get_fill_opacity(self) -> float:
        """The fill opacity of the first mobject of the family that has a fill."""
        return float(self._first_styled("get_fill_opacity").get_fill_opacity())

    def get_stroke_color(self) -> ManimColor | None:
        """The outline color of the first mobject of the family with an outline."""
        return self._first_styled("get_stroke_color").get_stroke_color()

    def get_stroke_width(self) -> float:
        """The outline width of the first mobject of the family with an outline."""
        return float(self._first_styled("get_stroke_width").get_stroke_width())

    def get_stroke_opacity(self) -> float:
        """The outline opacity of the first mobject of the family with an outline."""
        return float(self._first_styled("get_stroke_opacity").get_stroke_opacity())

    def get_color(self) -> ManimColor:
        """Returns the color of the :class:`~.Mobject`

        Examples
        --------
        ::

            >>> from manim import Square, RED
            >>> Square(color=RED).get_color() == RED
            True

        """
        return self.color

    ##

    def save_state(self) -> Self:
        """Save the current state (position, color & size). Can be restored with :meth:`~.Mobject.restore`."""
        if hasattr(self, "saved_state"):
            # Prevent exponential growth of data
            self.saved_state = None
        self.saved_state = self.copy()

        return self

    def restore(self) -> Self:
        """Restores the state that was previously saved with :meth:`~.Mobject.save_state`."""
        if not hasattr(self, "saved_state") or self.saved_state is None:
            raise Exception("Trying to restore without having saved")
        self.become(self.saved_state)
        return self

    def reduce_across_dimension(
        self, reduce_func: Callable[[Iterable[float]], float], dim: int
    ) -> float | None:
        """Find the min or max value from a dimension across all points in this Mobject and its
        submobjects. This allows for using :meth:`~.length_over_dim` to calculate its length over
        a dimension, i.e. its height, width or depth. If this Mobject is empty, return ``None``,
        since this Mobject should not be taken into account when calculating lengths.

        Parameters
        ----------
        reduce_func
            The reducer function to use in order to calculate a value over a dimension.
        dim
            The dimension to use. It should be 0, 1 or 2, representing the X, Y or Z coordinate,
            respectively.

        Returns
        -------
        float | None
            The min or max value over the dimension specified by ``dim``, or ``None`` if this
            Mobject is empty.
        """
        assert dim >= 0
        assert dim <= 2
        if len(self.submobjects) == 0 and len(self.points) == 0:
            # If we have no points and no submobjects, return None
            return None

        # If we do not have points (but do have submobjects)
        # use only the points from those.
        if len(self.points) == 0:  # noqa: SIM108
            rv = None
        else:
            # Otherwise, be sure to include our own points
            rv = reduce_func(self.points[:, dim])
        # Recursively ask submobjects (if any) for the biggest/
        # smallest dimension they have and compare it to the return value.
        for mobj in self.submobjects:
            value = mobj.reduce_across_dimension(reduce_func, dim)
            if rv is None:
                rv = value
            elif value is not None:
                rv = reduce_func([value, rv])
        return rv

    def nonempty_submobjects(self) -> Sequence[Mobject]:
        return [
            submob
            for submob in self.submobjects
            if len(submob.submobjects) != 0 or len(submob.points) != 0
        ]

    def get_merged_array(self, array_attr: str) -> np.ndarray:
        """Return all of a given attribute from this mobject and all submobjects.

        May contain duplicates; the order is in a depth-first (pre-order)
        traversal of the submobjects.
        """
        result = getattr(self, array_attr)
        for submob in self.submobjects:
            result = np.append(result, submob.get_merged_array(array_attr), axis=0)
        return result

    def get_all_points(self) -> Point3D_Array:
        """Return all points from this mobject and all submobjects.

        May contain duplicates; the order is in a depth-first (pre-order)
        traversal of the submobjects.
        """
        return self.get_merged_array("points")

    # Getters

    def get_points_defining_boundary(self) -> Point3D_Array:
        """The points the bounding box is made of: those of each mobject of the
        family that define its own boundary (the anchors of paths, not their
        handles).
        """
        parts = [
            p for p in (m._own_boundary_points() for m in self.get_family()) if len(p)
        ]
        if not parts:
            return np.zeros((0, self.dim))
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def _own_boundary_points(self) -> Point3D_Array:
        """The points of this mobject (not its submobjects') that define its
        boundary.
        """
        return self.points

    def get_num_points(self) -> int:
        return len(self.points)

    @overload
    def get_extremum_along_dim(
        self, points: Point3DLike_Array | None = None, dim: int = 0, key: float = 0
    ) -> float: ...

    @overload
    def get_extremum_along_dim(
        self,
        points: Point3DLike_Array | None,
        dim: Sequence[int],
        key: npt.ArrayLike = 0,
    ) -> npt.NDArray[np.float64]: ...

    @overload
    def get_extremum_along_dim(
        self,
        *,
        dim: Sequence[int],
        key: npt.ArrayLike = 0,
    ) -> npt.NDArray[np.float64]: ...

    def get_extremum_along_dim(
        self,
        points: Point3DLike_Array | None = None,
        dim: int | Sequence[int] = 0,
        key: float | npt.ArrayLike = 0,
    ) -> float | npt.NDArray[np.float64]:
        """The lowest (``key < 0``), highest (``key > 0``) or middle (``key == 0``)
        coordinate ``dim`` of ``points`` (by default, the points defining the
        boundary of the mobject).

        ``dim`` and ``key`` may be sequences of the same length: the extrema along
        each of those dimensions, as an array (how :meth:`get_critical_point` asks
        for all of them at once).
        """
        np_points: Point3D_Array = (
            self.get_points_defining_boundary()
            if points is None
            else np.asarray(points)
        )
        values = np_points[:, dim]
        low, high = values.min(axis=0), values.max(axis=0)
        keys = np.asarray(key)
        extrema = np.where(keys < 0, low, np.where(keys > 0, high, (low + high) / 2))
        if np.ndim(dim) == 0:
            return float(extrema)
        return extrema

    def get_critical_point(self, direction: Vector3DLike) -> Point3D:
        """Picture a box bounding the :class:`~.Mobject`.  Such a box has
        9 'critical points': 4 corners, 4 edge center, the
        center. This returns one of them, along the given direction.

        ::

            sample = Arc(start_angle=PI / 7, angle=PI / 5)

            # These are all equivalent
            max_y_1 = sample.get_top()[1]
            max_y_2 = sample.get_critical_point(UP)[1]
            max_y_3 = sample.get_extremum_along_dim(dim=1, key=1)

        """
        all_points = self.get_points_defining_boundary()
        if len(all_points) == 0:
            return np.zeros(self.dim)
        return self.get_extremum_along_dim(
            all_points, dim=range(self.dim), key=np.asarray(direction)[: self.dim]
        )

    # Pseudonyms for more general get_critical_point method

    def get_edge_center(self, direction: Vector3DLike) -> Point3D:
        """Get edge Point3Ds for certain direction."""
        return self.get_critical_point(direction)

    def get_corner(self, direction: Vector3DLike) -> Point3D:
        """Get corner Point3Ds for certain direction."""
        return self.get_critical_point(direction)

    def get_center(self) -> Point3D:
        """Get center Point3Ds"""
        return self.get_critical_point(np.zeros(self.dim))

    def get_center_of_mass(self) -> Point3D:
        return np.apply_along_axis(np.mean, 0, self.get_all_points())

    def get_boundary_point(self, direction: Vector3DLike) -> Point3D:
        all_points = self.get_points_defining_boundary()
        index = np.argmax(np.dot(all_points, direction))
        return all_points[index]

    def get_midpoint(self) -> Point3D:
        """Get Point3Ds of the middle of the path that forms the  :class:`~.Mobject`.

        Examples
        --------

        .. manim:: AngleMidPoint
            :save_last_frame:

            class AngleMidPoint(Scene):
                def construct(self):
                    line1 = Line(ORIGIN, 2*RIGHT)
                    line2 = Line(ORIGIN, 2*RIGHT).rotate_about_origin(80*DEGREES)

                    a = Angle(line1, line2, radius=1.5, other_angle=False)
                    d = Dot(a.get_midpoint()).set_color(RED)

                    self.add(line1, line2, a, d)
                    self.wait()

        """
        return self.point_from_proportion(0.5)

    def get_top(self) -> Point3D:
        """Get top Point3Ds of a box bounding the :class:`~.Mobject`"""
        return self.get_edge_center(UP)

    def get_bottom(self) -> Point3D:
        """Get bottom Point3Ds of a box bounding the :class:`~.Mobject`"""
        return self.get_edge_center(DOWN)

    def get_right(self) -> Point3D:
        """Get right Point3Ds of a box bounding the :class:`~.Mobject`"""
        return self.get_edge_center(RIGHT)

    def get_left(self) -> Point3D:
        """Get left Point3Ds of a box bounding the :class:`~.Mobject`"""
        return self.get_edge_center(LEFT)

    def get_zenith(self) -> Point3D:
        """Get zenith Point3Ds of a box bounding a 3D :class:`~.Mobject`."""
        return self.get_edge_center(OUT)

    def get_nadir(self) -> Point3D:
        """Get nadir (opposite the zenith) Point3Ds of a box bounding a 3D :class:`~.Mobject`."""
        return self.get_edge_center(IN)

    def length_over_dim(self, dim: int) -> float:
        """Measure the length of an :class:`~.Mobject` in a certain direction."""
        max_coord = self.reduce_across_dimension(max, dim)
        min_coord = self.reduce_across_dimension(min, dim)
        if max_coord is None or min_coord is None:
            return 0
        return max_coord - min_coord

    def get_coord(self, dim: int, direction: Vector3DLike = ORIGIN) -> float:
        """Meant to generalize ``get_x``, ``get_y`` and ``get_z``"""
        return self.get_extremum_along_dim(dim=dim, key=np.array(direction)[dim])

    def get_x(self, direction: Vector3DLike = ORIGIN) -> float:
        """Returns x Point3D of the center of the :class:`~.Mobject` as ``float``"""
        return self.get_coord(0, direction)

    def get_y(self, direction: Vector3DLike = ORIGIN) -> float:
        """Returns y Point3D of the center of the :class:`~.Mobject` as ``float``"""
        return self.get_coord(1, direction)

    def get_z(self, direction: Vector3DLike = ORIGIN) -> float:
        """Returns z Point3D of the center of the :class:`~.Mobject` as ``float``"""
        return self.get_coord(2, direction)

    def get_start(self) -> Point3D:
        """Returns the point, where the stroke that surrounds the :class:`~.Mobject` starts."""
        self._throw_error_if_no_points()
        return np.array(self.points[0])

    def get_end(self) -> Point3D:
        """Returns the point, where the stroke that surrounds the :class:`~.Mobject` ends."""
        self._throw_error_if_no_points()
        return np.array(self.points[-1])

    def get_start_and_end(self) -> tuple[Point3D, Point3D]:
        """Returns starting and ending point of a stroke as a ``tuple``."""
        return self.get_start(), self.get_end()

    def point_from_proportion(self, alpha: float) -> Point3D:
        raise NotImplementedError("Please override in a child class.")

    def proportion_from_point(self, point: Point3DLike) -> float:
        raise NotImplementedError("Please override in a child class.")

    def get_pieces(self, n_pieces: int) -> Group[Self]:
        template = self.copy()
        template.submobjects = []
        alphas = np.linspace(0, 1, n_pieces + 1)
        pieces: Group[Self] = Group()
        for start, end in it.pairwise(alphas):
            piece = template.copy()
            partial = getattr(piece, "pointwise_become_partial", None)
            if not callable(partial):
                raise TypeError(f"{type(self).__name__} cannot be drawn in parts.")
            partial(self, start, end)
            pieces.add(piece)
        return pieces

    def has_points(self) -> bool:
        """Check if :class:`~.Mobject` contains points."""
        return len(self.points) > 0

    def has_no_points(self) -> bool:
        """Check if :class:`~.Mobject` *does not* contains points."""
        return not self.has_points()

    # Match other mobject properties

    def match_color(self, mobject: Mobject) -> Self:
        """Match the color with the color of another :class:`~.Mobject`."""
        return self.set_color(mobject.get_color())

    def match_dim_size(self, mobject: Mobject, dim: int, **kwargs: Any) -> Self:
        """Match the specified dimension with the dimension of another :class:`~.Mobject`."""
        return self.rescale_to_fit(mobject.length_over_dim(dim), dim, **kwargs)

    def match_width(self, mobject: Mobject, **kwargs: Any) -> Self:
        """Match the width with the width of another :class:`~.Mobject`."""
        return self.match_dim_size(mobject, 0, **kwargs)

    def match_height(self, mobject: Mobject, **kwargs: Any) -> Self:
        """Match the height with the height of another :class:`~.Mobject`."""
        return self.match_dim_size(mobject, 1, **kwargs)

    def match_depth(self, mobject: Mobject, **kwargs: Any) -> Self:
        """Match the depth with the depth of another :class:`~.Mobject`."""
        return self.match_dim_size(mobject, 2, **kwargs)

    def match_coord(
        self, mobject: Mobject, dim: int, direction: Vector3DLike = ORIGIN
    ) -> Self:
        """Match the Point3Ds with the Point3Ds of another :class:`~.Mobject`."""
        return self.set_coord(
            mobject.get_coord(dim, direction),
            dim=dim,
            direction=direction,
        )

    def match_x(self, mobject: Mobject, direction: Vector3DLike = ORIGIN) -> Self:
        """Match x coord. to the x coord. of another :class:`~.Mobject`."""
        return self.match_coord(mobject, 0, direction)

    def match_y(self, mobject: Mobject, direction: Vector3DLike = ORIGIN) -> Self:
        """Match y coord. to the x coord. of another :class:`~.Mobject`."""
        return self.match_coord(mobject, 1, direction)

    def match_z(self, mobject: Mobject, direction: Vector3DLike = ORIGIN) -> Self:
        """Match z coord. to the x coord. of another :class:`~.Mobject`."""
        return self.match_coord(mobject, 2, direction)

    def align_to(
        self,
        mobject_or_point: Mobject | Point3DLike,
        direction: Vector3DLike = ORIGIN,
    ) -> Self:
        """Aligns mobject to another :class:`~.Mobject` in a certain direction.

        Examples:
        mob1.align_to(mob2, UP) moves mob1 vertically so that its
        top edge lines ups with mob2's top edge.
        """
        if isinstance(mobject_or_point, Mobject):
            point = mobject_or_point.get_critical_point(direction)
        else:
            point = mobject_or_point

        for dim in range(self.dim):
            if direction[dim] != 0:
                self.set_coord(point[dim], dim, direction)
        return self

    # Family matters

    @overload
    def __getitem__(self, value: int) -> Self | M: ...
    @overload
    def __getitem__(self, value: slice) -> Group[Any]: ...
    def __getitem__(self, value: Any) -> Mobject:
        if isinstance(value, slice):
            GroupClass = self.get_group_class()

            if self.has_no_points():
                return GroupClass(*self.submobjects[value])

            r = range(*value.indices(len(self)))
            if not r:  # If slice is empty
                return GroupClass()
            if 0 not in r:
                # If self is not included in the slice, we can gain a small speed boost
                # by indexing directly into the submobjects list.
                stop = r.stop - 1 if (r.step > 0 or r.stop > 0) else None
                return GroupClass(*self.submobjects[r.start - 1 : stop : r.step])

            return GroupClass(*[self.submobjects[i - 1] if i != 0 else self for i in r])

        index: int = range(len(self))[value]  # Normalize the index
        if self.has_no_points():
            return self.submobjects[index]
        return self if index == 0 else self.submobjects[index - 1]

    def __iter__(self) -> Iterator[Self | M]:
        return it.chain([self] if self.has_points() else [], self.submobjects)

    def __len__(self) -> int:
        return len(self.submobjects) + (1 if self.has_points() else 0)

    def get_group_class(self) -> type[Group]:
        return Group

    @staticmethod
    def get_mobject_type_class() -> type[Mobject]:
        """Return the base class of this mobject type."""
        return Mobject

    def split(self) -> list[Mobject]:
        result: list[Mobject] = [self] if len(self.points) > 0 else []
        return result + self.submobjects

    # TODO: remove ``recurse`` (unused; kept so that existing calls keep working).
    def get_family(self, recurse: bool = True) -> list[Mobject]:
        """Lists all mobjects in the hierarchy (family) of the given mobject,
        including the mobject itself and all its submobjects recursively.

        Parameters
        ----------
        recurse
            Unused; all members of the family are returned.

        Returns
        -------
        list[Mobject]
            A list of mobjects in the family of the given mobject.

        Examples
        --------
        ::

            >>> from manim import Square, Rectangle, VGroup, Group, Mobject, VMobject
            >>> s, r, m, v = Square(), Rectangle(), Mobject(), VMobject()
            >>> vg = VGroup(s, r)
            >>> gr = Group(vg, m, v)
            >>> gr.get_family()
            [Group(Group of 2 submobjects, Mobject, VMobject), Group(Square, Rectangle), Square, Rectangle, Mobject, VMobject]

        See also
        --------
        :meth:`~.Mobject.family_members_with_points`, :meth:`~.Mobject.align_data`

        """
        return remove_list_redundancies(list(self._iter_family(set())))

    def _iter_family(self, active_path: MutableSet[Mobject]) -> Iterator[Mobject]:
        if self in active_path:
            return

        active_path.add(self)
        try:
            yield self
            for submobject in self.submobjects:
                yield from submobject._iter_family(active_path)
        finally:
            active_path.remove(self)

    def family_members_with_points(self) -> list[Mobject]:
        """Filters the list of family members (generated by :meth:`.get_family`) to include only mobjects with points.

        Returns
        -------
        list[Mobject]
            A list of mobjects that have points.

        Examples
        --------
        ::

            >>> from manim import Square, Rectangle, VGroup, Group, Mobject, VMobject
            >>> s, r, m, v = Square(), Rectangle(), Mobject(), VMobject()
            >>> vg = VGroup(s, r)
            >>> gr = Group(vg, m, v)
            >>> gr.family_members_with_points()
            [Square, Rectangle]

        See also
        --------
        :meth:`~.Mobject.get_family`

        """
        return [m for m in self.get_family() if m.get_num_points() > 0]

    def arrange(
        self,
        direction: Vector3DLike = RIGHT,
        buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFFER,
        center: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Sorts :class:`~.Mobject` next to each other on screen.

        Examples
        --------

        .. manim:: Example
            :save_last_frame:

            class Example(Scene):
                def construct(self):
                    s1 = Square()
                    s2 = Square()
                    s3 = Square()
                    s4 = Square()
                    x = VGroup(s1, s2, s3, s4).set_x(0).arrange(buff=1.0)
                    self.add(x)
        """
        for m1, m2 in it.pairwise(self.submobjects):
            m2.next_to(m1, direction, buff, **kwargs)
        if center:
            self.center()
        return self

    def arrange_in_grid(
        self,
        rows: int | None = None,
        cols: int | None = None,
        buff: float | tuple[float, float] = MED_SMALL_BUFF,
        cell_alignment: Vector3DLike = ORIGIN,
        row_alignments: str | None = None,  # "ucd"
        col_alignments: str | None = None,  # "lcr"
        row_heights: Iterable[float | None] | None = None,
        col_widths: Iterable[float | None] | None = None,
        flow_order: str = "rd",
        **kwargs: Any,
    ) -> Self:
        """Arrange submobjects in a grid.

        Parameters
        ----------
        rows
            The number of rows in the grid.
        cols
            The number of columns in the grid.
        buff
            The gap between grid cells. To specify a different buffer in the horizontal and
            vertical directions, a tuple of two values can be given - ``(row, col)``.
        cell_alignment
            The way each submobject is aligned in its grid cell.
        row_alignments
            The vertical alignment for each row (top to bottom). Accepts the following characters: ``"u"`` -
            up, ``"c"`` - center, ``"d"`` - down.
        col_alignments
            The horizontal alignment for each column (left to right). Accepts the following characters ``"l"`` - left,
            ``"c"`` - center, ``"r"`` - right.
        row_heights
            Defines a list of heights for certain rows (top to bottom). If the list contains
            ``None``, the corresponding row will fit its height automatically based
            on the highest element in that row.
        col_widths
            Defines a list of widths for certain columns (left to right). If the list contains ``None``, the
            corresponding column will fit its width automatically based on the widest element in that column.
        flow_order
            The order in which submobjects fill the grid. Can be one of the following values:
            "rd", "dr", "ld", "dl", "ru", "ur", "lu", "ul". ("rd" -> fill rightwards then downwards)

        Returns
        -------
        :class:`Mobject`
            ``self``

        Raises
        ------
        ValueError
            If ``rows`` and ``cols`` are too small to fit all submobjects.
        ValueError
            If :code:`cols`, :code:`col_alignments` and :code:`col_widths` or :code:`rows`,
            :code:`row_alignments` and :code:`row_heights` have mismatching sizes.

        Notes
        -----
        If only one of ``cols`` and ``rows`` is set implicitly, the other one will be chosen big
        enough to fit all submobjects. If neither is set, they will be chosen to be about the same,
        tending towards ``cols`` > ``rows`` (simply because videos are wider than they are high).

        If both ``cell_alignment`` and ``row_alignments`` / ``col_alignments`` are
        defined, the latter has higher priority.

        Examples
        --------
        .. manim:: ExampleBoxes
            :save_last_frame:

            class ExampleBoxes(Scene):
                def construct(self):
                    boxes=VGroup(*[Square() for s in range(0,6)])
                    boxes.arrange_in_grid(rows=2, buff=0.1)
                    self.add(boxes)


        .. manim:: ArrangeInGrid
            :save_last_frame:

            class ArrangeInGrid(Scene):
                def construct(self):
                    boxes = VGroup(*[
                        Rectangle(WHITE, 0.5, 0.5).add(Text(str(i+1)).scale(0.5))
                        for i in range(24)
                    ])
                    self.add(boxes)

                    boxes.arrange_in_grid(
                        buff=(0.25,0.5),
                        col_alignments="lccccr",
                        row_alignments="uccd",
                        col_widths=[1, *[None]*4, 1],
                        row_heights=[1, None, None, 1],
                        flow_order="dr"
                    )


        """
        # local import to avoid import cycle
        from manim.mobject.geometry.line import Line

        mobs: list[Mobject] = [*self.submobjects]
        start_pos = self.get_center()

        # get cols / rows values if given (implicitly)
        def init_size(
            num: int | None,
            alignments: str | None,
            sizes: Iterable[float | None] | None,
        ) -> int | None:
            if num is not None:
                return num
            if alignments is not None:
                return len(alignments)
            if sizes is not None:
                return len(list(sizes))
            return None

        cols = init_size(cols, col_alignments, col_widths)
        rows = init_size(rows, row_alignments, row_heights)

        # calculate rows cols
        if rows is None and cols is None:
            cols = math.ceil(math.sqrt(len(mobs)))
            # make the grid as close to quadratic as possible.
            # choosing cols first can results in cols>rows.
            # This is favored over rows>cols since in general
            # the scene is wider than high.
        if rows is None:
            assert isinstance(cols, int)
            rows = math.ceil(len(mobs) / cols)
        if cols is None:
            cols = math.ceil(len(mobs) / rows)
        if rows * cols < len(mobs):
            raise ValueError("Too few rows and columns to fit all submobjetcs.")
        # rows and cols are now finally valid.

        if isinstance(buff, tuple):
            buff_x = buff[0]
            buff_y = buff[1]
        else:
            buff_x = buff_y = buff

        # Initialize alignments correctly
        def init_alignments(
            alignments: str | None,
            num: int,
            char_to_direction: dict[str, Vector3D],
            name: str,
            dir_: Vector3D,
        ) -> list[Vector3D]:
            if alignments is None:
                # Use cell_alignment as fallback
                return [cell_alignment * dir_] * num
            if len(alignments) != num:
                raise ValueError(f"{name}_alignments has a mismatching size.")
            alignment_directions = [char_to_direction[char] for char in alignments]
            return alignment_directions

        row_alignment_directions = init_alignments(
            row_alignments,
            rows,
            {"u": UP, "c": ORIGIN, "d": DOWN},
            "row",
            RIGHT,
        )
        col_alignment_directions = init_alignments(
            col_alignments,
            cols,
            {"l": LEFT, "c": ORIGIN, "r": RIGHT},
            "col",
            UP,
        )
        # Now row_alignment[r] + col_alignment[c] is the alignment in cell [r][c]

        mapper: dict[str, Callable[[int, int], int]] = {
            "dr": lambda r, c: (rows - r - 1) + c * rows,
            "dl": lambda r, c: (rows - r - 1) + (cols - c - 1) * rows,
            "ur": lambda r, c: r + c * rows,
            "ul": lambda r, c: r + (cols - c - 1) * rows,
            "rd": lambda r, c: (rows - r - 1) * cols + c,
            "ld": lambda r, c: (rows - r - 1) * cols + (cols - c - 1),
            "ru": lambda r, c: r * cols + c,
            "lu": lambda r, c: r * cols + (cols - c - 1),
        }
        if flow_order not in mapper:
            raise ValueError(
                'flow_order must be one of the following values: "dr", "rd", "ld" "dl", "ru", "ur", "lu", "ul".',
            )
        get_mob_index_by_position = mapper[flow_order]

        # Reverse row_alignment_directions and row_heights. Necessary since the
        # grid filling is handled bottom up for simplicity reasons.
        row_alignment_directions.reverse()
        row_heights_list = list(row_heights) if row_heights is not None else []
        row_heights_list.reverse()
        col_widths_list = list(col_widths) if col_widths is not None else []

        placeholder = Mobject()
        # Used to fill up the grid temporarily, doesn't get added to the scene.
        # In this case a Mobject is better than None since it has width and height
        # properties of 0.

        mobs.extend([placeholder] * (rows * cols - len(mobs)))
        grid = [
            [mobs[get_mob_index_by_position(r, c)] for c in range(cols)]
            for r in range(rows)
        ]

        measured_heigths = [
            max(grid[r][c].height for c in range(cols)) for r in range(rows)
        ]
        measured_widths = [
            max(grid[r][c].width for r in range(rows)) for c in range(cols)
        ]

        # Initialize row_heights / col_widths correctly using measurements as fallback
        def init_sizes(
            sizes: list[float | None] | None, num: int, measures: list[float], name: str
        ) -> list[float]:
            if sizes is None or len(sizes) == 0:
                sizes = [None] * num
            if len(sizes) != num:
                raise ValueError(f"{name} has a mismatching size.")
            return [
                size if size is not None else measure
                for size, measure in zip(sizes, measures, strict=False)
            ]

        heights = init_sizes(row_heights_list, rows, measured_heigths, "row_heights")
        widths = init_sizes(col_widths_list, cols, measured_widths, "col_widths")

        x, y = 0.0, 0.0
        for r in range(rows):
            x = 0
            for c in range(cols):
                if grid[r][c] is not placeholder:
                    alignment = (
                        row_alignment_directions[r] + col_alignment_directions[c]
                    )
                    line = Line(
                        x * RIGHT + y * UP,
                        (x + widths[c]) * RIGHT + (y + heights[r]) * UP,
                    )
                    # Use a mobject to avoid rewriting align inside
                    # box code that Mobject.move_to(Mobject) already
                    # includes.

                    grid[r][c].move_to(line, alignment)
                x += widths[c] + buff_x
            y += heights[r] + buff_y

        self.move_to(start_pos)
        return self

    def sort(
        self,
        point_to_num_func: Callable[[Point3DLike], float] = lambda p: p[0],
        submob_func: Callable[[Mobject], Any] | None = None,
    ) -> Self:
        """Sorts the list of :attr:`submobjects` by a function defined by ``submob_func``."""
        if submob_func is None:

            def submob_func(m: Mobject) -> float:
                return point_to_num_func(m.get_center())

        self.submobjects.sort(key=submob_func)
        return self

    def shuffle(self, recursive: bool = False) -> Self:
        """Shuffles the list of :attr:`submobjects`."""
        if recursive:
            for submob in self.submobjects:
                submob.shuffle(recursive=True)
        random.shuffle(self.submobjects)
        return self

    def invert(self, recursive: bool = False) -> Self:
        """Inverts the list of :attr:`submobjects`.

        Parameters
        ----------
        recursive
            If ``True``, all submobject lists of this mobject's family are inverted.

        Examples
        --------

        .. manim:: InvertSumobjectsExample

            class InvertSumobjectsExample(Scene):
                def construct(self):
                    s = VGroup(*[Dot().shift(i*0.1*RIGHT) for i in range(-20,20)])
                    s2 = s.copy()
                    s2.invert()
                    s2.shift(DOWN)
                    self.play(Write(s), Write(s2))
        """
        if recursive:
            for submob in self.submobjects:
                submob.invert(recursive=True)
        self.submobjects.reverse()
        return self

    # Just here to keep from breaking old scenes.
    def arrange_submobjects(self, *args: Any, **kwargs: Any) -> Self:
        """Arrange the position of :attr:`submobjects` with a small buffer.

        Examples
        --------

        .. manim:: ArrangeSumobjectsExample
            :save_last_frame:

            class ArrangeSumobjectsExample(Scene):
                def construct(self):
                    s= VGroup(*[Dot().shift(i*0.1*RIGHT*np.random.uniform(-1,1)+UP*np.random.uniform(-1,1)) for i in range(0,15)])
                    s.shift(UP).set_color(BLUE)
                    s2= s.copy().set_color(RED)
                    s2.arrange_submobjects()
                    s2.shift(DOWN)
                    self.add(s,s2)

        """
        return self.arrange(*args, **kwargs)

    def sort_submobjects(self, *args: Any, **kwargs: Any) -> Self:
        """Sort the :attr:`submobjects`"""
        return self.sort(*args, **kwargs)

    def shuffle_submobjects(self, *args: Any, **kwargs: Any) -> Self:
        """Shuffles the order of :attr:`submobjects`

        Examples
        --------

        .. manim:: ShuffleSubmobjectsExample

            class ShuffleSubmobjectsExample(Scene):
                def construct(self):
                    s= VGroup(*[Dot().shift(i*0.1*RIGHT) for i in range(-20,20)])
                    s2= s.copy()
                    s2.shuffle_submobjects()
                    s2.shift(DOWN)
                    self.play(Write(s), Write(s2))
        """
        return self.shuffle(*args, **kwargs)

    # Alignment
    def align_data(self, mobject: Mobject, skip_point_alignment: bool = False) -> Self:
        """Aligns the family structure and data of this mobject with another mobject.

        Afterwards, the two mobjects will have the same number of submobjects
        (see :meth:`.align_submobjects`) and the same parent structure (see
        :meth:`.null_point_align`). If ``skip_point_alignment`` is ``False``,
        they will also have the same number of points (see :meth:`.align_points`).

        Parameters
        ----------
        mobject
            The other mobject this mobject should be aligned to.
        skip_point_alignment
            Controls whether or not the computationally expensive
            point alignment is skipped (default: ``False``).


        .. note::

            This method is primarily used internally by :meth:`.become` and the
            :class:`~.Transform` animation to ensure that mobjects are structurally
            compatible before transformation.

        Examples
        --------
        ::

            >>> from manim import Rectangle, Line, ORIGIN, RIGHT
            >>> rect = Rectangle(width=4.0, height=2.0, grid_xstep=1.0, grid_ystep=0.5)
            >>> line = Line(start=ORIGIN,end=RIGHT)
            >>> line.align_data(rect)
            Line
            >>> len(line.get_family()) == len(rect.get_family())
            True
            >>> line.get_num_points() == rect.get_num_points()
            True

        See also
        --------
        :class:`~.Transform`, :meth:`~.Mobject.become`, :meth:`~.VMobject.align_points`, :meth:`~.Mobject.get_family`

        """
        self.null_point_align(mobject)
        self.align_submobjects(mobject)
        if not skip_point_alignment:
            self.align_points(mobject)
        # Recurse
        for m1, m2 in zip(self.submobjects, mobject.submobjects, strict=True):
            m1.align_data(m2, skip_point_alignment=skip_point_alignment)
        return self

    def get_point_mobject(self, center: Point3DLike | None = None) -> Point:
        """The simplest :class:`~.Mobject` to be transformed to or from self.
        Should by a point of the appropriate type
        """
        msg = f"get_point_mobject not implemented for {self.__class__.__name__}"
        raise NotImplementedError(msg)

    def align_points(self, mobject: Mobject) -> Self:
        count1 = self.get_num_points()
        count2 = mobject.get_num_points()
        if count1 < count2:
            self.align_points_with_larger(mobject)
        elif count2 < count1:
            mobject.align_points_with_larger(self)
        return self

    def align_points_with_larger(self, larger_mobject: Mobject) -> Self:
        raise NotImplementedError("Please override in a child class.")

    def align_submobjects(self, mobject: Mobject) -> Self:
        # Empty handles have no native point type. Fade copies of the other
        # side instead, preserving each member's geometry type (including meshes).
        for empty, other in ((self, mobject), (mobject, self)):
            if isinstance(empty, Group) and not empty.submobjects and other.submobjects:
                empty._align_empty_group(other)
                return self
        mob1 = self
        mob2 = mobject
        n1 = len(mob1.submobjects)
        n2 = len(mob2.submobjects)
        mob1.add_n_more_submobjects(max(0, n2 - n1))
        mob2.add_n_more_submobjects(max(0, n1 - n2))
        return self

    def null_point_align(self, mobject: Mobject) -> Self:
        """If a :class:`~.Mobject` with points is being aligned to
        one without, treat both as groups, and push
        the one with points into its own submobjects
        list.

        Returns
        -------
        :class:`Mobject`
            ``self``
        """
        for m1, m2 in (self, mobject), (mobject, self):
            if m1.has_no_points() and m2.has_points():
                m2.push_self_into_submobjects()
        return self

    def push_self_into_submobjects(self) -> Self:
        copy = self.copy()
        copy.submobjects = []
        self.reset_points()
        self.add(cast("M", copy))
        return self

    def add_n_more_submobjects(self, n: int) -> Self | None:
        if n == 0:
            return None

        curr = len(self.submobjects)
        if curr == 0:
            # If empty, simply add n point mobjects
            self.submobjects = [cast("M", self.get_point_mobject()) for k in range(n)]
            return None

        target = curr + n
        # TODO, factor this out to utils so as to reuse
        # with VMobject.insert_n_curves
        repeat_indices = (np.arange(target) * curr) // target
        split_factors = [sum(repeat_indices == i) for i in range(curr)]
        new_submobs = []
        for submob, sf in zip(self.submobjects, split_factors, strict=True):
            new_submobs.append(submob)
            new_submobs.extend(submob.copy().fade(1) for _ in range(1, sf))
        self.submobjects = new_submobs
        return self

    def repeat_submobject(self, submob: Mobject) -> Mobject:
        return submob.copy()

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: PathFuncType = straight_path(),
    ) -> Self:
        """Turns this :class:`~.Mobject` into an interpolation between ``mobject1``
        and ``mobject2``.

        The interpolation is applied to the points and color of the mobject.

        Parameters
        ----------
        mobject1
            The starting Mobject.
        mobject2
            The target Mobject.
        alpha
            Interpolation factor between 0 (at ``mobject1``) and 1 (at ``mobject2``).
        path_func
            The function defining the interpolation path. Defaults to a straight path.

        Returns
        -------
        :class:`Mobject`
            ``self``


        .. note::

            - Both mobjects must have the same number of points. If not, this will raise an error.
              Use :meth:`~.VMobject.align_points` to match point counts beforehand if needed.
            - This method is used internally by the :class:`~.Transform` animation
              to interpolate between two mobjects during a transformation.

        Examples
        --------

        .. manim:: InterpolateExample
            :save_last_frame:

            class InterpolateExample(Scene):
                def construct(self):
                    # No need for point alignment:
                    dotL = Dot(color=DARK_GREY).to_edge(LEFT)
                    dotR = Dot(color=YELLOW).scale(10).to_edge(RIGHT)
                    dotMid1 = VMobject().interpolate(dotL, dotR, alpha=0.1)
                    dotMid2 = VMobject().interpolate(dotL, dotR, alpha=0.25)
                    dotMid3 = VMobject().interpolate(dotL, dotR, alpha=0.5)
                    dotMid4 = VMobject().interpolate(dotL, dotR, alpha=0.75)
                    dots = VGroup(dotL, dotR, dotMid1, dotMid2, dotMid3, dotMid4)

                    # Needs point alignment:
                    line = Line(ORIGIN, UP).to_edge(LEFT)
                    sq = Square(color=RED, fill_opacity=1, stroke_color=BLUE).to_edge(RIGHT)
                    line.align_points(sq)
                    mid1 = VMobject().interpolate(line, sq, alpha=0.1)
                    mid2 = VMobject().interpolate(line, sq, alpha=0.25)
                    mid3 = VMobject().interpolate(line, sq, alpha=0.5)
                    mid4 = VMobject().interpolate(line, sq, alpha=0.75)
                    linesquares = VGroup(line, sq, mid1, mid2, mid3, mid4)

                    self.add(VGroup(dots, linesquares).arrange(DOWN, buff=1))
        See also
        --------
        :class:`~.Transform`, :meth:`~.VMobject.align_points`, :meth:`~.VMobject.interpolate_color`

        """
        self.points = path_func(mobject1.points, mobject2.points, alpha)
        self.interpolate_color(mobject1, mobject2, alpha)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        # Pure composites have no appearance to interpolate; their children do.
        if self.has_no_points():
            return self
        raise NotImplementedError("Please override in a child class.")

    def become(
        self,
        mobject: Mobject,
        match_height: bool = False,
        match_width: bool = False,
        match_depth: bool = False,
        match_center: bool = False,
        stretch: bool = False,
    ) -> Self:
        """Edit points, colors and submobjects to be identical
        to another :class:`~.Mobject`

        .. note::

            If both match_height and match_width are ``True`` then the transformed :class:`~.Mobject`
            will match the height first and then the width.

        Parameters
        ----------
        match_height
            Whether or not to preserve the height of the original
            :class:`~.Mobject`.
        match_width
            Whether or not to preserve the width of the original
            :class:`~.Mobject`.
        match_depth
            Whether or not to preserve the depth of the original
            :class:`~.Mobject`.
        match_center
            Whether or not to preserve the center of the original
            :class:`~.Mobject`.
        stretch
            Whether or not to stretch the target mobject to match the
            the proportions of the original :class:`~.Mobject`.

        Examples
        --------
        .. manim:: BecomeScene

            class BecomeScene(Scene):
                def construct(self):
                    circ = Circle(fill_color=RED, fill_opacity=0.8)
                    square = Square(fill_color=BLUE, fill_opacity=0.2)
                    self.add(circ)
                    self.wait(0.5)
                    circ.become(square)
                    self.wait(0.5)


        The following examples illustrate how mobject measurements
        change when using the ``match_...`` and ``stretch`` arguments.
        We start with a rectangle that is 2 units high and 4 units wide,
        which we want to turn into a circle of radius 3::

            >>> from manim import Rectangle, Circle
            >>> import numpy as np
            >>> rect = Rectangle(height=2, width=4)
            >>> circ = Circle(radius=3)

        With ``stretch=True``, the target circle is deformed to match
        the proportions of the rectangle, which results in the target
        mobject being an ellipse with height 2 and width 4. We can
        check that the resulting points satisfy the ellipse equation
        :math:`x^2/a^2 + y^2/b^2 = 1` with :math:`a = 4/2` and :math:`b = 2/2`
        being the semi-axes::

            >>> result = rect.copy().become(circ, stretch=True)
            >>> result.height, result.width
            (np.float64(2.0), np.float64(4.0))
            >>> ellipse_points = np.array(result.get_anchors())
            >>> ellipse_eq = np.sum(ellipse_points**2 * [1/4, 1, 0], axis=1)
            >>> np.allclose(ellipse_eq, 1)
            True

        With ``match_height=True`` and ``match_width=True`` the circle is
        scaled such that the height or the width of the rectangle will
        be preserved, respectively.
        The points of the resulting mobject satisfy the circle equation
        :math:`x^2 + y^2 = r^2` for the corresponding radius :math:`r`::

            >>> result = rect.copy().become(circ, match_height=True)
            >>> result.height, result.width
            (np.float64(2.0), np.float64(2.0))
            >>> circle_points = np.array(result.get_anchors())
            >>> circle_eq = np.sum(circle_points**2, axis=1)
            >>> np.allclose(circle_eq, 1)
            True
            >>> result = rect.copy().become(circ, match_width=True)
            >>> result.height, result.width
            (np.float64(4.0), np.float64(4.0))
            >>> circle_points = np.array(result.get_anchors())
            >>> circle_eq = np.sum(circle_points**2, axis=1)
            >>> np.allclose(circle_eq, 2**2)
            True

        With ``match_center=True``, the resulting mobject is moved such that
        its center is the same as the center of the original mobject::

            >>> rect = rect.shift(np.array([0, 1, 0]))
            >>> np.allclose(rect.get_center(), circ.get_center())
            False
            >>> result = rect.copy().become(circ, match_center=True)
            >>> np.allclose(rect.get_center(), result.get_center())
            True

        See also
        --------
        :meth:`~.Mobject.align_data`, :meth:`~.VMobject.interpolate_color`
        """
        if stretch or match_height or match_width or match_depth or match_center:
            mobject = mobject.copy()
            if stretch:
                mobject.stretch_to_fit_height(self.height)
                mobject.stretch_to_fit_width(self.width)
                mobject.stretch_to_fit_depth(self.depth)
            else:
                if match_height:
                    mobject.match_height(self)
                if match_width:
                    mobject.match_width(self)
                if match_depth:
                    mobject.match_depth(self)

            if match_center:
                mobject.move_to(self.get_center())

        # Unlike a Transform there is no interpolation that needs invisible
        # stand-ins here. Restoring an empty selection should really empty it.
        if isinstance(self, Group) and isinstance(mobject, Group) and not mobject:
            self.submobjects.clear()
            return self
        self.align_data(mobject, skip_point_alignment=True)
        for sm1, sm2 in zip(self.get_family(), mobject.get_family(), strict=True):
            sm1._become(sm2, match_style=True)
        return self

    def match_points(self, mobject: Mobject, copy_submobjects: bool = True) -> Self:
        """Edit points, positions, and submobjects to be identical
        to another :class:`~.Mobject`, while keeping the style unchanged.

        Examples
        --------
        .. manim:: MatchPointsScene

            class MatchPointsScene(Scene):
                def construct(self):
                    circ = Circle(fill_color=RED, fill_opacity=0.8)
                    square = Square(fill_color=BLUE, fill_opacity=0.2)
                    self.add(circ)
                    self.wait(0.5)
                    self.play(circ.animate.match_points(square))
                    self.wait(0.5)
        """
        for sm1, sm2 in zip(self.get_family(), mobject.get_family(), strict=False):
            sm1._become(sm2, match_style=False)
        return self

    def _become(self, mobject: Mobject, *, match_style: bool) -> None:
        """Take one family member's geometry and, for become, its appearance."""
        self.points = mobject.points
        if match_style:
            self.interpolate_color(self, mobject, 1)

    def _throw_error_if_no_points(self) -> None:
        if self.has_no_points():
            error_reason = (
                f"{self!r} has no points, but a method which requires points was called"
            )
            pointful_family_members = self.family_members_with_points()
            if pointful_family_members:
                count = len(pointful_family_members)
                error_reason += (
                    f". Its family contains {count} "
                    f"mobject{'' if count == 1 else 's'} with points."
                )
            raise ValueError(error_reason)

    # About z-index
    def set_z_index(
        self,
        z_index_value: float,
        family: bool = True,
    ) -> Self:
        """Sets the :class:`~.Mobject`'s :attr:`z_index` to the value specified in `z_index_value`.

        Parameters
        ----------
        z_index_value
            The new value of :attr:`z_index` set.
        family
            If ``True``, the :attr:`z_index` value of all submobjects is also set.

        Returns
        -------
        :class:`Mobject`
            The Mobject itself, after :attr:`z_index` is set. For chaining purposes. (Returns `self`.)

        Examples
        --------
        .. manim:: SetZIndex
            :save_last_frame:

            class SetZIndex(Scene):
                def construct(self):
                    text = Text('z_index = 3', color = PURE_RED).shift(UP).set_z_index(3)
                    square = Square(2, fill_opacity=1).set_z_index(2)
                    tex = Tex(r'zIndex = 1', color = PURE_BLUE).shift(DOWN).set_z_index(1)
                    circle = Circle(radius = 1.7, color = GREEN, fill_opacity = 1) # z_index = 0

                    # Displaying order is now defined by z_index values
                    self.add(text)
                    self.add(square)
                    self.add(tex)
                    self.add(circle)
        """
        for mob in self.get_family() if family else [self]:
            mob.z_index = z_index_value
        return self

    def fix_in_frame(self, family: bool = True) -> Self:
        """Keep the mobject (and, with ``family``, its family) in place on screen
        when the camera moves.

        They are drawn as if the camera were at its default position: centered at
        the origin, with the default frame size, without rotation or zoom. Useful
        for titles and labels in scenes with a moving or rotating camera.

        See Also
        --------
        :meth:`unfix_from_frame`, :meth:`.ThreeDScene.add_fixed_in_frame_mobjects`
        """
        for mob in self.get_family() if family else [self]:
            mob.is_fixed_in_frame = True
        return self

    def unfix_from_frame(self, family: bool = True) -> Self:
        """Undo :meth:`fix_in_frame` for the mobject (and, with ``family``, its
        family).
        """
        for mob in self.get_family() if family else [self]:
            mob.is_fixed_in_frame = False
        return self

    def fix_orientation(
        self,
        *,
        center_func: Callable[[], Point3D] | None = None,
        use_static_center_func: bool = False,
        family: bool = True,
    ) -> Self:
        """Keep the mobject (and, with ``family``, its family) facing the camera
        when it rotates.

        The mobject moves with the point returned by ``center_func`` (by default its
        current center) but is not rotated with the scene.

        A copy keeps facing the camera as the copied object does: the copy of a
        mobject (or of a whole group) follows its own center, also when a member of
        a group is copied alone; a static center or a ``center_func`` is kept as it
        is.

        Parameters
        ----------
        center_func
            The function returning the point the mobject moves with.
        use_static_center_func
            Without ``center_func``: use the center at the time of this call instead
            of following the mobject's center.
        family
            Whether the mobject's family faces the camera too.

        See Also
        --------
        :meth:`unfix_orientation`, :meth:`.ThreeDScene.add_fixed_orientation_mobjects`
        """
        point = self.get_center() if use_static_center_func else None
        for mob in self.get_family() if family else [self]:
            if center_func is not None:
                mob._fixed_orientation = _FixedOrientation(mob, func=center_func)
            elif point is not None:
                mob._fixed_orientation = _FixedOrientation(mob, point=point)
            else:
                mob._fixed_orientation = _FixedOrientation(mob, center_of=self)
        return self

    @property
    def has_fixed_orientation(self) -> bool:
        """Whether the mobject keeps facing the camera (see :meth:`fix_orientation`)."""
        return self._fixed_orientation is not None

    def unfix_orientation(self, family: bool = True) -> Self:
        """Undo :meth:`fix_orientation` for the mobject (and, with ``family``, its
        family).
        """
        for mob in self.get_family() if family else [self]:
            mob._fixed_orientation = None
        return self

    def set_z_index_by_z_Point3D(self) -> Self:
        """Sets the :class:`~.Mobject`'s z Point3D to the value of :attr:`z_index`.

        Returns
        -------
        :class:`Mobject`
            The Mobject itself, after :attr:`z_index` is set. (Returns `self`.)
        """
        z_coord = self.get_center()[-1]
        self.set_z_index(z_coord)
        return self


# __init_subclass__ wraps the __init__ of subclasses; Mobject's own is wrapped here.
Mobject.__init__ = _checking_fields(Mobject, Mobject.__init__)


def _supports(mobject: Mobject, method: str) -> bool:
    """Distinguish local style implementations from Mobject's traversal methods."""
    # Even on subclasses, groups have no local style. Their overrides can
    # operate on the whole collection, which we are already traversing.
    if isinstance(mobject, Group):
        return False
    if method == "get_color":
        return True  # Unlike fill and stroke, a plain Mobject has a color.
    local = getattr(type(mobject), method, None)
    return callable(local) and local is not getattr(Mobject, method, None)


def _match_submobject_styles(submobjects: Sequence[Mobject], other: Mobject) -> bool:
    """Pair the two families by position, skipping members without a style."""
    seen: set[Mobject] = set()

    def match(parts: Sequence[Mobject], source: Mobject) -> bool:
        if not parts:
            return False
        matched = False
        for part, template in zip(
            *make_even(parts, source.submobjects or [source]), strict=True
        ):
            if part in seen:
                continue
            seen.add(part)
            if _supports(part, "match_style"):
                part.match_style(template, family=False)
                matched = True
            if match(part.submobjects, template):
                matched = True
        return matched

    return match(submobjects, other)


# A Group is mutable: Group[Square] must not be writable through a Group[Mobject].
T = TypeVar("T", bound="Mobject[Any]", default="Mobject")


class Group(Mobject[T]):
    """A group of mobjects, moved, styled and animated together.

    A group holds any mobjects: paths, meshes, images, other groups. It has no
    geometry and no style of its own. Styling methods (``set_fill``,
    ``set_stroke``, ``set_opacity``, ``set_material``, ...) apply to the members
    that have that style, and raise only if none has it. Getters
    (``get_fill_color``, ...) prefer the first drawable member with that style,
    falling back to the first supporting member if none is drawable.

    Style the group after construction, e.g. ``Group(a, b).set_color(RED)``.
    Members added later are not affected. ``VGroup`` is an alias of ``Group``.

    ``Group(Square())`` accepts any mobject, including a circle added later.
    Use ``Group[Square]`` to constrain the members for type checking.

    Notes
    -----
    When adding the same mobject more than once, repetitions are ignored.
    Use :meth:`.Mobject.copy` to create a separate copy which can then
    be added to the group.

    Examples
    --------
    ::

        >>> from manim import Group, Square, Sphere, RED
        >>> group = Group(Square(), Sphere()).set_fill(RED)
        >>> group[1].fill_color.to_hex()
        '#FC6255'

    Members are added with :meth:`add`, ``+`` and ``+=``, and removed with
    :meth:`~.Mobject.remove`, ``-`` and ``-=``; ``+`` and ``-`` make a new group::

        >>> from manim import Triangle
        >>> group = Group()
        >>> triangle, square = Triangle(), Square()
        >>> group.add(triangle)
        Group(Triangle)
        >>> group + square
        Group(Triangle, Square)
        >>> group
        Group(Triangle)
        >>> group += square
        >>> group
        Group(Triangle, Square)
        >>> group - square
        Group(Triangle)

    .. manim:: ArcShapeIris
        :save_last_frame:

        class ArcShapeIris(Scene):
            def construct(self):
                colors = [DARK_BROWN, BLUE_E, BLUE_D, BLUE_A, TEAL_B, GREEN_B, YELLOW_E]
                radius = [1 + rad * 0.1 for rad in range(len(colors))]

                circles_group = Group()
                circles_group.add(
                    *[
                        Circle(radius=rad, stroke_width=10, color=col)
                        for rad, col in zip(radius, colors)
                    ]
                )
                self.add(circles_group)
    """

    def __init__(self, *mobjects: Mobject | Iterable[Mobject], **kwargs: Any) -> None:
        for key in kwargs:
            if key in {"color", "opacity", "material", "sort_by_depth", "cap_style"}:
                method = f"set_{key}"
            elif key.startswith(("fill", "stroke", "background_stroke")):
                method = "set_style"
            else:
                continue
            raise TypeError(
                f"A group has no style of its own. Instead of passing {key!r} "
                f"to {type(self).__name__}, call .{method}(...) after adding members."
            )
        super().__init__(**kwargs)
        # Do not infer the type of a mutable group from its initial contents.
        self.add(*cast("tuple[T | Sequence[T] | Iterator[T], ...]", mobjects))

    # Not Iterable[T]: another Group[T] is iterable but is added as *one*
    # member. Use add(*other) to add its members instead.
    def add(self, *mobjects: T | Sequence[T] | Iterator[T]) -> Self:
        """Add mobjects, or iterables of them (which are unpacked), as members.

        See :meth:`.Mobject.add`.

        Raises
        ------
        TypeError
            If a value is not a mobject (nor an iterable of them).

        Examples
        --------
        .. manim:: AddToGroup

            class AddToGroup(Scene):
                def construct(self):
                    circle_red = Circle(color=RED).shift(LEFT)
                    circle_green = Circle(color=GREEN)
                    circle_blue = Circle(color=BLUE).shift(RIGHT)
                    gr = Group(circle_red, circle_green)
                    gr2 = Group(circle_blue)
                    self.add(gr, gr2)
                    self.wait()
                    gr += gr2  # add a group to another
                    self.play(gr.animate.shift(DOWN))
                    gr -= gr2  # remove it
                    self.play(gr.animate.shift(LEFT), gr2.animate.shift(UP))
                    self.play((gr + gr2).animate.shift(RIGHT))
                    self.play((gr - circle_red).animate.shift(RIGHT))

        Iterables are unpacked, so indexing a group gives mobjects, never the
        iterables they came in:

        .. manim:: AddIterableToGroupExample
            :save_last_frame:

            class AddIterableToGroupExample(Scene):
                def construct(self):
                    group = Group(
                        Square(),
                        [Circle(), Triangle()],
                        Dot(),
                        (Dot() for _ in range(2)),
                    )
                    group.arrange()
                    self.add(group)
        """
        return super().add(
            *cast("list[T]", _flatten_members(mobjects, type(self).__name__))
        )

    def _align_empty_group(self, other: Mobject) -> None:
        # Copy as one object so references shared between members stay shared.
        duplicate = other.copy().fade(1)
        self.add(*cast("list[T]", duplicate.submobjects))

    def _become(self, mobject: Mobject, *, match_style: bool) -> None:
        if mobject.has_points():
            raise TypeError(
                "A group has no points. Match points on its members instead."
            )

    def __iter__(self) -> Iterator[T]:
        return iter(self.submobjects)

    def __len__(self) -> int:
        return len(self.submobjects)

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> Group[T]: ...
    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return self.get_group_class()(*self.submobjects[index])
        return self.submobjects[index]

    def __setitem__(self, index: int, value: T) -> None:
        self._assert_valid_submobjects([value])
        if value in self.submobjects and self.submobjects[index] is not value:
            raise ValueError("A group cannot contain the same member twice.")
        self.submobjects[index] = value

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(str(m) for m in self.submobjects)})"

    def __str__(self) -> str:
        count = len(self.submobjects)
        return f"{type(self).__name__} of {count} submobject{'' if count == 1 else 's'}"

    def __add__(self, mobject: T) -> Group[T]:
        return Group[T](*self.submobjects, mobject)

    def __iadd__(self, mobject: T) -> Self:
        return self.add(mobject)

    def __sub__(self, mobject: Mobject) -> Group[T]:
        copy = Group[T](*self.submobjects)
        copy.remove(mobject)
        return copy

    def __isub__(self, mobject: Mobject) -> Self:
        return self.remove(mobject)

    def split(self) -> list[T]:  # type: ignore[override]
        return self.submobjects.copy()

    def set_color(
        self,
        color: ParsableManimColor = PURE_YELLOW,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        if family:
            self._color_children(color)
        else:
            self._check_style("set_color", family)
        return self

    def get_color(self) -> ManimColor:
        return self._first_styled("get_color").get_color()

    @property
    def color(self) -> ManimColor:
        return self.get_color()

    @color.setter
    def color(self, value: ParsableManimColor) -> None:
        # An overridden set_color may itself assign to self.color.
        if self.submobjects:
            self._color_children(value)

    def point_from_proportion(self, alpha: float) -> Point3D:
        raise TypeError(
            "A group is not a path. Call point_from_proportion on a path member instead."
        )


def _flatten_members(items: Iterable[Any], group: str) -> list[Mobject]:
    """``items`` with iterables that are not mobjects unpacked one level.

    Raises
    ------
    TypeError
        For a value that is neither a mobject nor an iterable of them, naming
        where it was.
    """
    members: list[Mobject] = []
    for i, item in enumerate(items):
        if isinstance(item, Mobject):
            members.append(item)
        elif isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            for j, inner in enumerate(item):
                if not isinstance(inner, Mobject):
                    raise TypeError(
                        f"Only mobjects can be added to {group}, but the value "
                        f"{inner!r} (at index {j} of parameter {i}) is of type "
                        f"{type(inner).__name__}."
                    )
                members.append(inner)
        else:
            raise TypeError(
                f"Only mobjects can be added to {group}, but the value {item!r} "
                f"(at index 0 of parameter {i}) is of type {type(item).__name__}."
            )
    return members


class _AnimationBuilder:
    def __init__(self, mobject: Mobject) -> None:
        self.mobject = mobject
        self.mobject.generate_target()

        self.overridden_animation: Animation | None = None
        self.is_chaining = False
        self.methods: list[MethodWithArgs] = []

        # Whether animation args can be passed
        self.cannot_pass_args = False
        self.anim_args: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Self:
        if self.cannot_pass_args:
            raise ValueError(
                "Animation arguments must be passed before accessing methods and can only be passed once",
            )

        self.anim_args = kwargs
        self.cannot_pass_args = True

        return self

    def __getattr__(self, method_name: str) -> Callable[..., _AnimationBuilder]:
        method = getattr(self.mobject.target, method_name)
        has_overridden_animation = hasattr(method, "_override_animate")

        if (self.is_chaining and has_overridden_animation) or self.overridden_animation:
            raise NotImplementedError(
                "Method chaining is currently not supported for overridden animations",
            )

        def update_target(*method_args: Any, **method_kwargs: Any) -> _AnimationBuilder:
            if has_overridden_animation:
                self.overridden_animation = method._override_animate(
                    self.mobject,
                    *method_args,
                    anim_args=self.anim_args,
                    **method_kwargs,
                )
            else:
                self.methods.append(MethodWithArgs(method, method_args, method_kwargs))
                method(*method_args, **method_kwargs)
            return self

        self.is_chaining = True
        self.cannot_pass_args = True

        return update_target

    def build(self) -> Animation:
        # local import to avoid import cycle
        from ..animation.transform import _MethodAnimation

        anim = self.overridden_animation or _MethodAnimation(self.mobject, self.methods)

        for attr, value in self.anim_args.items():
            setattr(anim, attr, value)

        return anim


class _UpdaterBuilder:
    """Syntactic sugar for adding updaters to mobjects."""

    def __init__(self, mobject: Mobject):
        self._mobject = mobject

    def __getattr__(self, name: str, /) -> Callable[..., _UpdaterBuilder]:
        # just return a function that will add the updater
        def add_updater(*method_args: Any, **method_kwargs: Any) -> _UpdaterBuilder:
            self._mobject.add_updater(
                lambda m: getattr(m, name)(*method_args, **method_kwargs),
                call_updater=True,
            )
            return self

        return add_updater


def override_animate(
    method: types.MethodType,
) -> Callable[[types.MethodType], types.MethodType]:
    r"""Decorator for overriding method animations.

    This allows to specify a method (returning an :class:`~.Animation`)
    which is called when the decorated method is used with the ``.animate`` syntax
    for animating the application of a method.

    .. seealso::

        :attr:`~.Mobject.animate`

    .. note::

        Overridden methods cannot be combined with normal or other overridden
        methods using method chaining with the ``.animate`` syntax.


    Examples
    --------

    .. manim:: AnimationOverrideExample

        class CircleWithContent(VGroup):
            def __init__(self, content):
                super().__init__()
                self.circle = Circle()
                self.content = content
                self.add(self.circle, content)
                content.move_to(self.circle.get_center())

            def clear_content(self):
                self.remove(self.content)
                self.content = None

            @override_animate(clear_content)
            def _clear_content_animation(self, anim_args=None):
                if anim_args is None:
                    anim_args = {}
                anim = Uncreate(self.content, **anim_args)
                self.clear_content()
                return anim

        class AnimationOverrideExample(Scene):
            def construct(self):
                t = Text("hello!")
                my_mobject = CircleWithContent(t)
                self.play(Create(my_mobject))
                self.play(my_mobject.animate.clear_content())
                self.wait()

    """
    temp_method = cast(_AnimationBuilder, method)

    def decorator(animation_method: types.MethodType) -> types.MethodType:
        # error: "Callable[..., Animation]" has no attribute "_override_animate"  [attr-defined]
        temp_method._override_animate = animation_method  # type: ignore[attr-defined]
        return animation_method

    return decorator
