"""Run play and wait calls frame by frame and report each step to listeners."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from manim._run.frames import frame_count, playable_run_time
from manim.animation.animation import Wait, prepare_animation
from manim.animation.composition import AnimationGroup
from manim.renderer.protocol import PixelFrame
from manim.scene.audio_mixer import _Sound
from manim.utils.parameter_parsing import flatten_iterable_parameters
from manim.utils.rate_functions import smooth

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from PIL.Image import Image

    from manim._run.cache import _SegmentCache
    from manim._run.mode import _RunMode
    from manim._run.selection import _OutputSelection
    from manim.animation.animation import Animation
    from manim.manager import Manager
    from manim.mobject.mobject import Mobject, _AnimationBuilder
    from manim.renderer.protocol import Frame
    from manim.scene.scene import Scene
    from manim.typing import RGBAPixelArray

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _Play:
    """A play or wait call, as its frames start."""

    index: int
    """0 for the first play or wait call of the scene, 1 for the next, and so on."""
    first_frame: int
    """The index of the play's first frame in the scene's frame sequence."""
    run_time: float
    """The requested run time in seconds."""
    animation: Animation
    rate_func: Callable[[float], float]
    """Turns the relative time of the play into the progress of the animation."""
    frozen: bool
    """Whether the play is a frozen wait: one frame shown for its whole duration."""
    in_output: bool
    """Whether the play is part of the rendered output."""
    cache_key: str | None = None
    """The key of the play's partial movie file, if the play is in the output."""
    cached: bool = False
    """Whether the play's partial movie file is cached, so its frames are reused."""

    @property
    def drawn(self) -> bool:
        """Whether the play's frames are drawn: it is in the output and not
        cached. Decided before the listeners hear of the play.
        """
        return self.in_output and not self.cached

    @property
    def stop_condition(self) -> Callable[[], bool] | None:
        """If the play is a wait with a stop condition: the condition that ends it."""
        if isinstance(self.animation, Wait):
            return self.animation.stop_condition
        return None


@dataclass(frozen=True, slots=True)
class _Section:
    name: str
    type: str
    skip_animations: bool


@dataclass(frozen=True, slots=True)
class _Caption:
    content: str
    start: float
    end: float


class _Frame:
    """One frame of a play, drawn only when a listener asks for its image.

    All listeners of a frame share one drawing.
    """

    __slots__ = ("_drawn", "_loop", "index", "offset", "play", "repeat")

    def __init__(
        self, loop: _RunLoop, play: _Play, index: int, repeat: int, offset: float
    ) -> None:
        self._loop = loop
        self.play = play
        self.index = index
        """The index of the frame in the scene's frame sequence."""
        self.repeat = repeat
        """How many frames show this image: more than 1 only for a frozen wait."""
        self.offset = offset
        """The time of the frame in seconds, measured from the start of the play."""
        self._drawn: Frame | None = None

    def drawn(self) -> Frame:
        """The frame as the renderer drew it, drawing it the first time.

        A preview shows it without reading its pixels back.
        """
        if self._drawn is None:
            self._drawn = self._loop.drawer.draw(self)
        return self._drawn

    def pixels(self) -> RGBAPixelArray:
        """Return the frame as an RGBA pixel array, drawing it if needed."""
        return self.drawn().pixels()

    def image(self) -> Image:
        """Return the frame as a PIL image, drawing it if needed."""
        from PIL import Image

        return Image.fromarray(self.pixels())


class _RunListener:
    """Something that reacts to what happens during a run.

    Listeners must not change the scene's mobjects, call back into the loop,
    or decide anything for other listeners: what a play is, including whether it
    is drawn, is decided before they hear of it (see :class:`_Play`). Every
    method does nothing unless overridden.
    """

    def play_started(self, play: _Play) -> None:
        """A play's animation is prepared but has not begun yet."""

    def frame(self, frame: _Frame) -> None:
        """The scene shows the state of ``frame``; time is at the frame's start."""

    def play_finished(self, play: _Play) -> None:
        """The play's animation has finished and was cleaned up."""

    def play_failed(self, play: _Play) -> None:
        """The play raised an exception after it started; it does not finish."""

    def marker(self, marker: _Section | _Caption | _Sound) -> None:
        """A section, caption, or sound call was made."""

    def run_finished(self, ended_early: bool) -> None:
        """``construct()`` and ``tear_down()`` have returned."""


class _Drawer:
    """Draws the frames of a run for its listeners.

    Like :class:`_RunListener`, a base class: :meth:`end_play` does nothing
    unless overridden.
    """

    def draw(self, frame: _Frame) -> Frame:
        """Draw ``frame``."""
        raise NotImplementedError

    def end_play(self, play: _Play) -> None:
        """The play's frames are drawn."""


class _TargetDrawer(_Drawer):
    """Draw frames with the scene's renderer, as a render does."""

    def __init__(self, manager: Manager[Scene]) -> None:
        self._manager = manager

    def draw(self, frame: _Frame) -> Frame:
        return self._manager.renderer.render(*self._manager._frame())


class _SceneImageDrawer(_Drawer):
    """Draw frames with the image renderer, as :meth:`.Scene.get_image` does.

    Used during evaluation, which uses no drawing resources of the scene's
    renderer: only the pixels of requested frames are drawn.
    """

    def __init__(self, manager: Manager[Scene]) -> None:
        self._manager = manager

    def draw(self, frame: _Frame) -> Frame:
        manager = self._manager
        return PixelFrame(manager._image())


class _RunLoop:
    """Run play and wait calls frame by frame.

    Every play steps through all of its frames, also when it is left out of the
    output or reused from the cache: the scene always reaches the same state as
    in a full render. Whether a frame is drawn is up to the listeners.
    """

    def __init__(
        self,
        manager: Manager[Scene],
        *,
        listeners: Sequence[_RunListener],
        selection: _OutputSelection,
        drawer: _Drawer,
        mode: _RunMode,
        cache: _SegmentCache | None = None,
    ) -> None:
        from manim._run.record import _RunRecord

        self.manager = manager
        self.record = _RunRecord(manager, mode.timeline_mode)
        """The record of this run's calls, from which a timeline is exported. It
        listens first, so the other listeners see a play after it is recorded."""
        self.listeners = (self.record, *listeners)
        self.selection = selection
        self.drawer = drawer
        self.cache = cache
        """Where the partial movie files of earlier renders are, if the run
        reuses them."""
        self.mode = mode
        """What the run produces: a render or an evaluation."""
        self._playing = False

    def play(
        self, animation: Animation, *, rate_func: Callable[[float], float] = smooth
    ) -> None:
        if self._playing:
            raise RuntimeError(
                "play() and wait() cannot be called during another play or wait "
                "call, for example from an updater."
            )
        self._playing = True
        try:
            self._run(self._prepare(animation, rate_func))
        finally:
            self._playing = False

    def _prepare(
        self, animation: Animation, rate_func: Callable[[float], float]
    ) -> _Play:
        """Decide everything about a play before it starts."""
        manager = self.manager
        scene = manager.scene
        index = manager.num_plays
        in_output = self.selection.start_play(index)
        run_time = playable_run_time(
            animation.run_time, scene, "play", "total run_time"
        )
        frozen = _is_frozen(animation, scene)
        if isinstance(animation, Wait) and not frozen:
            scene.update_mobjects(dt=0)  # Any problems with this?
        play = _Play(
            index=index,
            first_frame=manager._execution.frame,
            run_time=run_time,
            animation=animation,
            rate_func=rate_func,
            frozen=frozen,
            in_output=in_output,
        )
        return play if self.cache is None else self.cache.look_up(play)

    def _run(self, play: _Play) -> None:
        """Run a play and report it to the listeners."""
        manager = self.manager
        # For code outside the loop that asks whether the current play draws;
        # listeners read play.drawn.
        manager.skip_animations = not play.drawn
        started: list[_RunListener] = []
        try:
            for listener in self.listeners:
                started.append(listener)
                listener.play_started(play)
            play.animation.begin()
            try:
                self._step(play)
            finally:
                self.drawer.end_play(play)
        except BaseException:
            # Let every listener that saw the play start drop its state for it,
            # so that a caller that handles the error can play on.
            for listener in started:
                listener.play_failed(play)
            raise
        for listener in self.listeners:
            listener.play_finished(play)
        manager.num_plays += 1

    def _step(self, play: _Play) -> None:
        """Show the frames of a play, and finish its animation.

        Every animation is interpolated to ``rate_func(0)`` first and to ``rate_func(1)``
        last, whichever of the frames in between are left out.
        """
        scene = self.manager.scene
        state = self.manager._execution
        rate = self.manager.session_spec.frame_rate
        count = frame_count(play.run_time, rate)
        if play.frozen:
            play.animation.interpolate(play.rate_func(0.0))
            self._frame(play, state.frame, count, 0.0)
            state.frame += count
            play.animation.interpolate(play.rate_func(1.0))
            play.animation.finish()
            return
        # If only the end state matters, go to the last frame in one step, at the
        # same scene time as when stepping through every frame.
        first = count - 1 if self._unobserved(play, scene) else 0
        if first > 0:
            play.animation.interpolate(play.rate_func(0.0))
        state.frame += first
        last_offset = 0.0
        for index in range(first, count):
            offset = index / rate
            self._update(play, offset, offset - last_offset)
            last_offset = offset
            self._frame(play, state.frame, 1, offset)
            # Stop conditions, finish() and cleanup see the end of the frame.
            state.frame += 1
            if play.stop_condition is not None and play.stop_condition():
                break
        play.animation.interpolate(play.rate_func(1.0))
        play.animation.finish()
        scene.update_mobjects(0)

    def _update(self, play: _Play, offset: float, dt: float) -> None:
        """Bring the scene to the time ``offset`` of a play, ``dt`` seconds after the
        last update.
        """
        scene = self.manager.scene
        play.animation.interpolate(play.rate_func(offset / play.run_time))
        scene.update_mobjects(dt)
        scene.update_self(dt)

    def _unobserved(self, play: _Play, scene: Scene) -> bool:
        """Whether nothing can see the frames between a play's start and end.

        True when the frames are not drawn (the play is left out of the output
        or reused from the cache) and no code runs per frame: no updaters, no
        stop condition. The play then only needs its last frame.
        """
        if play.drawn or play.stop_condition is not None:
            return False
        if scene.updaters or scene.always_update_mobjects:
            return False
        roots = [*scene.mobjects, *play.animation.get_mobjects()]
        return not any(
            mobject.get_updaters() for root in roots for mobject in root.get_family()
        )

    def _frame(self, play: _Play, index: int, repeat: int, offset: float) -> None:
        frame = _Frame(self, play, index, repeat, offset)
        for listener in self.listeners:
            listener.frame(frame)

    def finish(self, *, ended_early: bool) -> None:
        """Tell the listeners that the run has finished."""
        for listener in self.listeners:
            listener.run_finished(ended_early)

    def marker(self, marker: _Section | _Caption | _Sound) -> None:
        if isinstance(marker, _Section):
            self.selection.start_section(marker.skip_animations)
        for listener in self.listeners:
            listener.marker(marker)


def _single_animation(
    args: tuple[Animation | Mobject | _AnimationBuilder, ...], options: dict[str, Any]
) -> Animation:
    """The one animation that ``Scene.play(*args, **options)`` plays.

    The ``options`` are set on each of the animations in ``args``. Several animations
    are put into an :class:`.AnimationGroup`.
    """
    animations = []
    # Allow passing a generator to Scene.play instead of comma separated arguments
    for arg in flatten_iterable_parameters(args):
        try:
            animations.append(prepare_animation(arg))  # type: ignore[arg-type]
        except TypeError as e:
            if inspect.ismethod(arg):
                raise TypeError(
                    "Passing Mobject methods to Scene.play is no longer"
                    " supported. Use Mobject.animate instead.",
                ) from e
            else:
                raise TypeError(
                    f"Unexpected argument {arg} passed to Scene.play().",
                ) from e
    if not animations:
        raise ValueError("Called Scene.play with no animations")

    for animation in animations:
        for name, value in options.items():
            setattr(animation, name, value)

    return animations[0] if len(animations) == 1 else AnimationGroup(*animations)


def _is_frozen(animation: Animation, scene: Scene) -> bool:
    """Whether a play of ``animation`` is a wait that shows a single frame."""
    if not isinstance(animation, Wait):
        return False
    if animation.frozen_frame is not None:
        return animation.frozen_frame
    return animation.stop_condition is None and not scene.has_time_based_updaters()
