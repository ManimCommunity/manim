"""Orchestration for rendering a scene."""

from __future__ import annotations

import enum
import math
import threading
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from PIL import Image as PILImage

from manim._config import config, logger
from manim._config.logger_utils import set_file_logger
from manim._run.cache import _SegmentCache
from manim._run.listeners import _Encoder, _FrameRequests, _Preview, _Progress
from manim._run.loop import (
    _Caption,
    _RunListener,
    _RunLoop,
    _SceneImageDrawer,
    _Section,
    _Sound,
    _TargetDrawer,
)
from manim._run.mode import _EvaluationRun, _RunMode
from manim._run.selection import _OutputSelection
from manim._run.state import _ExecutionState
from manim.renderer.backends import draw_image
from manim.renderer.frame import FrameBuilder
from manim.renderer.protocol import Preview, PreviewRenderer
from manim.scene.scene_file_writer import SceneFileWriter
from manim.scene.section import DefaultSectionType
from manim.utils.exceptions import EndSceneEarlyException, RerunSceneException
from manim.utils.file_ops import open_media_file
from manim.utils.rate_functions import smooth

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from logging import FileHandler
    from logging.handlers import MemoryHandler
    from types import TracebackType

    from PIL.Image import Image

    from manim._config.output import OutputSpec
    from manim._config.render_session import RenderSessionSpec
    from manim.animation.animation import Animation
    from manim.camera import Camera
    from manim.mobject.mobject import Mobject, _AnimationBuilder
    from manim.renderer.protocol import RenderConfig, Renderer
    from manim.renderer.snapshot import RNode
    from manim.scene.scene import Scene
    from manim.timeline import Timeline
    from manim.typing import RGBAPixelArray

__all__ = ["Manager", "RenderedFrame"]

#: The mode of renders; it keeps no state, so all runs share it.
_RENDER = _RunMode()

SceneT = TypeVar("SceneT", bound="Scene")


class _State(enum.Enum):
    """Where a :class:`Manager` is in its life.

    ``OPEN`` -> ``RENDERED`` (by :meth:`Manager.render`) or ``EVALUATED`` (by
    :meth:`Manager.evaluate`) -> ``CLOSING`` -> ``CLOSED``; a Manager can be
    closed from ``OPEN`` too. If closing fails, the Manager is ``CLOSE_FAILED``:
    it refuses everything but another close().
    """

    OPEN = "open"
    RENDERED = "rendered"
    EVALUATED = "evaluated"
    CLOSING = "closing"
    CLOSED = "closed"
    CLOSE_FAILED = "close failed"

    @property
    def has_run(self) -> bool:
        """Whether the scene was rendered or evaluated; it runs only once."""
        return self in (_State.RENDERED, _State.EVALUATED)

    @property
    def usable(self) -> bool:
        """Whether the Manager can play, give out its writer or enter a block."""
        return self is _State.OPEN or self.has_run


@dataclass(frozen=True, eq=False)
class RenderedFrame:
    """A frame drawn during :meth:`.Manager.evaluate`.

    Parameters
    ----------
    image
        The frame as a PIL image in RGBA format.
    requested_time
        The requested time in seconds.
    time
        The start time of the frame in seconds.
    frame_index
        The position of the frame in the scene's frame sequence, counting from
        zero.
    """

    image: Image
    requested_time: float
    time: float
    frame_index: int


class Manager(Generic[SceneT]):
    """Run a scene's rendering steps and clean up its resources.

    Each manager works with one :class:`~manim.scene.scene.Scene`. It calls the
    scene's setup, construct, and tear-down hooks, runs animation playback, and
    uses the renderer for drawing. A file writer handles sections, subcaptions,
    and audio. Calling :meth:`~manim.scene.scene.Scene.render` creates a manager
    if needed and stores it in ``scene.manager``.

    Parameters
    ----------
    scene
        The scene to render. Reuse ``scene.manager`` if a manager is already
        attached.

    Attributes
    ----------
    scene
        The managed scene.

    Notes
    -----
    Output settings are saved during scene construction. During rendering, the
    manager creates the file writer when first requested and makes it available
    before :meth:`~manim.scene.scene.Scene.setup` runs. :meth:`evaluate` runs the
    scene without producing media, and draws only the frames it is asked for.

    Both backends use the same animation clock and sampling rules. Every play
    steps through all of its frames, also when it is skipped or reused from the
    cache, so the scene always reaches the same state as in a full render.

    Rendering normally closes the renderer before returning. Use a
    ``with manager:`` block to keep its resources available after a successful
    render, for example to read the last-rendered frame. The block closes them
    when it ends.

    Examples
    --------
    A scene normally creates its manager when :meth:`~manim.scene.scene.Scene.render`
    is called. It can also be attached explicitly::

        scene = Scene()
        manager = scene.manager or Manager(scene)
        manager.render()
    """

    def __init__(self, scene: SceneT) -> None:
        if scene.manager is not None:
            raise ValueError("A manager is already attached to this scene.")
        self.scene = scene
        self._execution = _ExecutionState(
            frame_rate=scene.session_spec.frame_rate,
            skip_animations=scene.skip_animations,
        )
        self._file_writer: SceneFileWriter | None = None
        self._creating_file_writer = False
        self._log_handler: FileHandler | None = None
        # Messages logged before the log file is opened, see Scene.__init__.
        self._log_buffer: MemoryHandler | None = scene._log_buffer
        scene._log_buffer = None
        # The first handler starts a new log file; later ones append to it, so
        # a play() after render() in a ``with manager:`` block keeps the log.
        self._log_started = False
        self._state = _State.OPEN
        self._scope_depth = 0
        # The loop of the current run, created by render(), evaluate() or a play
        # outside them (which renders); markers made before it are kept for it.
        self._run_loop: _RunLoop | None = None
        self._early_markers: list[_Section | _Caption | _Sound] = []
        self._timeline: Timeline | None = None
        self.capture_timeline = False
        """Whether :meth:`render` captures a timeline when it is not told.

        Set it to capture the timeline of a render started elsewhere, for example
        by :meth:`.Scene.render`, which a scene can override without passing
        ``capture_timeline`` on; the command line's ``--timeline-output`` does.
        """
        self._frame_builder: FrameBuilder | None = None
        # The renderer of images apart from the frames of a run (get_image,
        # evaluation), kept while a scope is open: see _image.
        self._image_renderer: Renderer | None = None
        self._image_thread: int | None = None
        scene.manager = self

    def _ensure_usable(self) -> None:
        if not self._state.usable:
            raise RuntimeError(
                f"The Manager cannot be used: it is {self._state.value}."
            )

    def __enter__(self) -> Manager[SceneT]:
        self._ensure_usable()
        self._scope_depth += 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._scope_depth -= 1
        # An enclosing block may handle the error and keep using the Manager.
        if self._scope_depth > 0:
            return
        if exc is not None:
            self._cleanup_after_failure()
        else:
            self.close()

    def _open_log_handler(self) -> None:
        if not self._mode.writes_log or self._log_handler is not None:
            return
        path = self.scene._log_file_path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Stop buffering first, so that the file's opening message is not
            # buffered and written twice.
            buffer = self._log_buffer
            if buffer is not None:
                logger.removeHandler(buffer)
            self._log_handler = set_file_logger(
                path, mode="a" if self._log_started else "w"
            )
            self._log_started = True
            if buffer is not None:
                buffer.setTarget(self._log_handler)
                self._drop_log_buffer()

    def _drop_log_buffer(self) -> None:
        """Stop buffering messages; write those buffered to the log file, if open."""
        buffer, self._log_buffer = self._log_buffer, None
        if buffer is not None:
            logger.removeHandler(buffer)
            buffer.close()  # flushes to its target, if any

    def _close_log_handler(self) -> None:
        self._drop_log_buffer()
        handler = self._log_handler
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
            self._log_handler = None

    def close(self) -> None:
        """Stop encoding jobs, close the renderer, and close the scene's log file.

        This discards any unfinished segment and waits for queued encoding jobs.
        It removes the log handler created by this manager, leaving other handlers
        in place. Rendering calls this automatically, or at the end of an enclosing
        ``with manager:`` block after a successful render.
        """
        self._close()

    def _close(self, failure_message: str | None = None) -> None:
        """Close as :meth:`close` does; log cleanup failures as ``failure_message``
        instead of raising the first one, if given.

        A failed close leaves the Manager ``CLOSE_FAILED``; it can be retried.
        """
        if self._state in (_State.CLOSING, _State.CLOSED):
            return
        self._state = _State.CLOSING
        # Attempt every cleanup even on KeyboardInterrupt/SystemExit, then reraise.
        failures: list[BaseException] = []

        def cleanup(callback: Callable[[], Any]) -> None:
            try:
                callback()
            except BaseException as error:
                failures.append(error)

        def report(start: int) -> None:
            # The first failure is raised instead, unless a render failure is.
            for index, failure in enumerate(failures[start:], start):
                if failure_message is not None:
                    logger.error(failure_message, exc_info=failure)
                elif index > 0:
                    logger.error("Additional Manager cleanup failure", exc_info=failure)

        if self._file_writer is not None:
            cleanup(self._file_writer.abort_encode_jobs)
        cleanup(self.renderer.close)
        cleanup(self._close_image_renderer)
        # Report these while the log file is still open; a failure to close it
        # can only go to the remaining handlers.
        report(0)
        reported = len(failures)
        cleanup(self._close_log_handler)
        report(reported)
        self._state = _State.CLOSE_FAILED if failures else _State.CLOSED
        if failures and failure_message is None:
            raise failures[0]

    def _cleanup_after_failure(self) -> None:
        # A rendering exception is already propagating; cleanup must not replace it.
        self._close("Failed to clean up resources after a render failure")

    @property
    def renderer(self) -> Renderer:
        """The renderer selected when the scene was created."""
        return self.scene.renderer

    @property
    def preview(self) -> Preview | None:
        """The handle of the scene's preview window, or ``None`` if the scene has
        no live preview.

        Raises
        ------
        RuntimeError
            If the session asks for a live preview and the renderer has none.
        TypeError
            If the renderer's ``preview`` is not a :class:`.Preview` handle.
        """
        if not self.session_spec.presentation.live_preview:
            return None
        renderer = self.renderer
        preview = renderer.preview if isinstance(renderer, PreviewRenderer) else None
        if preview is None:
            raise RuntimeError(
                f"{type(renderer).__name__} promised a live preview but has none."
            )
        if not isinstance(preview, Preview):
            raise TypeError(
                f"{type(renderer).__name__}.preview is {preview!r}, not a Preview "
                "handle (see manim.renderer.protocol.PreviewRenderer)."
            )
        return preview

    @property
    def camera(self) -> Camera:
        """The scene's camera."""
        return self.scene.camera

    @property
    def file_writer(self) -> SceneFileWriter:
        """The scene's file writer, created on first access.

        The writer uses ``scene.file_writer_settings``. :meth:`render` creates it
        before calling :meth:`setup`. Getting it starts the output: section,
        caption, and sound calls made before go to it, and the scene can no
        longer be evaluated. It is read-only. Accessing this property during
        :meth:`evaluate` raises ``RuntimeError``.
        """
        return self._ensure_file_writer()

    def _ensure_file_writer(self) -> SceneFileWriter:
        """Return the scene's file writer, creating it if there is none yet."""
        self._mode.check("Media output")
        if self._file_writer is None:
            if not self._state.usable:
                raise RuntimeError(
                    "Cannot create output resources on a closed Manager."
                )
            if self._creating_file_writer:
                raise RuntimeError("Recursive file writer creation is not supported.")
            self._creating_file_writer = True
            try:
                self._file_writer = SceneFileWriter(self.scene.file_writer_settings)
            finally:
                self._creating_file_writer = False
            self._start_output()
        return self._file_writer

    def _start_output(self) -> None:
        """Start producing output: run the scene's plays with the render loop.

        Called once, when the file writer is created (by render(), a play outside
        a run, or the file_writer property). The section, caption and sound calls
        made so far go to the render loop, and so to the writer; the scene can no
        longer be evaluated.
        """
        if self._run_loop is None:
            self._use_loop(self._render_loop())

    @property
    def output_spec(self) -> OutputSpec:
        """The output format and options saved for this scene."""
        return self.session_spec.output

    @property
    def session_spec(self) -> RenderSessionSpec:
        """The scene's saved output, preview, and execution settings."""
        return self.scene.session_spec

    @property
    def time(self) -> float:
        """The elapsed animation time in seconds."""
        return self._execution.time

    @time.setter
    def time(self, value: float) -> None:
        self._execution.time = value

    @property
    def num_plays(self) -> int:
        """The number of completed play or wait calls."""
        return self._execution.num_plays

    @num_plays.setter
    def num_plays(self, value: int) -> None:
        self._execution.num_plays = value

    @property
    def animations_hashes(self) -> list[str | None]:
        """The cache key of each play so far; ``None`` for plays left out of the
        output.
        """
        return self._execution.animations_hashes

    @property
    def skip_animations(self) -> bool:
        """Whether the current play draws no frames.

        This is the case for a play that is left out of the output or reused
        from the cache. The play still steps through all of its frames.
        """
        return self._execution.skip_animations

    @skip_animations.setter
    def skip_animations(self, value: bool) -> None:
        self._execution.skip_animations = value

    @property
    def _skips_all_plays(self) -> bool:
        """Whether every play is left out of the output, as for
        ``Scene(skip_animations=True)``.
        """
        return self.scene.skip_animations

    def _validate_execution(self) -> None:
        self._ensure_usable()
        if not self.renderer.state.accepts_work:
            raise RuntimeError(
                f"Cannot execute a renderer that is {self.renderer.state.value}."
            )
        if float(config.frame_rate) != self.session_spec.frame_rate:
            raise ValueError(
                "frame_rate changed after Scene construction. Construct a new Scene "
                "under the desired configuration before executing it."
            )

    def render(
        self, preview: bool = False, *, capture_timeline: bool | None = None
    ) -> bool:
        """Run the complete render lifecycle for the managed scene.

        The lifecycle invokes :meth:`setup`, :meth:`construct`,
        :meth:`tear_down`, and :meth:`post_construct`, in that order. Reaching a
        configured animation boundary ends construction normally. After a
        successful render, the renderer closes before this method returns, or
        when an enclosing ``with manager:`` block ends.

        If setup, animation, output finalization, or opening the preview fails,
        the manager stops encoding jobs and closes the renderer before raising
        the original exception. This cleanup also applies to errors in
        :meth:`tear_down`.

        A manager renders its scene once; calling this method again raises
        ``RuntimeError``.

        Parameters
        ----------
        preview
            Whether the rendered media should be opened after rendering.
        capture_timeline
            Whether to record the scene's play, wait, section, caption, and sound
            calls. After a successful render, the result is available as
            :attr:`timeline`. If not given, :attr:`capture_timeline` decides.

        Returns
        -------
        bool
            ``True`` when an interactive rerun was requested; otherwise
            ``False``. This matches the return value of
            :meth:`~manim.scene.scene.Scene.render`.
        """
        self._check_run("Rendering")
        presentation = self.session_spec.presentation
        open_after_render = preview or presentation.open_after_render
        if open_after_render and not self.output_spec.enabled:
            raise ValueError("Previewing after render requires a media artifact.")

        self._state = _State.RENDERED
        try:
            self._timeline = None
            self._open_log_handler()
            # The window is open before setup(), so that an interactive_embed()
            # without a play finds it.
            window = self.preview
            if window is not None:
                window.show()
            # User setup() code can use the writer.
            self._ensure_file_writer()
            rerun = False
            try:
                if capture_timeline is None:
                    capture_timeline = self.capture_timeline
                self._run(self._loop, capture_timeline)
            except RerunSceneException:
                # The caller will create a fresh Scene for the rerun.
                # Report any encoder errors before allowing that restart.
                self.file_writer.abort_encode_jobs(reraise_encoder_failures=True)
                rerun = True
            if not rerun:
                self.post_construct()
                if open_after_render or presentation.show_in_file_browser:
                    open_media_file(
                        self.file_writer,
                        preview=open_after_render,
                        show_in_file_browser=presentation.show_in_file_browser,
                    )
        except BaseException:
            # An encoder waiting for more frames can prevent Python from exiting.
            # Stop it while preserving the original rendering error.
            self._cleanup_after_failure()
            raise
        # Outside the try: a failure to close is not a render failure, so it is
        # not cleaned up as one (which would close everything a second time).
        self._finish_resource_scope()
        return rerun

    @property
    def timeline(self) -> Timeline:
        """The timeline recorded by a successful call to :meth:`evaluate` or
        :meth:`render` with ``capture_timeline=True``.

        Raises ``RuntimeError`` if no timeline has been recorded.
        """
        if self._timeline is None:
            raise RuntimeError("No completed timeline capture is available.")
        return self._timeline

    def evaluate(
        self,
        *,
        capture_timeline: bool = False,
        frame_times: Iterable[float] = (),
        on_frame: Callable[[RenderedFrame], object] | None = None,
    ) -> None:
        """Run the scene's animations without producing media.

        Calls ``setup()``, ``construct()`` and ``tear_down()``, using the same
        animation steps and clock as rendering. Movie caches, animation ranges,
        and skip flags are ignored, so every play runs. Only the frames requested
        with ``frame_times`` are drawn. Section, subcaption, and sound calls have
        no effect, but ``add_sound()`` still checks its file, as in a render.

        Parameters
        ----------
        capture_timeline
            Whether to record the scene's play, wait, section, caption, and sound
            calls. After a successful evaluation, the result is available as
            :attr:`timeline`.
        frame_times
            Times in seconds at which to draw the frame that a render would show.
            Each frame is drawn when evaluation reaches it and passed to
            ``on_frame``. Times at or after the end of the scene are ignored.
        on_frame
            Called with a :class:`RenderedFrame` for each time in
            ``frame_times``, in increasing order of time. It runs inside the
            scene's ``play()`` or ``wait()`` call, so an exception it raises ends
            the evaluation.

        Notes
        -----
        The scene must be unused: it must not have played animations or rendered
        yet. Each scene can be evaluated once. Keep the frame-rate configuration
        used to construct it.

        Afterward, inspect ``scene.time`` and the scene's mobjects, or call
        ``scene.get_image()`` to draw the resulting state; it can also be called
        during evaluation. The file writer, nested renders, and interactive
        preview raise an error during evaluation.

        The manager closes on success, or at the end of an enclosing
        ``with manager:`` block. If evaluation fails, the manager cleans up and
        raises the original exception.

        See :doc:`/guides/evaluation` for examples.
        """
        self._check_run("Evaluation")
        # Every play runs from the start of the scene. Section, caption, and
        # sound calls made before, for example in the scene's constructor, do
        # not count: they have no effect on an evaluation.
        if self.num_plays or self._run_loop is not None:
            raise RuntimeError(
                "Evaluation requires an unused Scene: one that has not played or "
                "produced output yet."
            )
        # Checked before the Manager is used up, so that a call can be corrected.
        times = [float(time) for time in frame_times]
        if any(not math.isfinite(time) or time < 0 for time in times):
            raise ValueError("Frame times must be finite and not negative.")
        if times and on_frame is None:
            raise ValueError("Pass on_frame to receive the frames of frame_times.")
        self._state = _State.EVALUATED
        listeners: list[_RunListener] = [_Progress(self)]
        if on_frame is not None:
            listeners.append(_FrameRequests(self, times, on_frame))
        loop = _RunLoop(
            self,
            listeners=listeners,
            selection=_OutputSelection.everything(self),
            drawer=_SceneImageDrawer(self),
            mode=_EvaluationRun(),
        )
        try:
            # One image renderer draws every requested frame.
            self._scope_depth += 1
            try:
                self._run(loop, capture_timeline)
            finally:
                self._scope_depth -= 1
        except BaseException:
            self._cleanup_after_failure()
            raise
        # As in render(): a failure to close is not an evaluation failure.
        self._finish_resource_scope()

    def _check_run(self, what: str) -> None:
        """Check that the scene can be rendered or evaluated, as ``what``.

        A Manager runs its scene once, by render() or evaluate(), so this also
        rejects a run from inside another.
        """
        # An evaluated scene says so, also for a run from inside the evaluation.
        self._mode.check(what)
        self._validate_execution()
        if self._state.has_run:
            raise RuntimeError(
                "A Manager renders or evaluates its scene only once. Construct a "
                "new Scene to run it again."
            )

    def _run(self, loop: _RunLoop, capture: bool) -> None:
        """Run setup(), construct() and tear_down(), with ``loop`` running and
        recording the scene's plays; with ``capture``, export the loop's record
        as :attr:`timeline`.

        The markers made before the run go to the loop first; they are recorded
        without a source location.
        """
        if self._run_loop is not loop:
            self._use_loop(loop)
        record = loop.record
        record.start(capture)
        self.setup()
        ended_early = False
        try:
            self.construct()
        except EndSceneEarlyException:
            # Only a construction boundary is a normal early scene end.
            ended_early = True
        self.tear_down()
        loop.finish(ended_early=ended_early)
        if capture:
            self._timeline = record.timeline()

    @property
    def _mode(self) -> _RunMode:
        """What the scene's run produces: a render, unless it is evaluated.

        Before a run, the mode is a render: a play outside render() and
        evaluate() produces output as a render does.
        """
        return _RENDER if self._run_loop is None else self._run_loop.mode

    def _finish_resource_scope(self) -> None:
        if self._scope_depth == 0:
            self.close()
        else:
            self._close_log_handler()

    def get_image(self) -> Image:
        """Draw a fresh scene image; see :meth:`.Scene.get_image` for snapshot behavior."""
        return PILImage.fromarray(self._image())

    def _image(self) -> RGBAPixelArray:
        """The pixels of the scene's current state, drawn apart from the frames of
        a run: by a second renderer of the scene's factory, which never opens a
        window and leaves the scene renderer's drawing alone.

        Inside a managed scope (a render, an evaluation, a ``with manager:``
        block) one image renderer is kept and closed when the scope ends, and
        images are drawn on the thread that drew the first; otherwise the image
        renderer kept for the factory is used (see :func:`.draw_image`). A
        renderer bound to a thread raises itself when it is used from another one.
        """
        if not (self._scope_depth > 0 and self._state.usable):
            return draw_image(self.scene.backend, *self._frame())
        thread = threading.get_ident()
        if self._image_thread is not None and self._image_thread != thread:
            raise RuntimeError("Scene images must be requested on the render thread.")
        renderer = self._image_renderer
        if renderer is None:
            renderer = self._image_renderer = self.scene.backend.create()
            self._image_thread = thread
        try:
            return renderer.render(*self._frame()).pixels()
        except BaseException:
            self._image_renderer = None
            try:
                renderer.close()
            except BaseException:
                logger.exception("Failed to close the image renderer")
            raise

    def _close_image_renderer(self) -> None:
        renderer, self._image_renderer = self._image_renderer, None
        self._image_thread = None
        if renderer is not None:
            renderer.close()

    def _frame(self) -> tuple[list[RNode], RenderConfig]:
        """The snapshots and configuration of a frame of the scene's current state."""
        if self._frame_builder is None:
            self._frame_builder = FrameBuilder(*self.session_spec.pixel_size)
        scene = self.scene
        return self._frame_builder.build(
            scene.camera, scene.mobjects, ambient_light=scene.ambient_light
        )

    def setup(self) -> None:
        """Run the managed scene's :meth:`~manim.scene.scene.Scene.setup` hook."""
        self.scene.setup()

    def construct(self) -> None:
        """Run the managed scene's :meth:`~manim.scene.scene.Scene.construct` hook."""
        self.scene.construct()

    def post_construct(self) -> None:
        """Finalize output after scene construction and tear-down.

        This validates empty video output, finishes the movie, saves the last
        frame if the output asks for it, and logs the number of played
        animations. :meth:`tear_down` runs first, so its changes to the scene are
        included in last-frame image output.
        """
        output = self.output_spec
        empty_video_output = self.num_plays == 0 and output.is_video
        if empty_video_output and not output.fallback_to_still:
            raise RuntimeError(
                f"{self.scene} has no play calls, so the explicitly requested "
                f"{output.format.value.upper()} output cannot be produced. "
                "Use --format=png to save its last frame.",
            )

        writer = self.file_writer
        if self.num_plays and (output.is_video or output.is_image_sequence):
            writer.finish()
        # Interactive scenes end in their window, without the automatic fallback.
        fallback = (
            not self.num_plays
            and output.fallback_to_still
            and not self.scene.interactive_mode
        )
        if output.is_still or fallback:
            # Skipped and cached plays do not draw: draw the final state.
            frame = self.renderer.render(*self._frame())
            writer.save_image(frame.pixels())
        self._show_final_state()

        if (
            empty_video_output
            and output.fallback_to_still
            and getattr(self.file_writer, "final_file_path", None) is not None
        ):
            logger.warning(
                f"{self.scene} has no play calls. Automatic video output has "
                "been saved as a PNG instead.",
            )

        # Show info only if animations are rendered or to get image.
        if self.num_plays or output.enabled:
            logger.info(
                f"Rendered {str(self.scene)}\nPlayed {self.num_plays} animations",
            )

    def _show_final_state(self) -> None:
        """Show the scene's final state in the preview window, if there is one.

        Skipped and cached plays do not draw, so the window may not show it yet.
        """
        preview = self.preview
        if preview is not None:
            preview.present(self.renderer.render(*self._frame()))

    def tear_down(self) -> None:
        """Run the managed scene's :meth:`~manim.scene.scene.Scene.tear_down` hook."""
        self.scene.tear_down()

    def play(
        self,
        *args: Animation | Mobject | _AnimationBuilder,
        subcaption: str | None = None,
        subcaption_duration: float | None = None,
        subcaption_offset: float = 0,
        rate_func: Callable[[float], float] = smooth,
        **kwargs: Any,
    ) -> None:
        """Play animations and add an optional subcaption.

        A play outside :meth:`render` and ``with manager:`` blocks appends to the
        scene's log file and closes it again when it ends.

        Parameters
        ----------
        args
            Animations, mobjects, or animation builders passed by
            :meth:`~manim.scene.scene.Scene.play`.
        subcaption
            Content to add to the external subcaption file for this play call.
        subcaption_duration
            Duration of the subcaption. When omitted, the elapsed animation time
            is used.
        subcaption_offset
            Offset in seconds from the beginning of the play call.
        rate_func
            The rate function of the play, see :meth:`.Scene.play`.
        kwargs
            Animation options such as ``run_time``, applied by
            :meth:`.Scene.compile_animations`.
        """
        self._validate_execution()
        # Outside render() and ``with manager:`` blocks, which close the log
        # file when they end, a play opens it (appending) and closes it again.
        closes_log = self._log_handler is None and self._scope_depth == 0
        self._open_log_handler()
        try:
            self._captioned_play(
                subcaption,
                subcaption_duration,
                subcaption_offset,
                args,
                {**kwargs, "rate_func": rate_func},
            )
        finally:
            if closes_log:
                self._close_log_handler()

    def _captioned_play(
        self,
        subcaption: str | None,
        subcaption_duration: float | None,
        subcaption_offset: float,
        args: tuple[Animation | Mobject | _AnimationBuilder, ...],
        kwargs: dict[str, Any],
    ) -> None:
        start_time = self.time
        rollback = self._play_rollback()
        try:
            self._play(*args, **kwargs)
            run_time = self.time - start_time

            if subcaption:
                if subcaption_duration is None:
                    subcaption_duration = run_time
                # Place the caption relative to the start of this play, through
                # Scene's public API so its customization hook is preserved.
                self.scene.add_subcaption(
                    content=subcaption,
                    duration=subcaption_duration,
                    offset=-run_time + subcaption_offset,
                )
        except (EndSceneEarlyException, RerunSceneException):
            # Leave early scene endings and rerun requests for the caller to handle.
            raise
        except BaseException:
            # Discard only this play: the caller may handle the error and keep
            # going, as in an interactive session. render() and the end of a
            # ``with manager:`` block close the remaining resources.
            rollback()
            raise

    def _play_rollback(self) -> Callable[[], None]:
        """Return a callback that undoes what a failed play did to the run's
        output; what that is depends on the run (see :class:`._RunMode`).
        """
        return self._mode.rollback(self)

    def _output_rollback(self) -> Callable[[], None]:
        """Return a callback that undoes the output bookkeeping of a failed play.

        The callback stops the play's encode job, drops its partial movie entry
        and animation hash, and restores the clock and the play count, so the
        next play starts from the same output state as if the failed play had
        never been called. Encode jobs of earlier plays keep running, so that
        their failures are reported as usual.
        Changes the play made to mobjects are kept.
        """
        writer = self.file_writer
        state = self._execution
        frame, time_offset = state.frame, state.time_offset
        num_plays = state.num_plays
        num_files = len(writer.partial_movie_files)
        section = writer.sections[-1] if writer.sections else None
        num_section_files = len(section.partial_movie_files) if section else 0
        num_hashes = len(state.animations_hashes)

        def rollback() -> None:
            try:
                writer.abort_current_encode_job()
            except BaseException:
                logger.exception("Failed to stop the encoder of a failed play")
            del writer.partial_movie_files[num_files:]
            if section is not None:
                del section.partial_movie_files[num_section_files:]
            del state.animations_hashes[num_hashes:]
            state.frame, state.time_offset = frame, time_offset
            # The play may have failed after it was counted, e.g. in a subcaption.
            state.num_plays = num_plays

        return rollback

    @property
    def _loop(self) -> _RunLoop:
        """The loop that runs this scene's play calls.

        render() and evaluate() choose it; a play outside them produces output
        as a render does, so it creates the render loop (and render() goes on
        with it).
        """
        if self._run_loop is None:
            self._start_output()
        assert self._run_loop is not None
        return self._run_loop

    def _render_loop(self) -> _RunLoop:
        """A new loop that renders: it encodes, previews and reuses cached plays."""
        return _RunLoop(
            self,
            listeners=[_Encoder(self), _Preview(self), _Progress(self)],
            selection=_OutputSelection(self),
            drawer=_TargetDrawer(self),
            cache=_SegmentCache(self),
            mode=_RENDER,
        )

    def _use_loop(self, loop: _RunLoop) -> None:
        """Run the scene's plays with ``loop``; the markers made before go to it."""
        self._run_loop = loop
        markers, self._early_markers = self._early_markers, []
        for marker in markers:
            loop.marker(marker)

    def _marker(self, marker: _Section | _Caption | _Sound) -> None:
        """Pass a section, caption or sound call to the run's loop; before a
        run, keep it for the loop the run chooses.
        """
        if self._run_loop is None:
            self._early_markers.append(marker)
        else:
            self._run_loop.marker(marker)

    def _add_listener(self, listener: _RunListener) -> None:
        """Let ``listener`` see the frames of the render, after the others.

        For manim's own tools, such as the graphical test harness
        (:mod:`manim.utils.testing`); call before the first play.
        """
        loop = self._loop
        loop.listeners = (*loop.listeners, listener)

    def _play(
        self, *args: Animation | Mobject | _AnimationBuilder, **kwargs: Any
    ) -> None:
        """Play animations through the run loop; :meth:`play` checks and rolls back."""
        self._loop.play(*args, **kwargs)

    @cached_property
    def _wants_frame_pixels(self) -> bool:
        """Whether the output takes the frames of plays: video and image
        sequences do; still images and no output do not.
        """
        output = self.output_spec
        return output.is_video or output.is_image_sequence

    def _render_preview_frame(self) -> None:
        """Draw and show the current state without advancing animation time.

        Interactive OpenGL sessions use this between commands. Unless the current
        play is skipped, the frame is also passed to the file writer.
        """
        self._validate_execution()
        frame = self.renderer.render(*self._frame())
        if self.skip_animations:
            return
        if self._wants_frame_pixels:
            self.file_writer.write_frame(frame.pixels())
        preview = self.preview
        if preview is not None:
            preview.present(frame)

    def next_section(
        self,
        name: str = "unnamed",
        section_type: str = DefaultSectionType.NORMAL,
        skip_animations: bool = False,
    ) -> None:
        """Create a new output section.

        Parameters
        ----------
        name
            The section name.
        section_type
            The section type stored in the section manifest.
        skip_animations
            Whether animation output in this section should be skipped.
        """
        self._marker(_Section(name, section_type, skip_animations))

    def add_subcaption(
        self, content: str, duration: float = 1, offset: float = 0
    ) -> None:
        """Add a subcaption at the current scene time.

        Parts of the scene left out of the output, by ``-n`` or a section with
        ``skip_animations=True``, cut subcaptions like the video. Parts before the
        start of the scene or after the end of the movie are cut with a warning.

        Parameters
        ----------
        content
            The subcaption text.
        duration
            The duration in seconds for which the subcaption is displayed.
        offset
            The offset in seconds from the current scene time.
        """
        start = float(self.time + offset)
        self._marker(_Caption(content, start, start + float(duration)))

    def add_sound(
        self,
        sound_file: str,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None,
    ) -> None:
        """Add a sound at the current scene time.

        See :meth:`.Scene.add_sound` for how sounds are placed in the movie.

        Parameters
        ----------
        sound_file
            The path to the sound file, absolute or relative to the assets
            directory.
        time_offset
            Seconds by which to move the start of the sound relative to the
            current scene time.
        gain
            Gain applied to the sound, in dB.
        gain_to_background
            Gain applied to all previously added sounds while this one plays,
            in dB.
        """
        # The file is found and checked now, in every run: a missing or unreadable
        # file is an error at the call that names it.
        sound = _Sound.at(
            sound_file,
            self.time + time_offset,
            self.scene.file_writer_settings.assets_dir,
            gain,
            gain_to_background,
        )
        self._marker(sound)
