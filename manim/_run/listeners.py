"""The listeners a render uses: encoder, preview, and progress bar."""

from __future__ import annotations

import datetime
import platform
import time
from bisect import bisect_right
from typing import TYPE_CHECKING

import srt
from tqdm import tqdm

from manim._config import config, logger
from manim._run.frames import frame_count
from manim._run.loop import _Caption, _RunListener, _Section, _Sound
from manim.animation.animation import Wait

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from manim._run.loop import _Frame, _Play
    from manim.manager import Manager, RenderedFrame

__all__: list[str] = []

#: Seconds between handling the window's events while a frame stays on screen.
_POLL_INTERVAL = 1 / 60


class _Encoder(_RunListener):
    """Write the frames of each drawn play to the file writer.

    A play whose partial movie file is already cached (see :class:`._SegmentCache`)
    is not drawn or encoded again; its cached file is used instead.
    """

    def __init__(self, manager: Manager) -> None:
        self._manager = manager
        self._writing = False
        self._start = 0.0

    def play_started(self, play: _Play) -> None:
        manager = self._manager
        writer = manager.file_writer
        self._start = manager.time
        self._writing = play.drawn
        writer.add_partial_movie_file(play.cache_key)
        manager._execution.animations_hashes.append(play.cache_key)
        logger.debug(
            "List of the first few animation hashes of the scene: %(h)s",
            {"h": str(manager._execution.animations_hashes[:5])},
        )
        writer.begin_animation(self._writing, animation_index=play.index)

    def frame(self, frame: _Frame) -> None:
        manager = self._manager
        if (
            self._writing
            and not manager.scene.skip_animation_preview
            and manager._wants_frame_pixels
        ):
            manager.file_writer.write_frame(frame.pixels(), repeat=frame.repeat)

    def play_finished(self, play: _Play) -> None:
        writer = self._manager.file_writer
        writer.end_animation(self._writing)
        if play.in_output:
            writer.add_movie_interval(self._start, self._manager.time)
        self._writing = False

    def play_failed(self, play: _Play) -> None:
        # Manager.play discards the play's segment.
        self._writing = False

    def marker(self, marker: _Section | _Caption | _Sound) -> None:
        writer = self._manager.file_writer
        if isinstance(marker, _Section):
            writer.next_section(marker.name, marker.type, marker.skip_animations)
        elif isinstance(marker, _Caption):
            writer.subcaptions.append(
                srt.Subtitle(
                    index=len(writer.subcaptions),
                    content=marker.content,
                    start=datetime.timedelta(seconds=marker.start),
                    end=datetime.timedelta(seconds=marker.end),
                )
            )
        else:
            writer.add_sound(marker)

    def run_finished(self, ended_early: bool) -> None:
        self._manager.file_writer.end_scene(self._manager.time)


class _Preview(_RunListener):
    """Show each frame of the output in the preview window, paced by wall-clock
    time: a frame is shown until its time in the play has passed.

    Only scenes rendered with a live preview show frames.
    """

    def __init__(self, manager: Manager) -> None:
        self._manager = manager
        self._start = 0.0

    def play_started(self, play: _Play) -> None:
        self._start = time.monotonic()

    def frame(self, frame: _Frame) -> None:
        manager = self._manager
        preview = manager.preview
        if (
            preview is None
            or not frame.play.drawn
            or manager.scene.skip_animation_preview
        ):
            return
        # Shown where the renderer drew it, without reading its pixels back.
        drawn = frame.drawn()
        # A frozen frame stays for the whole play; others until the next frame.
        until = frame.play.run_time if frame.play.frozen else frame.offset
        preview.present(drawn)
        # Shown once; the window keeps handling its events until the frame's time.
        while (remaining := until - (time.monotonic() - self._start)) > 0:
            time.sleep(min(remaining, _POLL_INTERVAL))
            preview.poll()


class _FrameRequests(_RunListener):
    """Pass the frames shown at requested times to a function.

    Each frame is drawn when the run reaches it, at most once.
    """

    def __init__(
        self,
        manager: Manager,
        times: Iterable[float],
        on_frame: Callable[[RenderedFrame], object],
    ) -> None:
        self._manager = manager
        self._times = sorted(times)
        self._next = 0
        """The index of the first requested time not yet passed to ``on_frame``."""
        self._on_frame = on_frame

    def frame(self, frame: _Frame) -> None:
        # local import to avoid import cycle
        from manim.manager import RenderedFrame

        offset = self._manager._execution.time_offset
        rate = self._manager.session_spec.frame_rate

        def start(index: int) -> float:
            return offset + index / rate

        end = frame.index + frame.repeat
        times, limit = self._times, start(end)
        while self._next < len(times) and times[self._next] < limit:
            requested = times[self._next]
            self._next += 1
            # Compare with the start times of the frames: multiplying the requested
            # time by the frame rate can round across a frame boundary.
            starts = range(frame.index, end)
            index = frame.index + bisect_right(starts, requested, key=start) - 1
            self._on_frame(
                RenderedFrame(
                    image=frame.image(),
                    requested_time=requested,
                    time=start(index),
                    frame_index=index,
                )
            )


class _Progress(_RunListener):
    """Show a progress bar for each play, except for frozen waits.

    The bar counts the play's frames, as the run loop steps through them; a play
    whose frames are not observed jumps to its last frame in one step.
    """

    def __init__(self, manager: Manager) -> None:
        self._manager = manager
        self._bar: tqdm[float] | None = None

    def play_started(self, play: _Play) -> None:
        if play.frozen:
            # A frozen wait has a single frame; a bar would stop at 1/N.
            return
        stop_condition = _stop_condition(play)
        if stop_condition is not None:
            # Ends when the condition holds: show the frames without a total.
            description = f"Waiting for {stop_condition.__name__}"
            total = None
        else:
            animations = play.animations
            if len(animations) == 1 and isinstance(animations[0], Wait):
                description = f"Waiting {play.index}"
            else:
                description = f"Animation {play.index}" + "".join(
                    [": ", str(animations[0]), ", etc." if len(animations) > 1 else ""]
                    if animations
                    else []
                )
            total = frame_count(play.run_time, self._manager.session_spec.frame_rate)
        self._bar = tqdm(
            total=total,
            desc=description,
            leave=config["progress_bar"] == "leave",
            ascii=True if platform.system() == "Windows" else None,
            disable=config["progress_bar"] == "none",
        )
        self._manager.scene.time_progression = self._bar

    def frame(self, frame: _Frame) -> None:
        if self._bar is not None:
            # The frames of the play up to and including this one.
            self._bar.update(
                frame.index + frame.repeat - frame.play.first_frame - self._bar.n
            )

    def play_finished(self, play: _Play) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def play_failed(self, play: _Play) -> None:
        self.play_finished(play)


def _stop_condition(play: _Play) -> Callable[[], bool] | None:
    """The stop condition of a play that is a single wait with one, else None."""
    if len(play.animations) == 1 and isinstance(play.animations[0], Wait):
        return play.animations[0].stop_condition
    return None
