from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from manim._run.loop import _RunListener
from manim.scene.scene import Scene

if TYPE_CHECKING:
    from manim._run.loop import _Frame, _Play
    from manim.manager import Manager
    from manim.typing import RGBAPixelArray
    from manim.utils.testing._frames_testers import _FramesTester


class _FrameChecker(_RunListener):
    """Pass every frame of the rendered output to a frames tester, in order.

    Without a tester, it only keeps track of the last play.
    """

    def __init__(self, manager: Manager[Scene], tester: _FramesTester | None) -> None:
        self._manager = manager
        self._tester = tester
        self._count = 0
        self._last: tuple[_Play, float] | None = None
        """The last play, and the time of its last frame."""

    def frame(self, frame: _Frame) -> None:
        self._last = (frame.play, frame.offset)
        if (
            self._tester is not None
            and frame.play.in_output
            and not self._manager.skip_animations
        ):
            self.check(frame.pixels())

    def check_end(self) -> None:
        """Check the state after the last play too.

        The frames of a play end one frame before its end. The animation is already
        finished, so only the updaters are brought to the end of the play.
        """
        if self._last is None:
            return
        play, offset = self._last
        scene = self._manager.scene
        dt = play.run_time - offset
        scene.update_mobjects(dt)
        scene.update_self(dt)
        if self._tester is not None:
            self.check(np.asarray(self._manager.get_image()))

    def check(self, pixels: RGBAPixelArray) -> None:
        assert self._tester is not None
        self._tester.check_frame(self._count, pixels)
        self._count += 1


def _make_test_scene_class(
    base_scene: type[Scene],
    construct_test: Callable[[Scene], None],
    frames_tester: _FramesTester | None,
) -> type[Scene]:
    """A scene class running ``construct_test``.

    With a ``frames_tester``, every frame of the output is checked, followed by
    one more frame showing the end of the last animation.
    """

    # TODO: Get the type annotation right for the base_scene argument.
    class _TestedScene(base_scene):  # type: ignore[valid-type, misc]
        def setup(self) -> None:
            super().setup()
            manager = self._get_manager()
            self._frame_checker = _FrameChecker(manager, frames_tester)
            manager._add_listener(self._frame_checker)

        def construct(self) -> None:
            construct_test(self)
            self._frame_checker.check_end()

    return _TestedScene
