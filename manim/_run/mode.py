"""What a run produces: a render writes media, an evaluation only runs the scene.

Each run's loop has a mode, chosen with the loop (see :meth:`.Manager._run`). The
Manager asks the mode of the current run where the two kinds of run differ,
instead of checking a flag in each place.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from manim.manager import Manager
    from manim.scene.scene import Scene

__all__: list[str] = []


class _RunMode:
    """A render: the run writes media, a log file and the scene's sections."""

    #: The name of the mode in messages, such as "evaluation".
    name = "render"
    #: The run's ``mode`` in an exported timeline (see :doc:`/guides/timeline`).
    timeline_mode: Literal["render", "evaluate"] = "render"
    #: Whether the run writes the scene's log file.
    writes_log = True

    def check(self, what: str) -> None:
        """Raise if ``what`` (for example "Media output") is unavailable in this
        run.
        """

    def rollback(self, manager: Manager[Scene]) -> Callable[[], None]:
        """Return a callback that undoes the output bookkeeping of a play that
        fails; see :meth:`.Manager._play_rollback`.
        """
        return manager._output_rollback()


class _EvaluationRun(_RunMode):
    """An evaluation: the run only runs the scene. No media, log file or
    interactive preview; a failed play leaves the scene where it stopped.

    The mode stays after the evaluation: an evaluated scene does not produce
    media later either.
    """

    name = "evaluation"
    timeline_mode: Literal["render", "evaluate"] = "evaluate"
    writes_log = False

    def check(self, what: str) -> None:
        raise RuntimeError(f"{what} is unavailable in an evaluated scene.")

    def rollback(self, manager: Manager[Scene]) -> Callable[[], None]:
        # Evaluation produces no output to keep consistent, and the clock stays
        # where the mobjects were left, for inspection after a failure.
        return lambda: None
