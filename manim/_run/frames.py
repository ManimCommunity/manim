"""How long plays take, and how many frames a span of scene time takes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from manim._config import config, logger

if TYPE_CHECKING:
    from manim.scene.scene import Scene

__all__: list[str] = []

# Durations computed from frame counts, such as 0.28 * 25, land a little off
# whole numbers; they must not get an extra frame.
_TOLERANCE = 1e-9


def frame_count(duration: float, frame_rate: float) -> int:
    """The number of frames shown during ``duration`` seconds.

    A frame shows the scene at its start time, so these are the frames whose start
    times ``i / frame_rate`` lie before ``duration``.
    """
    return max(0, math.ceil(duration * frame_rate - _TOLERANCE))


def playable_run_time(run_time: float, scene: Scene, method: str, name: str) -> float:
    """The time in seconds that a play with the given ``run_time`` takes.

    This is at least one frame. ``method`` of ``scene`` was called with the run time;
    ``name`` is what the run time is called there.

    Raises
    ------
    ValueError
        If ``run_time`` is not positive.
    """
    call = f"{type(scene).__name__}.{method}()"
    if run_time <= 0:
        raise ValueError(
            f"{call} has a {name} of "
            f"{run_time:g} <= 0 seconds which Manim cannot render. "
            f"The {name} must be a positive number."
        )

    seconds_per_frame = 1 / config.frame_rate
    if run_time < seconds_per_frame:
        logger.warning(
            f"The original {name} of {call}, "
            f"{run_time:g} seconds, is too short for the current frame "
            f"rate of {config.frame_rate:g} FPS. Rendering with the shortest possible "
            f"{name} of {seconds_per_frame:g} seconds instead."
        )
        return seconds_per_frame
    return run_time
