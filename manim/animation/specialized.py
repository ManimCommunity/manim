from __future__ import annotations

__all__ = ["Broadcast"]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from manim.animation.composition import LaggedStart
from manim.animation.transform import Restore
from manim.constants import ORIGIN
from manim.mobject.mobject import Group, Mobject

if TYPE_CHECKING:
    from manim.scene.scene import Scene


class Broadcast(LaggedStart):
    """Broadcast a mobject starting from an ``initial_width``, up to the actual size of the mobject.

    Parameters
    ----------
    mobject
        The mobject to be broadcast.
    focal_point
        The center of the broadcast, by default ORIGIN.
    n_mobs
        The number of mobjects that emerge from the focal point, by default 5.
    initial_opacity
        The starting stroke opacity of the mobjects emitted from the broadcast, by default 1.
    final_opacity
        The final stroke opacity of the mobjects emitted from the broadcast, by default 0.
    initial_width
        The initial width of the mobjects, by default 0.0.
    lag_ratio
        The time between each iteration of the mobject, by default 0.2.
    run_time
        The total duration of the animation, by default 3.
    scene
        The scene in which the animation is played, usually ``self``. The copies are added to it
        for the time of the animation.
    kwargs
        Additional arguments to be passed to :class:`~.LaggedStart`.

    Examples
    ---------

    .. manim:: BroadcastExample

        class BroadcastExample(Scene):
            def construct(self):
                mob = Circle(radius=4, color=TEAL_A)
                self.play(Broadcast(mob, scene=self))
    """

    def __init__(
        self,
        mobject: Mobject,
        focal_point: Sequence[float] = ORIGIN,
        n_mobs: int = 5,
        initial_opacity: float = 1,
        final_opacity: float = 0,
        initial_width: float = 0.0,
        lag_ratio: float = 0.2,
        run_time: float = 3,
        *,
        scene: Scene,
        **kwargs: Any,
    ):
        self.scene = scene
        self.focal_point = focal_point
        self.n_mobs = n_mobs
        self.initial_opacity = initial_opacity
        self.final_opacity = final_opacity
        self.initial_width = initial_width

        self.source = mobject
        self.copies = Group(*(mobject.copy() for _ in range(self.n_mobs)))
        super().__init__(
            *(Restore(mob) for mob in self.copies),
            run_time=run_time,
            lag_ratio=lag_ratio,
            **kwargs,
        )

    def begin(self) -> None:
        # Works by saving each copy in its final state, scaling it to 0 (or the initial_width) and then restoring it.
        fill_o = bool(self.source.fill_opacity)

        for mob in self.copies:
            mob.become(self.source)

            if fill_o:
                mob.set_opacity(self.final_opacity)
            else:
                mob.set_stroke(opacity=self.final_opacity)

            mob.move_to(self.focal_point)
            mob.save_state()
            mob.set(width=self.initial_width)

            if fill_o:
                mob.set_opacity(self.initial_opacity)
            else:
                mob.set_stroke(opacity=self.initial_opacity)

        super().begin()
        self.scene.add(self.copies)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(self.copies)
