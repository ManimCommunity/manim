"""Animate Manim's logo."""

from __future__ import annotations

__all__ = ["CreateManimBanner"]

from typing import TYPE_CHECKING, Any

from manim.animation.composition import AnimationGroup
from manim.animation.creation import SpiralIn
from manim.animation.fading import FadeIn

if TYPE_CHECKING:
    from manim.mobject.logo import ManimBanner


class CreateManimBanner(AnimationGroup):
    """Create a :class:`~.ManimBanner`: its shapes spiral in while the letter M fades in.

    Parameters
    ----------
    banner
        The banner to create.
    run_time
        The duration of the animation in seconds.
    lag_ratio
        The part of the shapes' animation after which the letter starts to fade in.
    kwargs
        Additional arguments to be passed to :class:`~.AnimationGroup`.

    Examples
    --------
    .. manim:: CreateManimBannerExample

        class CreateManimBannerExample(Scene):
            def construct(self):
                banner = ManimBanner()
                self.add(banner)
                self.play(CreateManimBanner(banner))
                self.play(banner.expand())

    See Also
    --------
    :meth:`.ManimBanner.expand`
    """

    def __init__(
        self,
        banner: ManimBanner,
        run_time: float = 2,
        lag_ratio: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            SpiralIn(banner.shapes, run_time=run_time),
            FadeIn(banner.M, run_time=run_time / 2),
            lag_ratio=lag_ratio,
            **kwargs,
        )
