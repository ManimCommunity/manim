from __future__ import annotations

from manim import CreateManimBanner, ManimBanner, linear
from manim.utils.testing.frames_comparison import frames_comparison

__module_test__ = "logo"


@frames_comparison(last_frame=False)
def test_banner(scene):
    banner = ManimBanner()
    scene.add(banner)
    scene.play(CreateManimBanner(banner), run_time=0.5, rate_func=linear)
    scene.play(banner.expand(), run_time=0.5, rate_func=linear)
