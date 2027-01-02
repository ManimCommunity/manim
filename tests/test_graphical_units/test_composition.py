from __future__ import annotations

from manim import *
from manim.utils.testing.frames_comparison import frames_comparison

__module_test__ = "composition"


@frames_comparison
def test_remove_after_animationgroup(scene):
    square = Square()
    circle = Circle()
    animation_group = AnimationGroup(Create(square), Write(circle))

    scene.add(square, circle)
    scene.play(animation_group)
    scene.remove(square, circle)
    scene.wait(0.1)


@frames_comparison
def test_remove_after_nested_animationgroups(scene):
    square = Square()
    polygon = RegularPolygon(5)
    circle = Circle()
    animation_group = AnimationGroup(
        AnimationGroup(Create(square), Create(polygon)),
        Write(circle),
    )

    scene.add(square, polygon, circle)
    scene.play(animation_group)
    scene.remove(square, polygon, circle)
    scene.wait(0.1)
