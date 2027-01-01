"""The scenes in example_scenes can be played."""

from __future__ import annotations

from pathlib import Path

from manim import Manager, tempconfig
from manim.utils.module_ops import get_module

EXAMPLES = Path(__file__).parents[2] / "example_scenes"


def test_surface_example():
    scene_class = get_module(EXAMPLES / "opengl.py").SurfaceExample
    with tempconfig({"renderer": "opengl", "format": "none", "frame_rate": 1}):
        scene = scene_class()
        Manager(scene).evaluate()
    # It ends with the light above the surface.
    assert scene.light.get_z() > 5
