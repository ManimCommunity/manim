"""Compiled shader programs are kept per context (review of #5174)."""

from __future__ import annotations

import moderngl
import pytest

from manim import Scene, Square, tempconfig
from manim.renderer.opengl.renderer import OpenGLRenderer
from manim.renderer.opengl.shader import shader_program_cache


@pytest.fixture
def compilations(monkeypatch):
    count = []
    original = moderngl.Context.program

    def counting(self, *args, **kwargs):
        count.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(moderngl.Context, "program", counting)
    return count


def test_two_live_renderers_compile_their_programs_once_each(
    compilations: list[int],
) -> None:
    # Two OpenGL renderers alive at once (later in the stack: a scene's renderer and
    # its image renderer) draw frames in turn.
    with tempconfig(
        {"renderer": "opengl", "dry_run": True, "pixel_width": 160, "pixel_height": 90}
    ):
        scenes = []
        for _ in range(2):
            renderer = OpenGLRenderer()
            scene = Scene(renderer=renderer)
            scene.add(Square(fill_opacity=0.5))
            scenes.append(scene)
        try:
            for scene in scenes:
                scene.renderer.update_frame(scene)
            after_one_frame_each = len(compilations)
            for _ in range(5):
                for scene in scenes:
                    scene.renderer.update_frame(scene)
            assert len(compilations) == after_one_frame_each
            contexts = {key[0] for key in shader_program_cache}
            assert {id(scene.renderer.context) for scene in scenes} <= contexts
        finally:
            first_context = id(scenes[0].renderer.context)
            for scene in scenes:
                scene.renderer.close()
    assert all(key[0] != first_context for key in shader_program_cache)
