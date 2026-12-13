from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    DEGREES,
    RED,
    Circle,
    Cube,
    Prism,
    Square,
    ThreeDScene,
    VGroup,
    tempconfig,
)
from manim.renderer.opengl import OpenGLRenderer


@pytest.mark.parametrize("solid", [Cube, Prism, Circle])
@pytest.mark.parametrize("opacity", [1, 0.5, 0.25])
@pytest.mark.parametrize("phi", [45, 75, 135])
def test_depth_peeling_order_independent(using_opengl_renderer, solid, opacity, phi):
    frames = []
    with tempconfig({"pixel_width": 160, "pixel_height": 120, "dry_run": True}):
        for reverse in (False, True):
            scene = ThreeDScene(renderer=OpenGLRenderer(depth_peeling=True))
            try:
                scene.set_camera_orientation(phi=phi * DEGREES, theta=45 * DEGREES)
                objects = [
                    solid(fill_color=c, fill_opacity=opacity, stroke_width=1).shift(
                        [0, 0, -2 * i]
                    )
                    for i, c in enumerate([RED, BLUE])
                ]
                scene.add(VGroup(*(objects[::-1] if reverse else objects)))
                scene.renderer.update_frame(scene)
                frames.append(scene.renderer.get_frame())
                assert 0 < scene.renderer._depth_peeler.last_layers < 32
            finally:
                scene.renderer.close()
    np.testing.assert_allclose(frames[0], frames[1], atol=1)


def test_depth_peeling_alpha_and_background(using_opengl_renderer):
    with tempconfig({"pixel_width": 160, "pixel_height": 120, "dry_run": True}):
        scene = ThreeDScene(renderer=OpenGLRenderer(depth_peeling=True))
        try:
            scene.set_camera_orientation(phi=0, theta=0)
            scene.add(
                *[
                    Square(
                        side_length=3, fill_color=c, fill_opacity=0.5, stroke_width=0
                    ).shift([0, 0, -i])
                    for i, c in enumerate([RED, BLUE])
                ]
            )
            scene.renderer.update_frame(scene)
            frame = scene.renderer.get_frame()
            expected = (
                np.array(RED.to_rgb()) * 0.5 + np.array(BLUE.to_rgb()) * 0.25
            ) * 255
            np.testing.assert_allclose(frame[60, 80, :3], expected, atol=1)
            np.testing.assert_array_equal(frame[0, 0], [0, 0, 0, 255])
            peeler = scene.renderer._depth_peeler
            allocated = peeler.colors[0]
            scene.renderer.update_frame(scene)
            assert peeler.colors[0] is allocated
        finally:
            scene.renderer.close()
        scene.renderer.close()


def test_depth_peeling_overlay_and_state_recovery(using_opengl_renderer):
    with tempconfig({"pixel_width": 160, "pixel_height": 120, "dry_run": True}):
        scene = ThreeDScene(
            renderer=OpenGLRenderer(depth_peeling=True, depth_peeling_layers=1)
        )
        r = scene.renderer
        try:
            scene.add(Cube(fill_opacity=0.5))
            target = r.frame_buffer_object
            with pytest.raises(RuntimeError, match="layer limit"):
                r.update_frame(scene)
            assert r.frame_buffer_object is target
            assert not r._peeling_pass
            assert r.anti_alias_width == 1.5
            r.depth_peeling_layers = 32
            overlay = Square(fill_color=RED, fill_opacity=1, stroke_width=0)
            overlay.fix_in_frame()
            scene.add(overlay)
            r.update_frame(scene)
            np.testing.assert_allclose(
                r.get_frame()[60, 80, :3], np.array(RED.to_rgb()) * 255, atol=1
            )
        finally:
            r.close()
