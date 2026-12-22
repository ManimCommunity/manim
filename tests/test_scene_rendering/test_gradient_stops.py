"""Path paints are evaluated at pixels, not just at the curve controls."""

from __future__ import annotations

import numpy as np
import pytest

from manim import RIGHT, Line, LinearGradient, Scene, Square, Transform, tempconfig


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
@pytest.mark.parametrize("part", ["fill", "stroke", "background"])
def test_middle_stops_on_straight_edges(renderer: str, part: str) -> None:
    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 384, "pixel_height": 216}
    ):
        scene = Scene()
        try:
            # Three disjoint paths can share a draw, with different paints.
            for x, colors, opacity in (
                (-4, ["#ff0000", "#00ff00", "#0000ff"], 1),
                (0, ["#ffffff"] * 5, [0, 0.25, 1, 0.25, 0]),
                (4, "#ff0000", 1),
            ):
                if isinstance(colors, list):
                    colors = LinearGradient(colors, direction=RIGHT)
                if part == "fill":
                    shape = Square(3, stroke_width=0).set_fill(colors, opacity)
                else:
                    shape = Line(1.5 * -RIGHT, 1.5 * RIGHT, stroke_width=0)
                    shape.set_stroke(
                        colors,
                        width=40,
                        opacity=opacity,
                        background=part == "background",
                    )
                scene.add(shape.shift(x * RIGHT))
            pixels = np.asarray(scene.get_image().convert("RGB"), dtype=float) / 255
        finally:
            scene.renderer.close()
    # At 27 pixels per scene unit, sample the centers and two quarter points.
    np.testing.assert_allclose(pixels[108, 84], [0, 1, 0], atol=0.04)
    np.testing.assert_allclose(pixels[108, 64], [0.5, 0.5, 0], atol=0.04)
    np.testing.assert_allclose(pixels[108, 192], 1, atol=0.04)
    np.testing.assert_allclose(pixels[108, 212], 0.25, atol=0.04)
    np.testing.assert_allclose(pixels[108, 300], [1, 0, 0], atol=0.04)


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_equivalent_gradients_do_not_change_during_transform(renderer: str) -> None:
    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 192, "pixel_height": 108}
    ):
        scene = Scene()
        try:
            square = Square(4, stroke_width=0)
            square.fill = LinearGradient(["#ff0000", "#0000ff"], direction=RIGHT)
            scene.add(square)
            original = np.asarray(scene.get_image(), dtype=float)
            target = square.copy()
            target.fill = LinearGradient(
                ["#ff0000", (0.5, 0.0, 0.5), "#0000ff"], direction=RIGHT
            )
            for end in (target, square.copy()):
                animation = Transform(square, end)
                animation.begin()
                for alpha in (1e-5, 0.5, 1 - 1e-5, 1):
                    animation.interpolate(alpha)
                    np.testing.assert_allclose(scene.get_image(), original, atol=1)
                animation.finish()
        finally:
            scene.renderer.close()


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_opposite_directions_blend_without_a_collapsed_axis(renderer: str) -> None:
    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 192, "pixel_height": 108}
    ):
        scene = Scene()
        try:
            square = Square(4, stroke_width=0)
            start = LinearGradient(["#ff0000", "#00ff00", "#0000ff"], direction=RIGHT)
            square.fill = start
            target = square.copy().set_fill(start.with_direction(-RIGHT))
            scene.add(square)
            animation = Transform(square, target)
            animation.begin()
            animation.interpolate(0.5)
            pixels = np.asarray(scene.get_image().convert("RGB"), dtype=float) / 255
            np.testing.assert_allclose(pixels[54, 96], [0, 1, 0], atol=0.03)
            np.testing.assert_allclose(pixels[54, 82], [0.25, 0.5, 0.25], atol=0.03)
        finally:
            scene.renderer.close()
