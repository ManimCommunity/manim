"""Path paints are evaluated at pixels, not just at the curve controls."""

from __future__ import annotations

import numpy as np
import pytest

from manim import RIGHT, Line, Scene, Square, tempconfig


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
                shape.set_sheen_direction(RIGHT)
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
