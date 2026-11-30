import numpy as np
import pytest

from manim import WHITE, CairoRenderer, Circle, ImageMobject, Square, tempconfig


@pytest.mark.parametrize(
    ("background", "alpha", "expected"),
    [
        ("#000000", 0, (255, 255, 255, 128)),
        ("#0000ff", 64, (204, 204, 255, 160)),
        ("#0000ff", 255, (128, 128, 255, 255)),
    ],
)
def test_translucent_vector_uses_straight_alpha(background, alpha, expected):
    with tempconfig(
        {
            "pixel_width": 64,
            "pixel_height": 32,
            "background_color": background,
            "background_opacity": alpha / 255,
        }
    ):
        renderer = CairoRenderer()
        try:
            square = Square(fill_color=WHITE, fill_opacity=0.5, stroke_width=0)
            renderer.render_mobjects([square])
            np.testing.assert_array_equal(renderer.get_frame()[16, 32], expected)
        finally:
            renderer.close()


def test_translucent_vector_and_image_compose_in_draw_order():
    with tempconfig({"pixel_width": 64, "pixel_height": 32, "background_opacity": 0}):
        renderer = CairoRenderer()
        try:
            white = Square(fill_color=WHITE, fill_opacity=0.5, stroke_width=0)
            blue = ImageMobject(np.full((2, 2, 4), (0, 0, 255, 128), dtype=np.uint8))
            blue.height = 2
            for mobjects, expected in (
                ([white, blue], (85, 85, 255, 192)),
                ([blue, white], (170, 170, 255, 192)),
            ):
                renderer.render_mobjects(mobjects)
                np.testing.assert_array_equal(renderer.get_frame()[16, 32], expected)
        finally:
            renderer.close()


def test_antialiased_edges_keep_the_vector_color():
    with tempconfig({"pixel_width": 64, "pixel_height": 32, "background_opacity": 0}):
        renderer = CairoRenderer()
        try:
            renderer.render_mobjects(
                [Circle(fill_color="#ff0000", fill_opacity=1, stroke_width=0)]
            )
            frame = renderer.get_frame()
            edge = frame[(frame[..., 3] > 0) & (frame[..., 3] < 255)]
            assert len(edge) > 0
            assert np.all(edge[:, :3] == [255, 0, 0])
        finally:
            renderer.close()
