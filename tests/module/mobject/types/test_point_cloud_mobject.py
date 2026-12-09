from manim import BLACK, WHITE, Point, tempconfig


def test_point_opengl_has_color_attribute():
    with tempconfig({"renderer": "opengl"}):
        p = Point(location=[-1, 0, 0], color=WHITE)
        assert p.color == WHITE

        p_default = Point()
        assert p_default.color == BLACK
