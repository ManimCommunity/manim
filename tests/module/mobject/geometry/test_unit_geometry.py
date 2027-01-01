from __future__ import annotations

import logging

import numpy as np
import pytest

from manim import (
    BLACK,
    DEGREES,
    DOWN,
    GREEN,
    LEFT,
    ORIGIN,
    OUT,
    RED,
    RIGHT,
    UP,
    Angle,
    Arc,
    ArcBetweenPoints,
    BackgroundRectangle,
    Circle,
    DoubleArrow,
    Line,
    Polygon,
    Polygram,
    Sector,
    Square,
    SurroundingRectangle,
    TangentialArc,
    Vector,
)
from manim.utils.space_ops import normalize

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("frame_rate", [20, 30])
def test_line_stays_straight_when_repeatedly_shrunk_and_expanded(frame_rate):
    line = Line(end=(1, 0, 0))
    start = np.array([3.4, 0, 0])

    for angle in np.linspace(0.1 * np.pi, 12.1 * np.pi, 6 * frame_rate + 1):
        end = start + 1.5 * np.cos(angle) * np.array([1, 1, 0])
        line.put_start_and_end_on(start, end)

        np.testing.assert_allclose(
            line.points,
            np.linspace(start, end, len(line.points)),
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("length", [0, 1e-12])
def test_curved_line_can_expand_after_nearly_collapsing(length):
    line = Line(path_arc=np.pi / 3)
    line.put_start_and_end_on([3.4, 0, 0], [3.4 + length, length, 0])
    line.put_start_and_end_on(ORIGIN, RIGHT + UP)

    expected = Line(ORIGIN, RIGHT + UP, path_arc=np.pi / 3)
    np.testing.assert_allclose(line.points, expected.points, atol=1e-12, rtol=0)


def test_get_arc_center():
    np.testing.assert_array_equal(
        Sector(arc_center=[1, 2, 0]).get_arc_center(), [1, 2, 0]
    )


def test_Polygram_get_vertex_groups():
    # Test that, once a Polygram polygram is created with some vertex groups,
    # polygram.get_vertex_groups() (usually) returns the same vertex groups.
    vertex_groups_arr = [
        # 2 vertex groups for polygram 1
        [
            # Group 1: Triangle
            np.array(
                [
                    [2, 1, 0],
                    [0, 2, 0],
                    [-2, 1, 0],
                ]
            ),
            # Group 2: Square
            np.array(
                [
                    [1, 0, 0],
                    [0, 1, 0],
                    [-1, 0, 0],
                    [0, -1, 0],
                ]
            ),
        ],
        # 3 vertex groups for polygram 1
        [
            # Group 1: Quadrilateral
            np.array(
                [
                    [2, 0, 0],
                    [0, -1, 0],
                    [0, 0, -2],
                    [0, 1, 0],
                ]
            ),
            # Group 2: Triangle
            np.array(
                [
                    [3, 1, 0],
                    [0, 0, 2],
                    [2, 0, 0],
                ]
            ),
            # Group 3: Pentagon
            np.array(
                [
                    [1, -1, 0],
                    [1, 1, 0],
                    [0, 2, 0],
                    [-1, 1, 0],
                    [-1, -1, 0],
                ]
            ),
        ],
    ]

    for vertex_groups in vertex_groups_arr:
        polygram = Polygram(*vertex_groups)
        poly_vertex_groups = polygram.get_vertex_groups()
        for poly_group, group in zip(poly_vertex_groups, vertex_groups, strict=True):
            np.testing.assert_array_equal(poly_group, group)

    # If polygram is a Polygram of a vertex group containing the start vertex N times,
    # then polygram.get_vertex_groups() splits it into N vertex groups.
    splittable_vertex_group = np.array(
        [
            [0, 1, 0],
            [1, -2, 0],
            [1, 2, 0],
            [0, 1, 0],  # same vertex as start
            [-1, 2, 0],
            [-1, -2, 0],
            [0, 1, 0],  # same vertex as start
            [0.5, 2, 0],
            [-0.5, 2, 0],
        ]
    )

    polygram = Polygram(splittable_vertex_group)
    assert len(polygram.get_vertex_groups()) == 3


def test_SurroundingRectangle():
    circle = Circle()
    square = Square()
    sr = SurroundingRectangle(circle, square)
    sr.set_style(fill_opacity=0.42)
    assert sr.get_fill_opacity() == 0.42


def test_TangentialArc():
    l1 = Line(start=LEFT, end=RIGHT)
    l2 = Line(start=DOWN, end=UP)
    l2.rotate(angle=45 * DEGREES, about_point=ORIGIN)
    arc = TangentialArc(l1, l2, radius=1.0)
    assert arc.radius == 1.0


def test_SurroundingRectangle_buff():
    sq = Square()
    rect1 = SurroundingRectangle(sq, buff=1)
    assert rect1.width == sq.width + 2
    assert rect1.height == sq.height + 2

    rect2 = SurroundingRectangle(sq, buff=(1, 2))
    assert rect2.width == sq.width + 2
    assert rect2.height == sq.height + 4


def test_BackgroundRectangle(manim_caplog):
    circle = Circle()
    square = Square()
    bg = BackgroundRectangle(circle, square)
    bg.set_style(fill_opacity=0.42)
    assert bg.get_fill_opacity() == 0.42
    bg.set_style(fill_opacity=1, hello="world")
    assert (
        "Argument {'hello': 'world'} is ignored in BackgroundRectangle.set_style."
        in manim_caplog.text
    )


def test_BackgroundRectangle_matches_the_opacity_of_a_style() -> None:
    """Regression test for https://github.com/ManimCommunity/manim/issues/5180:
    ``match_style`` passes paints, without a ``fill_opacity``.
    """
    bg = BackgroundRectangle(Square())
    bg.match_style(Square().set_fill(RED, opacity=0.3), family=False)
    assert bg.get_fill_opacity() == pytest.approx(0.3)
    assert bg.get_fill_color() == BLACK


def test_DrawBorderThenFill_fades_in_the_background_of_a_label() -> None:
    from manim import DrawBorderThenFill, Label

    label = Label(label="0.5")
    background = next(
        m for m in label.submobjects if isinstance(m, BackgroundRectangle)
    )
    animation = DrawBorderThenFill(label)
    animation.begin()
    opacities = []
    for alpha in (0.25, 0.75, 1.0):
        animation.interpolate(alpha)
        opacities.append(background.get_fill_opacity())
    # As on Manim 0.22.
    assert opacities == pytest.approx([0.0, 0.5, 1.0])


def test_BackgroundRectangle_color_access():
    """Test that BackgroundRectangle color access works correctly.

    Regression test for https://github.com/ManimCommunity/manim/issues/4419
    """
    square = Square()
    bg_rect = BackgroundRectangle(square, color=GREEN)

    # Should not cause infinite recursion
    assert bg_rect.color == GREEN


def test_Square_side_length_reflets_correct_width_and_height():
    sq = Square(side_length=1).scale(3)
    assert sq.side_length == 3
    assert sq.height == 3
    assert sq.width == 3


def test_changing_Square_side_length_updates_the_square_appropriately():
    sq = Square(side_length=1)
    sq.side_length = 3
    assert sq.height == 3
    assert sq.width == 3


def test_Square_side_length_consistent_after_scale_and_rotation():
    sq = Square(side_length=1).scale(3).rotate(np.pi / 4)
    assert np.isclose(sq.side_length, 3)


def test_line_with_buff_and_path_arc():
    line = Line(LEFT, RIGHT, path_arc=60 * DEGREES, buff=0.3)
    expected_points = np.array(
        [
            [-0.7299265, -0.12999304, 0.0],
            [-0.6605293, -0.15719695, 0.0],
            [-0.58965623, -0.18050364, 0.0],
            [-0.51763809, -0.19980085, 0.0],
            [-0.51763809, -0.19980085, 0.0],
            [-0.43331506, -0.22239513, 0.0],
            [-0.34760317, -0.23944429, 0.0],
            [-0.26105238, -0.25083892, 0.0],
            [-0.26105238, -0.25083892, 0.0],
            [-0.1745016, -0.26223354, 0.0],
            [-0.08729763, -0.26794919, 0.0],
            [0.0, -0.26794919, 0.0],
            [0.0, -0.26794919, 0.0],
            [0.08729763, -0.26794919, 0.0],
            [0.1745016, -0.26223354, 0.0],
            [0.26105238, -0.25083892, 0.0],
            [0.26105238, -0.25083892, 0.0],
            [0.34760317, -0.23944429, 0.0],
            [0.43331506, -0.22239513, 0.0],
            [0.51763809, -0.19980085, 0.0],
            [0.51763809, -0.19980085, 0.0],
            [0.58965623, -0.18050364, 0.0],
            [0.6605293, -0.15719695, 0.0],
            [0.7299265, -0.12999304, 0.0],
        ]
    )
    np.testing.assert_allclose(line.points, expected_points)


@pytest.mark.parametrize("initial_path_arc", [0, 30 * DEGREES])
def test_line_set_points_by_ends_uses_passed_path_arc(initial_path_arc):
    line = Line(LEFT, RIGHT, path_arc=initial_path_arc)

    line.set_points_by_ends(2 * LEFT, 2 * RIGHT, path_arc=60 * DEGREES)

    expected = ArcBetweenPoints(2 * LEFT, 2 * RIGHT, angle=60 * DEGREES)
    np.testing.assert_allclose(line.points, expected.points)


def test_line_set_points_by_ends_uses_passed_path_arc_for_buff():
    line = Line(LEFT, RIGHT)

    line.set_points_by_ends(2 * LEFT, 2 * RIGHT, buff=0.5, path_arc=60 * DEGREES)

    expected = Line(2 * LEFT, 2 * RIGHT, buff=0.5, path_arc=60 * DEGREES)
    np.testing.assert_allclose(line.points, expected.points)


def test_Circle_point_at_angle():
    from manim import TAU

    # Test basic angles
    circle = Circle(radius=1.0)
    start_point = circle.points[0].copy()

    # Angle 0 should return start point
    p0 = circle.point_at_angle(0)
    np.testing.assert_array_almost_equal(p0, start_point, decimal=5)

    # Angle π/2 should return point 90° along arc
    p90 = circle.point_at_angle(TAU / 4)
    # Verify it's approximately at top of circle
    assert p90[1] > 0.9  # Y coordinate close to 1

    # Angle π should return point opposite to start
    p180 = circle.point_at_angle(TAU / 2)
    # Verify it's opposite to start point
    np.testing.assert_array_almost_equal(p180[:2], -start_point[:2], decimal=5)

    # Angle beyond 2π should wrap around
    p720 = circle.point_at_angle(2 * TAU)
    np.testing.assert_array_almost_equal(p720[:2], start_point[:2], decimal=5)

    # Negative angles should work
    p_neg = circle.point_at_angle(-TAU / 4)
    # Should be same as 3/4 TAU
    p270 = circle.point_at_angle(3 * TAU / 4)
    np.testing.assert_array_almost_equal(p_neg, p270, decimal=5)

    # Test with rotated circle
    rotated_circle = Circle(radius=1.0).rotate(TAU / 8)
    rotated_start = rotated_circle.points[0].copy()

    # Angle 0 should still return start point after rotation
    p_rotated_0 = rotated_circle.point_at_angle(0)
    np.testing.assert_array_almost_equal(p_rotated_0, rotated_start, decimal=5)

    # Test with reflected circle
    reflected_circle = Circle(radius=1.0).flip()
    reflected_start = reflected_circle.points[0].copy()

    # Angle 0 should return start point even after reflection
    p_reflected_0 = reflected_circle.point_at_angle(0)
    np.testing.assert_array_almost_equal(p_reflected_0, reflected_start, decimal=5)


def test_angle_parallel_lines_returns_empty():
    # Regression test for https://github.com/ManimCommunity/manim/issues/1930
    # When two lines are parallel or collinear, line_intersection raises
    # ValueError.  Angle should gracefully become an empty Mobject instead
    # of propagating the error.
    # Collinear lines (infinitely many intersections)
    l1 = Line(LEFT, RIGHT)
    l2 = Line(LEFT * 0.5, RIGHT * 0.5)
    angle = Angle(l1, l2)
    assert not angle.has_points()
    assert angle.get_value() == 0

    # Parallel but non-collinear lines (no intersection)
    l3 = Line(UP, UP + RIGHT)
    l4 = Line(DOWN, DOWN + RIGHT)
    angle2 = Angle(l3, l4)
    assert not angle2.has_points()
    assert angle2.get_value() == 0


def test_angle_non_xy_lines_raise():
    l1 = Line([0, 0, 1], [1, 0, 1])
    l2 = Line([0, 0, 1], [0, 1, 1])

    with pytest.raises(ValueError, match="xy-plane"):
        Angle(l1, l2)


def test_round_corners_collinear_points_stays_finite():
    # Regression test for https://github.com/ManimCommunity/manim/issues/3052
    # Collinear vertices create a (near) 180 degree turn at a corner, which
    # makes ``tan(angle / 2)`` diverge to infinity.  This previously produced
    # either astronomically large coordinates (default mode) or an 8.70 PiB
    # ``MemoryError`` when anchors were evenly distributed.
    for kwargs in ({}, {"evenly_distribute_anchors": True}):
        poly = Polygon([-1, 0, 0], [0, 0, 0], [1, 0, 0])
        poly.round_corners(0.15, **kwargs)
        assert np.all(np.isfinite(poly.points))
        # The rounded corner is bounded by half the shorter adjacent edge, so
        # no coordinate should blow up beyond the original extent.
        assert np.max(np.abs(poly.points)) <= 1.0


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ([-0.5, -0.6, -0.5], [0.5, -0.6, -0.5]),
        ([0.6, -0.5, -0.5], [0.6, 0.5, -0.5]),
        ([0.5, 0.6, -0.5], [0.5, 0.6, 0.5]),
        ([0.5, 0.6, 0.5], [0.5, 0.6, -0.5]),
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ([1.0, -1.0, 2.0], [0.0, 1.0, -1.0]),
    ],
)
def test_double_arrow_3d_tip_orientations(start, end):
    # Regression test for https://github.com/ManimCommunity/manim/issues/2261
    start_arr = np.array(start, dtype=float)
    end_arr = np.array(end, dtype=float)
    expected_dir = normalize(end_arr - start_arr)

    arrow = DoubleArrow(start_arr, end_arr)

    np.testing.assert_allclose(normalize(arrow.tip.vector), expected_dir, atol=1e-6)
    np.testing.assert_allclose(
        normalize(arrow.start_tip.vector), -expected_dir, atol=1e-6
    )
    np.testing.assert_allclose(arrow.points[0], arrow.start_tip.base, atol=1e-6)
    np.testing.assert_allclose(arrow.points[-1], arrow.tip.base, atol=1e-6)


def test_double_arrow_3d_repositioning_and_scaling():
    arrow = DoubleArrow([0.5, 0.6, -0.5], [0.5, 0.6, 0.5])

    arrow.scale(2)
    np.testing.assert_allclose(normalize(arrow.tip.vector), OUT, atol=1e-6)
    np.testing.assert_allclose(normalize(arrow.start_tip.vector), -OUT, atol=1e-6)

    arrow.scale(-1)
    np.testing.assert_allclose(normalize(arrow.tip.vector), -OUT, atol=1e-6)
    np.testing.assert_allclose(normalize(arrow.start_tip.vector), OUT, atol=1e-6)

    for new_start, new_end in [
        (ORIGIN, np.array([1.0, 2.0, 1.0])),
        (LEFT * 2, np.array([3.0, 2.0, -1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -2.0])),
    ]:
        expected_dir = normalize(new_end - new_start)
        arrow.put_start_and_end_on(new_start, new_end)
        np.testing.assert_allclose(normalize(arrow.tip.vector), expected_dir, atol=1e-6)
        np.testing.assert_allclose(
            normalize(arrow.start_tip.vector), -expected_dir, atol=1e-6
        )

    # Ensure single-tip 3D Vector put_start_and_end_on stays accurate (#2148)
    vec = Vector([1, 2, 1])
    vec.put_start_and_end_on(LEFT * 2, [3, 2, -1])
    expected_vec_dir = normalize(np.array([3.0, 2.0, -1.0]) - LEFT * 2)
    np.testing.assert_allclose(normalize(vec.tip.vector), expected_vec_dir, atol=1e-6)


def test_add_tip_reposition_existing_tip_and_3d_arc():
    # Repositioning an already-oriented tip onto a new 3D direction (e.g. DiGraph.update_edges)
    line = Line(ORIGIN, RIGHT)
    line.add_tip()
    tip = line.pop_tips()[0]
    line.set_points_by_ends(ORIGIN, np.array([1.0, 1.0, 1.0]))
    line.add_tip(tip)
    np.testing.assert_allclose(
        normalize(line.tip.vector), normalize(np.array([1.0, 1.0, 1.0])), atol=1e-6
    )

    # Adding both tips onto a 3D-rotated Arc
    arc = Arc(radius=2.0, angle=np.pi / 2).rotate(np.pi / 3, axis=RIGHT)
    end_tangent = normalize(arc.get_end() - arc.get_last_handle())
    arc.add_tip()
    np.testing.assert_allclose(normalize(arc.tip.vector), end_tangent, atol=1e-6)

    start_tangent = normalize(arc.get_start() - arc.get_first_handle())
    arc.add_tip(at_start=True)
    np.testing.assert_allclose(
        normalize(arc.start_tip.vector), start_tangent, atol=1e-6
    )
