from __future__ import annotations

import numpy as np
import numpy.testing as nt
from _split_matrices import SPLIT_MATRICES
from _subdivision_matrices import SUBDIVISION_MATRICES

from manim.typing import ManimFloat
from manim.utils.bezier import (
    _get_subdivision_matrix,
    bezier,
    get_quadratic_approximation_of_cubic,
    get_smooth_cubic_bezier_handle_points,
    interpolate,
    is_closed,
    partial_bezier_points,
    point_lies_on_bezier,
    proportions_along_bezier_curve_for_point,
    split_bezier,
    subdivide_bezier,
)
from manim.utils.versioned_fields import ArrayField

QUARTIC_BEZIER = np.array(
    [
        [-1, -1, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [1, -1, 0],
    ],
    dtype=float,
)


def test_point_on_constant_bezier() -> None:
    point = np.array([1.0, 2.0, 3.0])
    controls = np.tile(point, (4, 1))
    nt.assert_array_equal(
        proportions_along_bezier_curve_for_point(point, controls), [0.0]
    )
    assert point_lies_on_bezier(point, controls)
    assert not point_lies_on_bezier(point + [0, 0, 1], controls)


def test_bezier_with_constant_coordinate() -> None:
    # Expanding the constant x coordinate as a cubic introduces roundoff.
    controls = np.array([[0.3, y, 0] for y in range(4)])
    nt.assert_allclose(
        proportions_along_bezier_curve_for_point((0.3, 1.5, 0), controls), [0.5]
    )
    midpoint = bezier(controls)(0.5)
    nt.assert_allclose(
        proportions_along_bezier_curve_for_point(midpoint, controls), [0.5]
    )
    assert not point_lies_on_bezier((0.3 + 1e-10, 1.5, 0), controls)


def test_constant_coordinate_at_large_offset() -> None:
    controls = np.array([[1e15, y, 0] for y in range(4)])
    assert point_lies_on_bezier((1e15, 1.5, 0), controls)
    assert not point_lies_on_bezier((1e15 + 0.5, 1.5, 0), controls, round_to=1e-12)


def test_partial_bezier_points() -> None:
    """Test that :func:`partial_bezierpoints`, both in the
    portion-matrix-building algorithm (degrees up to 3) and the
    fallback algorithm (degree 4), works correctly.
    """
    for degree, degree_dict in SUBDIVISION_MATRICES.items():
        n_points = degree + 1
        points = QUARTIC_BEZIER[:n_points]
        for n_divisions, subdivision_matrix in degree_dict.items():
            for i in range(n_divisions):
                a = i / n_divisions
                b = (i + 1) / n_divisions
                portion_matrix = subdivision_matrix[n_points * i : n_points * (i + 1)]
                nt.assert_allclose(
                    partial_bezier_points(points, a, b),
                    portion_matrix @ points,
                    atol=1e-15,  # Needed because of floating-point errors
                )


def test_split_bezier() -> None:
    """Test that :func:`split_bezier`, both in the
    split-matrix-building algorithm (degrees up to 3) and the
    fallback algorithm (degree 4), works correctly.
    """
    for degree, degree_dict in SPLIT_MATRICES.items():
        n_points = degree + 1
        points = QUARTIC_BEZIER[:n_points]
        for t, split_matrix in degree_dict.items():
            nt.assert_allclose(
                split_bezier(points, t), split_matrix @ points, atol=1e-15
            )

    for degree, degree_dict in SUBDIVISION_MATRICES.items():
        n_points = degree + 1
        points = QUARTIC_BEZIER[:n_points]
        # Split in half
        split_matrix = degree_dict[2]
        nt.assert_allclose(
            split_bezier(points, 0.5),
            split_matrix @ points,
        )


def test_get_subdivision_matrix() -> None:
    """Test that the memos in .:meth:`_get_subdivision_matrix`
    are being correctly generated.
    """
    # Only for degrees up to 3!
    for degree in range(4):
        degree_dict = SUBDIVISION_MATRICES[degree]
        for n_divisions, subdivision_matrix in degree_dict.items():
            nt.assert_allclose(
                _get_subdivision_matrix(degree + 1, n_divisions),
                subdivision_matrix,
            )


def test_subdivide_bezier() -> None:
    """Test that :func:`subdivide_bezier`, both in the memoized cases
    (degrees up to 3) and the fallback algorithm (degree 4), works
    correctly.
    """
    for degree, degree_dict in SUBDIVISION_MATRICES.items():
        n_points = degree + 1
        points = QUARTIC_BEZIER[:n_points]
        for n_divisions, subdivision_matrix in degree_dict.items():
            nt.assert_allclose(
                subdivide_bezier(points, n_divisions),
                subdivision_matrix @ points,
            )


def test_get_smooth_cubic_bezier_handle_points() -> None:
    """Test that :func:`.get_smooth_cubic_bezier_handle_points` returns the
    correct handles, both for open and closed Bézier splines.
    """
    open_curve_corners = np.array(
        [
            [1, 1, 0],
            [-1, 1, 1],
            [-1, -1, 2],
            [1, -1, 1],
        ],
        dtype=ManimFloat,
    )
    h1, h2 = get_smooth_cubic_bezier_handle_points(open_curve_corners)
    assert np.allclose(
        h1,
        np.array(
            [
                [1 / 5, 11 / 9, 13 / 45],
                [-7 / 5, 5 / 9, 64 / 45],
                [-3 / 5, -13 / 9, 91 / 45],
            ]
        ),
    )
    assert np.allclose(
        h2,
        np.array(
            [
                [-3 / 5, 13 / 9, 26 / 45],
                [-7 / 5, -5 / 9, 89 / 45],
                [1 / 5, -11 / 9, 68 / 45],
            ]
        ),
    )

    closed_curve_corners = np.array(
        [
            [1, 1, 0],
            [-1, 1, 1],
            [-1, -1, 2],
            [1, -1, 1],
            [1, 1, 0],
        ],
        dtype=ManimFloat,
    )
    h1, h2 = get_smooth_cubic_bezier_handle_points(closed_curve_corners)
    assert np.allclose(
        h1,
        np.array(
            [
                [1 / 2, 3 / 2, 0],
                [-3 / 2, 1 / 2, 3 / 2],
                [-1 / 2, -3 / 2, 2],
                [3 / 2, -1 / 2, 1 / 2],
            ]
        ),
    )
    assert np.allclose(
        h2,
        np.array(
            [
                [-1 / 2, 3 / 2, 1 / 2],
                [-3 / 2, -1 / 2, 2],
                [1 / 2, -3 / 2, 3 / 2],
                [3 / 2, 1 / 2, 0],
            ]
        ),
    )


def test_get_quadratic_approximation_of_cubic() -> None:
    C = np.array(
        [
            [-5, 2, 0],
            [-4, 2, 0],
            [-3, 2, 0],
            [-2, 2, 0],
            [-2, 2, 0],
            [-7 / 3, 4 / 3, 0],
            [-8 / 3, 2 / 3, 0],
            [-3, 0, 0],
            [-3, 0, 0],
            [-1 / 3, -1, 0],
            [7 / 3, -2, 0],
            [5, -3, 0],
        ]
    )
    a0, h0, h1, a1 = C[::4], C[1::4], C[2::4], C[3::4]

    Q = get_quadratic_approximation_of_cubic(a0, h0, h1, a1)
    assert np.allclose(
        Q,
        np.array(
            [
                [-5, 2, 0],
                [-17 / 4, 2, 0],
                [-7 / 2, 2, 0],
                [-7 / 2, 2, 0],
                [-11 / 4, 2, 0],
                [-2, 2, 0],
                [-2, 2, 0],
                [-9 / 4, 3 / 2, 0],
                [-5 / 2, 1, 0],
                [-5 / 2, 1, 0],
                [-11 / 4, 1 / 2, 0],
                [-3, 0, 0],
                [-3, 0, 0],
                [-1, -3 / 4, 0],
                [1, -3 / 2, 0],
                [1, -3 / 2, 0],
                [3, -9 / 4, 0],
                [5, -3, 0],
            ]
        ),
    )


def test_interpolate() -> None:
    """Test that :func:`interpolate` handles interpolation of both float and uint8 values."""
    start = 127.0
    end = 25.0
    alpha = 0.2
    val = interpolate(start, end, alpha)
    assert np.allclose(val, 106.6000000)

    start = np.array(127, dtype=np.uint8)
    end = np.array(25, dtype=np.uint8)
    alpha = 0.09739
    val = interpolate(start, end, alpha)
    assert np.allclose(val, np.array([117.06622]))


def test_is_closed_in_negative_space() -> None:
    """:func:`is_closed` must use ``abs`` in its relative tolerance.

    It hand-rolls ``np.allclose``; without ``abs`` on the reference term the
    tolerance ``atol + rtol * start`` goes negative once a start coordinate is
    below ``-1e-3``, so an exactly closed curve shifted into negative space was
    misclassified as open.
    """
    closed = np.array([[-5.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-5.0, 0.0, 0.0]])
    assert is_closed(closed)
    # A positive-space control and an open curve stay correct.
    assert is_closed(np.array([[5.0, 0.0, 0.0], [1.0, 2.0, 3.0], [5.0, 0.0, 0.0]]))
    assert not is_closed(
        np.array([[-5.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-5.0, 0.0, 1.0]])
    )


def test_interpolate_returns_an_immutable_end_itself_when_both_ends_are_it() -> None:
    class Holder:
        points = ArrayField(np.float64)

    holder = Holder()
    holder.points = np.random.default_rng(0).random((8, 3))
    frozen = holder.points
    assert interpolate(frozen, frozen, 0.3) is frozen
    assert interpolate(2.5, 2.5, 0.3) == 2.5


def test_interpolate_gives_a_new_array_for_a_writable_end() -> None:
    # A caller may change the result: it must not be the array it passed in.
    points = np.random.default_rng(0).random((8, 3))
    result = interpolate(points, points, 0.3)
    assert result is not points
    np.testing.assert_allclose(result, points)
    result[0, 0] = 99.0
    assert points[0, 0] != 99.0
    read_only = points.copy()
    read_only.flags.writeable = False  # can be made writable again: not frozen
    assert interpolate(read_only, read_only, 0.3) is not read_only


def test_interpolate_with_a_column_of_alphas_keeps_its_shape_for_equal_ends() -> None:
    point = np.array([1.0, 2.0, 3.0])
    result = interpolate(point, point, np.array([[0.25], [0.75]]))
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, [point, point])
