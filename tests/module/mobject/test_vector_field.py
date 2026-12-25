from __future__ import annotations

import numpy as np
import pytest

from manim import BLUE, ORIGIN, ArrowVectorField


def _nan_at_origin(pos):
    return pos if pos.any() else np.full(3, np.nan)


def _inf_at_origin(pos):
    return pos if pos.any() else np.array([np.inf, 0.0, 0.0])


@pytest.mark.parametrize("func", [_nan_at_origin, _inf_at_origin])
@pytest.mark.parametrize("kwargs", [{}, {"color": BLUE}])
def test_arrow_vector_field_with_undefined_value(func, kwargs):
    with pytest.warns(UserWarning, match="non-finite value"):
        field = ArrowVectorField(func, x_range=[-1, 1, 1], y_range=[-1, 1, 1], **kwargs)

    assert len(field) == 9
    assert np.isfinite(field.get_all_points()).all()

    vector_at_origin = field[4]
    np.testing.assert_array_equal(vector_at_origin.get_start(), ORIGIN)
    np.testing.assert_array_equal(vector_at_origin.get_end(), ORIGIN)


@pytest.mark.parametrize(
    ("options", "three_d"),
    [({}, False), ({"three_dimensions": True}, True), ({"z_range": [-1, 1, 1]}, True)],
)
def test_stream_lines_know_whether_they_are_three_dimensional(
    options: dict[str, bool | list[int]], three_d: bool
) -> None:
    # Review of #5178 (GniLudio): taken from the constructor's arguments.
    from manim import StreamLines

    lines = StreamLines(
        lambda p: np.array([1.0, 0.0, 0.0]),
        x_range=[-1, 1, 1],
        y_range=[-1, 1, 1],
        **options,
    )
    assert lines._is_3d() is three_d
