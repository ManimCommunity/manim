from __future__ import annotations

import numpy as np
import pytest

from manim import BLACK, ORIGIN, WHITE, PGroup, PMobject


def make_cloud(num_points: int) -> PMobject:
    """Points on the x-axis at 0, 1, 2, ..."""
    return PMobject().add_points([[x, 0, 0] for x in range(num_points)])


def make_group() -> PMobject:
    return PGroup(make_cloud(10), make_cloud(4))


def make_parent_with_child() -> PMobject:
    parent = make_cloud(10)
    parent.add(make_cloud(4))
    return parent


@pytest.mark.parametrize("make_family", [make_group, make_parent_with_child])
def test_thin_out_uses_the_points_of_each_cloud(make_family) -> None:
    large, small = make_family().thin_out(2).family_members_with_points()

    np.testing.assert_array_equal(large.points[:, 0], [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(small.points[:, 0], [0, 2])
    assert len(large.rgbas) == 5
    assert len(small.rgbas) == 2


@pytest.mark.parametrize("make_family", [make_group, make_parent_with_child])
def test_radial_gradient_uses_the_points_of_each_cloud(make_family) -> None:
    family = make_family().set_colors_by_radial_gradient(
        center=ORIGIN, radius=10, inner_color=WHITE, outer_color=BLACK
    )
    large, small = family.family_members_with_points()

    # The red channel falls from 1 at the center to 0 at the radius.
    np.testing.assert_allclose(large.rgbas[:, 0], 1 - np.arange(10) / 10)
    np.testing.assert_allclose(small.rgbas[:, 0], 1 - np.arange(4) / 10)
