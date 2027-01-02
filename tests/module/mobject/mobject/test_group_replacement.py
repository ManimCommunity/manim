"""Animations that replace each family member's own drawing."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from manim import RIGHT, Cube, Graph, Group, Rotating, Square, Tetrahedron


@pytest.mark.parametrize(
    "build",
    [
        Cube,
        Tetrahedron,
        lambda: Graph([1, 2], [(1, 2)], layout={1: -RIGHT, 2: RIGHT}),
        lambda: Group(Group(Square())),
    ],
    ids=["cube", "tetrahedron", "graph", "nested"],
)
def test_group_members_restore_and_rotate(build: Callable[[], Group]) -> None:
    group = build()
    before = group.get_all_points()
    group.save_state().shift(RIGHT).restore()
    np.testing.assert_allclose(group.get_all_points(), before, atol=1e-12)

    animation = Rotating(group)
    animation.begin()
    animation.interpolate(0.25)
    assert not np.allclose(group.get_all_points(), before)
    animation.interpolate(1)
    animation.finish()
    np.testing.assert_allclose(group.get_all_points(), before, atol=1e-12)
