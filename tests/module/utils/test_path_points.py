from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from manim import BLUE, RED, VMobject
from manim.renderer.extract import snapshot
from manim.utils._path_points import end_corner, start_corner

if TYPE_CHECKING:
    from collections.abc import Callable

    from manim.typing import Point3D


@pytest.mark.parametrize("corner", [start_corner, end_corner])
def test_a_path_without_points_has_no_corners(
    corner: Callable[[Point3D], Point3D],
) -> None:
    with pytest.raises(ValueError, match="no corners"):
        corner(np.zeros((0, 3)))


def test_an_empty_shaded_path_with_a_gradient_still_has_a_snapshot() -> None:
    # Extraction asks for the corners only of paths with points.
    path = VMobject().set_fill([RED, BLUE], opacity=1)
    path.set_shade_in_3d(True)
    assert snapshot(path) is not None
