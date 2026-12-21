from __future__ import annotations

import numpy as np

from manim import Circle, Square, VMobject
from manim.utils._path_points import path_anchors


def test_path_anchors_are_the_anchors_of_a_path() -> None:
    for path in (Square(), Circle(), VMobject()):
        np.testing.assert_array_equal(
            path_anchors(path.points), np.array(path.get_anchors()).reshape(-1, 3)
        )
    one = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(path_anchors(one), one)
