from __future__ import annotations

import numpy as np
import pytest

from manim import UP, Circle, Group, SmoothedVectorizedHomotopy, Sphere, Square


def test_smoothed_homotopy_checks_the_paths_in_a_group() -> None:
    def move_up(x: float, y: float, z: float, t: float) -> tuple[float, float, float]:
        return x, y + t, z

    group = Group(Circle(), Group(Square()))
    anim = SmoothedVectorizedHomotopy(move_up, group)
    anim.begin()
    anim.finish()
    np.testing.assert_allclose(group.get_center(), UP, atol=1e-8)
    group.add(Sphere())
    with pytest.raises(TypeError, match="only works for paths"):
        SmoothedVectorizedHomotopy(move_up, group)
