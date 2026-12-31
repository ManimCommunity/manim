"""The animated helpers of VectorScene."""

from __future__ import annotations

import pytest

from manim import RIGHT, UP, Arrow, Square, Vector, VectorScene


@pytest.fixture
def scene(dry_run):
    scene = VectorScene()
    scene.add(Square())
    return scene


@pytest.mark.parametrize("vector", [[1, 1], [1, 1, 0], Arrow(RIGHT, 2 * RIGHT + UP)])
def test_show_ghost_movement_leaves_nothing_behind(scene, vector):
    before = list(scene.mobjects)
    scene.show_ghost_movement(vector)
    assert scene.mobjects == before


def test_coords_to_vector_shows_the_vector(scene):
    before = list(scene.mobjects)
    scene.coords_to_vector([2, 1], clean_up=False)
    [arrow] = [mobject for mobject in scene.mobjects if isinstance(mobject, Vector)]
    assert arrow.get_end() == pytest.approx([2, 1, 0])
    assert before[0] in scene.mobjects


def test_coords_to_vector_cleans_up(scene):
    before = list(scene.mobjects)
    scene.coords_to_vector([2, 1])
    assert scene.mobjects == before
