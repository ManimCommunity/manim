import numpy as np
import pytest

from manim import (
    RIGHT,
    UP,
    Circle,
    Dot,
    LinearTransformationScene,
    Square,
    Vector,
    VGroup,
)

__module_test__ = "vector_space_scene"


def test_ghost_vectors_len_and_types():
    scene = LinearTransformationScene()
    scene.leave_ghost_vectors = True

    # ghost_vector addition is in this method
    scene.get_piece_movement((Vector(RIGHT), Vector(RIGHT)), (Vector(UP), Vector(UP)))

    ghosts = scene.get_ghost_vectors()
    assert len(ghosts) == 1
    # check if there are two vectors in the ghost vector VGroup
    assert len(ghosts[0]) == 2

    # check types of ghost vectors
    assert isinstance(ghosts, VGroup)
    assert isinstance(ghosts[0], VGroup)
    assert all(isinstance(x, Vector) for x in ghosts[0])


def test_moving_mobjects_survive_plays(dry_run: None) -> None:
    # Scene used to replace moving_mobjects at the start of every play.
    class Moving(LinearTransformationScene):
        def construct(self):
            vector = Vector([1, 0])
            self.add_moving_mobject(vector, target_mobject=Vector([0, 1]))
            self.wait(0.1)
            self.moving = list(self.moving_mobjects)

    scene = Moving()
    scene.render()
    assert [type(mobject) for mobject in scene.moving] == [Vector]


def test_everything_moves_with_the_transformation(dry_run: None) -> None:
    class Moves(LinearTransformationScene):
        def construct(self):
            self.vector = self.add_vector([1, 2], animate=False)
            self.label = self.add_transformable_label(self.vector, "v", new_label="w")
            self.dot, self.square = Dot([1, 0, 0]), Square(1).shift(UP)
            self.add(self.dot, self.square)
            self.add_moving_mobject(self.dot)
            self.add_moving_mobject(self.square, target_mobject=Circle(2))
            for _ in range(2):
                self.apply_matrix([[2, 0], [0, 1]], run_time=0.2)
                self.apply_matrix([[1, 0], [0, 2]], run_time=0.2)

    scene = Moves()
    scene.render()
    np.testing.assert_allclose(scene.vector.get_end(), [4, 8, 0], atol=1e-6)
    np.testing.assert_allclose(scene.dot.get_center(), [4, 0, 0], atol=1e-6)
    np.testing.assert_allclose(scene.square.get_center(), [0, 4, 0], atol=1e-6)
    # The square became a circle.
    assert scene.square.width == pytest.approx(4)
    # The label stays next to the middle of its vector.
    assert np.linalg.norm(scene.label.get_center() - scene.vector.get_center()) < 1


def test_ghosts_are_drawn_below_everything_that_moves(dry_run: None) -> None:
    class Ghosts(LinearTransformationScene):
        def construct(self):
            self.add_vector([1, 2])
            self.add_moving_mobject(Dot())
            self.apply_matrix([[1, 1], [0, 1]])

    scene = Ghosts(leave_ghost_vectors=True)
    scene.render()
    ghosts = [scene.mobjects.index(ghost) for ghost in scene.get_ghost_vectors()]
    moved = [
        scene.mobjects.index(mobject)
        for mobject in (*scene.moving_vectors, *scene.moving_mobjects)
    ]
    assert len(ghosts) == 2
    assert max(ghosts) < min(moved)


def test_lock_in_faded_grid_keeps_a_faded_plane(dry_run: None) -> None:
    from manim import NumberPlane, VectorScene

    scene = VectorScene()
    vector = Vector(RIGHT)
    scene.add(vector)
    plane = scene.lock_in_faded_grid()
    assert isinstance(plane, NumberPlane)
    drawn = scene.get_mobject_family_members()
    assert plane.background_lines in drawn
    # Review of #5177 (GniLudio): what the scene showed stays, under the grid.
    assert drawn.index(vector) < drawn.index(plane.background_lines)
