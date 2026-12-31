from manim import RIGHT, UP, Dot, LinearTransformationScene, Vector, VGroup

__module_test__ = "vector_space_scene"


def test_ghost_vectors_len_and_types():
    scene = LinearTransformationScene()
    scene.leave_ghost_vectors = True

    # prepare vectors (they require a vmobject as their target)
    v1, v2 = Vector(RIGHT), Vector(RIGHT)
    v1.target, v2.target = Vector(UP), Vector(UP)

    # ghost_vector addition is in this method
    scene.get_piece_movement((v1, v2))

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
