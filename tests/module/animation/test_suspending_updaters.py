"""Animations leave it to the user to suspend the updaters of their mobjects."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    PI,
    RIGHT,
    UP,
    AddEdges,
    AnimationGroup,
    ApplyMethod,
    Create,
    Dot,
    FadeIn,
    Graph,
    LaggedStart,
    MoveAlongPath,
    Rotate,
    Scene,
    Square,
    Succession,
    ValueTracker,
    always_redraw,
    always_rotate,
    config,
)

ANIMATIONS = [
    Rotate,
    Create,
    FadeIn,
    lambda square: square.animate.set_opacity(0.5),
    lambda square: ApplyMethod(square.scale, 2),
    lambda square: MoveAlongPath(square, Square()),
    lambda square: AnimationGroup(Rotate(square)),
    lambda square: LaggedStart(Create(square)),
    lambda square: Succession(Create(square), Rotate(square)),
]


@pytest.fixture
def scene(dry_run):
    return Scene()


@pytest.fixture
def square(scene):
    square = Square()
    square.updated = 0.0

    def count(mobject, dt):
        square.updated += dt

    square.add_updater(count)
    scene.add(square)
    return square


@pytest.mark.parametrize("animation", ANIMATIONS)
def test_updaters_run_during_an_animation(scene, square, animation):
    scene.play(animation(square), run_time=1)
    assert square.updated == pytest.approx(1, abs=0.1)
    assert not square.updating_suspended


@pytest.mark.parametrize("animation", ANIMATIONS)
def test_suspended_updaters_do_not_run_until_they_are_resumed(scene, square, animation):
    square.suspend_updating()
    scene.play(animation(square), run_time=1)
    assert square.updated == 0
    assert square.updating_suspended

    square.resume_updating()
    scene.wait(1)
    assert square.updated == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("suspend", [False, True])
def test_updaters_can_undo_an_animation(scene, suspend):
    size = ValueTracker(2)
    square = always_redraw(lambda: Square(side_length=size.get_value()))
    widths = []
    scene.add_updater(lambda dt: widths.append(square.width))
    scene.add(square)
    if suspend:
        square.suspend_updating()
    scene.play(square.animate.scale(2))
    assert max(widths) == pytest.approx(4 if suspend else 2, abs=0.1)
    square.resume_updating()
    assert square.width == pytest.approx(2)


@pytest.mark.parametrize(
    "animation",
    [
        lambda square: square.animate.shift([1, 0, 0]),
        FadeIn,
        lambda square: AnimationGroup(FadeIn(square)),
    ],
)
def test_small_changes_of_updaters_do_not_add_up_during_an_animation(scene, animation):
    square = always_rotate(Square(), rate=0.5)
    scene.add(square)
    angles = []

    def look(dt):
        x, y, _ = square.get_vertices()[0] - square.get_center()
        angles.append(np.arctan2(y, x) - PI / 4)

    scene.add_updater(look)
    scene.play(animation(square))
    step = 0.5 / config.frame_rate
    # Each step of the animation starts from the state at the beginning.
    np.testing.assert_allclose(angles[1:], step)

    angles.clear()
    scene.wait(0.5)
    np.testing.assert_allclose(np.diff(angles), step)


def test_updaters_that_set_a_state_work_during_an_animation(scene):
    dot, square = Dot(), Square()
    square.add_updater(lambda mobject: mobject.next_to(dot, RIGHT))
    scene.add(dot, square)
    scene.play(FadeIn(square), dot.animate.shift(UP))
    assert square.get_y() == pytest.approx(1)


@pytest.mark.parametrize("suspended", [False, True])
def test_add_edges_suspends_the_updater_of_the_graph(scene, suspended):
    graph = Graph([1, 2], [], layout={1: [-1, 0, 0], 2: [1, 0, 0]})
    scene.add(graph)
    if suspended:
        graph.suspend_updating()
    animation = AddEdges(graph, (1, 2))
    lengths = []
    scene.add_updater(lambda dt: lengths.append(graph.edges[1, 2].width))
    scene.play(animation)
    assert lengths[0] == pytest.approx(0)
    assert lengths == sorted(lengths)
    assert graph.updating_suspended == suspended

    graph.resume_updating()
    graph[2].shift([1, 0, 0])
    graph.update()
    assert graph.edges[1, 2].width == pytest.approx(3)


def test_suspend_mobject_updating_is_not_an_argument():
    with pytest.raises(TypeError, match="suspend_mobject_updating"):
        Create(Square(), suspend_mobject_updating=False)
