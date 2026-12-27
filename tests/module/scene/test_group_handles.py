"""Playing an animation on a temporary group should not regroup the scene."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    LEFT,
    ORIGIN,
    PI,
    RIGHT,
    UP,
    AnimationGroup,
    ChangeSpeed,
    Circle,
    Dot,
    FadeIn,
    FadeOut,
    FadeTransform,
    Graph,
    Group,
    Indicate,
    LaggedStart,
    ReplacementTransform,
    Rotate,
    Scene,
    Square,
    Succession,
    Transform,
    TransformMatchingShapes,
    Wait,
)

pytestmark = pytest.mark.usefixtures("dry_run")


@pytest.fixture
def graph() -> Graph:
    return Graph(
        [1, 2, 3], [(1, 2), (2, 3)], layout={1: 2 * LEFT, 2: ORIGIN, 3: 2 * RIGHT}
    )


def test_animate_vertices_keeps_graph_updater(graph: Graph) -> None:
    scene = Scene().add(graph)
    scene.play(Group(graph[1], graph[2]).animate.shift(UP), run_time=0.2)

    assert scene.mobjects == [graph]
    np.testing.assert_allclose(graph[1].get_center(), 2 * LEFT + UP)
    np.testing.assert_allclose(graph[2, 3].get_start(), UP, atol=1e-8)
    np.testing.assert_allclose(graph[2, 3].get_end(), 2 * RIGHT, atol=1e-8)


def test_animation_group_of_method_calls_keeps_parent() -> None:
    a, b, c = Square(), Dot(), Circle()
    parent = Group(a, b, c)
    scene = Scene().add(parent)
    scene.play(
        AnimationGroup(Group(a, b).animate.shift(UP), c.animate.shift(RIGHT)),
        run_time=0.2,
    )
    assert scene.mobjects == [parent]
    np.testing.assert_allclose(a.get_center(), UP)
    np.testing.assert_allclose(c.get_center(), RIGHT)


def test_animate_nested_handles_preserves_draw_order() -> None:
    a, b, c = Square(), Dot(), Circle()
    scene = Scene().add(a, b, c)
    scene.play(Group(c, Group(a)).animate.shift(RIGHT), run_time=0.2)

    assert scene.mobjects == [a, b, c]
    for mob in a, c:
        np.testing.assert_allclose(mob.get_center(), RIGHT)
    np.testing.assert_allclose(b.get_center(), ORIGIN)


def test_animate_handle_adds_only_missing_members() -> None:
    a, b, c = Square(), Dot(), Circle()
    original = Group(a, b)
    new = Group(Dot(), Square())
    scene = Scene().add(original)
    scene.play(Group(Group(a, c), new).animate.shift(UP), run_time=0.2)

    assert scene.mobjects == [original, c, new]
    assert original.submobjects == [a, b]
    for mob in a, c, new:
        np.testing.assert_allclose(mob.get_center(), UP)


def test_animate_new_group_keeps_it_whole() -> None:
    group = Group(Square(), Dot())
    scene = Scene()
    scene.play(group.animate.shift(UP), run_time=0.2)
    assert scene.mobjects == [group]


def test_animate_group_with_updater_keeps_group() -> None:
    a, b = Square(), Dot()
    scene = Scene().add(a, b)
    group = Group(a, b).add_updater(lambda m, dt: m.shift(dt * RIGHT))
    scene.play(group.animate.shift(UP), run_time=0.2)

    assert scene.mobjects == [group]
    before = group.get_center()
    scene.update_mobjects(1)
    np.testing.assert_allclose(group.get_center(), before + RIGHT)


def test_group_introduction_and_removal() -> None:
    a, b = Square(), Dot()
    scene = Scene()
    group = Group(a, b)
    scene.play(FadeIn(group), run_time=0.2)
    assert scene.mobjects == [group]
    scene.play(FadeOut(Group(a, b)), run_time=0.2)
    assert scene.mobjects == []


def test_animate_with_remover_removes_members() -> None:
    a, b, c = Square(), Dot(), Circle()
    scene = Scene().add(a, b, c)
    scene.play(Group(a, c).animate(remover=True).shift(RIGHT), run_time=0.2)
    assert scene.mobjects == [b]


def test_replace_temporary_group() -> None:
    a, b, target = Square(), Dot(), Circle()
    scene = Scene().add(a, b)
    scene.play(ReplacementTransform(Group(a, b), target), run_time=0.2)
    assert scene.mobjects == [target]


@pytest.mark.parametrize("compose", [AnimationGroup, LaggedStart, Succession])
def test_animation_composition_does_not_regroup_vertices(graph, compose):
    scene = Scene().add(graph)
    handle = Group(graph[1], graph[2])
    dot = Dot()
    scene.play(compose(handle.animate.shift(UP), FadeIn(dot)), run_time=0.3)
    assert scene.mobjects == [graph, dot]
    np.testing.assert_allclose(graph[2, 3].get_start(), UP, atol=1e-8)


@pytest.mark.parametrize("animation", [Rotate, Indicate, Transform])
def test_transform_keeps_parent_and_edges(graph, animation):
    scene = Scene().add(graph)
    handle = Group(graph[1], graph[2])
    if animation is Transform:
        anim = Transform(handle, handle.copy().shift(UP))
    elif animation is Rotate:
        anim = Rotate(handle, angle=PI / 2)
    else:
        anim = Indicate(handle)
    scene.play(anim, run_time=0.3)
    assert scene.mobjects == [graph]
    np.testing.assert_allclose(
        graph[2, 3].get_start(), graph[2].get_center(), atol=1e-8
    )


def test_nested_composition_registers_only_required_roots(graph):
    old, new, gone = Square(), Dot(), Circle()
    scene = Scene().add(graph, old, gone)
    scene.play(
        AnimationGroup(
            AnimationGroup(Group(graph[1], graph[2]).animate.shift(UP), Wait()),
            ReplacementTransform(Group(old), new),
            FadeOut(Group(gone)),
        ),
        run_time=0.3,
    )
    assert scene.mobjects == [graph, new]
    np.testing.assert_allclose(graph[2, 3].get_start(), UP, atol=1e-8)


@pytest.mark.parametrize("animation", [FadeTransform, TransformMatchingShapes])
def test_animation_that_cleans_up_its_own_group(animation):
    source, target = Square(), Circle()
    scene = Scene().add(source)
    scene.play(animation(source, target), run_time=0.2)
    assert scene.mobjects == [target]


def test_transform_that_adds_members_keeps_its_root():
    a = Square()
    scene = Scene().add(a)
    handle = Group(a)
    scene.play(Transform(handle, Group(Square(), Square().shift(UP))), run_time=0.2)
    assert scene.mobjects == [handle]
    assert len(handle) == 2


def test_change_speed_uses_the_wrapped_animations_for_registration(graph):
    before, after = Square(), Dot()
    scene = Scene().add(graph, before)
    animations = AnimationGroup(
        Group(graph[1], graph[2]).animate.shift(UP),
        ReplacementTransform(Group(before), after),
    )
    scene.play(ChangeSpeed(animations, speedinfo={0: 2}), run_time=0.3)
    assert scene.mobjects == [graph, after]
    np.testing.assert_allclose(graph[2, 3].get_start(), UP, atol=1e-8)


def test_explicit_animation_group_is_registered_as_given():
    a, b = Square(), Dot()
    scene = Scene().add(a, b)
    root = Group(a, b)
    scene.play(
        AnimationGroup(a.animate.shift(UP), b.animate.shift(RIGHT), group=root),
        run_time=0.2,
    )
    assert scene.mobjects == [root]
