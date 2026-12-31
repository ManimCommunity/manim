from __future__ import annotations

import pytest

from manim import (
    RIGHT,
    AddEdges,
    AddVertices,
    Create,
    DiGraph,
    FadeIn,
    FadeOut,
    Graph,
    RemoveEdges,
    RemoveVertices,
    Scene,
    Succession,
    Uncreate,
    tempconfig,
)


@pytest.fixture
def scene():
    with tempconfig({"dry_run": True, "quality": "low_quality"}):
        yield Scene()


@pytest.fixture
def graph():
    return Graph([1, 2, 3], [(1, 2), (2, 3)])


def assert_contains(graph, vertices, edges):
    assert set(graph.vertices) == set(graph._graph.nodes) == vertices
    assert set(graph.edges) == set(graph._graph.edges) == edges
    assert set(graph.submobjects) == {*graph.vertices.values(), *graph.edges.values()}


def test_only_the_graph_is_left_in_the_scene(scene, graph):
    scene.add(graph)

    scene.play(AddVertices(graph, 4, scene=scene))
    assert_contains(graph, {1, 2, 3, 4}, {(1, 2), (2, 3)})
    assert scene.mobjects == [graph]

    scene.play(RemoveVertices(graph, 2, scene=scene))
    assert_contains(graph, {1, 3, 4}, set())
    assert scene.mobjects == [graph]

    scene.play(AddEdges(graph, (1, 3), (3, 5)))
    assert_contains(graph, {1, 3, 4, 5}, {(1, 3), (3, 5)})
    assert scene.mobjects == [graph]

    scene.play(RemoveEdges(graph, (1, 3), scene=scene))
    assert_contains(graph, {1, 3, 4, 5}, {(3, 5)})
    assert scene.mobjects == [graph]


def test_directed_graph(scene):
    graph = DiGraph([1, 2, 3], [(1, 2), (2, 3), (3, 1)])
    scene.add(graph)

    scene.play(AddVertices(graph, 4, scene=scene))
    scene.play(RemoveEdges(graph, (1, 2), scene=scene))
    assert_contains(graph, {1, 2, 3, 4}, {(2, 3), (3, 1)})

    scene.play(RemoveVertices(graph, 1, scene=scene))
    assert_contains(graph, {2, 3, 4}, {(2, 3)})
    assert scene.mobjects == [graph]


def test_vertices_are_added_when_the_animation_ends(scene, graph):
    scene.add(graph)
    animation = AddVertices(graph, 4, scene=scene)
    assert 4 not in graph.vertices
    scene.play(Succession(animation))
    assert 4 in graph.vertices


@pytest.mark.parametrize(
    ("animation_class", "removed"),
    [(RemoveVertices, [2]), (RemoveEdges, [(1, 2)])],
)
def test_removed_mobjects_are_shown_while_they_disappear(
    scene, graph, animation_class, removed
):
    scene.add(graph)
    animation = animation_class(graph, *removed, scene=scene)
    disappearing = [anim.mobject for anim in animation.animations]
    assert disappearing

    scene.compile_animation_data(animation)
    scene.begin_animations()
    shown = scene.get_mobject_family_members()
    assert all(mobject in shown for mobject in disappearing)


def test_arguments_are_passed_to_the_animation_of_each_mobject(scene, graph):
    added = AddVertices(
        graph, 4, 5, animation=FadeIn, shift=RIGHT, run_time=3, scene=scene
    )
    assert [type(anim) for anim in added.animations] == [FadeIn, FadeIn]
    assert [anim.run_time for anim in added.animations] == [3, 3]
    assert added.run_time == 3

    removed = RemoveVertices(
        graph, 1, animation=FadeOut, shift=RIGHT, run_time=2, scene=scene
    )
    assert {type(anim) for anim in removed.animations} == {FadeOut}
    assert removed.run_time == 2


def test_default_animations(scene, graph):
    assert type(AddVertices(graph, 4, scene=scene).animations[0]) is Create
    assert type(AddEdges(graph, (1, 3)).animations[0]) is Create
    assert type(RemoveEdges(graph, (1, 3), scene=scene).animations[0]) is Uncreate
    assert type(RemoveVertices(graph, 1, scene=scene).animations[0]) is Uncreate


def test_options_of_added_mobjects(scene, graph):
    scene.add(graph)
    scene.play(
        AddVertices(
            graph, 4, positions={4: RIGHT}, vertex_config={"radius": 1}, scene=scene
        )
    )
    assert graph[4].radius == 1
    assert graph[4].get_center() == pytest.approx(RIGHT)

    scene.play(
        AddEdges(
            graph,
            (4, 5),
            edge_config={"stroke_width": 7},
            vertex_options={"positions": {5: 2 * RIGHT}},
        )
    )
    assert graph.edges[(4, 5)].stroke_width == 7
    assert graph[5].get_center() == pytest.approx(2 * RIGHT)
