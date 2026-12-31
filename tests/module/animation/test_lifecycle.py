"""What ``__init__``, ``begin``, ``interpolate`` and ``finish`` do.

``__init__`` stores the arguments, ``begin`` reads the state from which the animation
starts, ``interpolate`` shows a state and ``finish`` cleans up.
"""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    PI,
    RIGHT,
    UP,
    AddEdges,
    AddTextLetterByLetter,
    Animation,
    AnimationGroup,
    ApplyWave,
    Broadcast,
    ChangeDecimalToValue,
    ChangeSpeed,
    Circle,
    Circumscribe,
    Create,
    CreateManimBanner,
    DecimalNumber,
    Dot,
    DrawBorderThenFill,
    FadeIn,
    FadeOut,
    FadeTransform,
    FadeTransformPieces,
    Flash,
    Graph,
    GrowArrow,
    GrowFromCenter,
    GrowFromEdge,
    Homotopy,
    Indicate,
    LaggedStart,
    MaintainPositionRelativeTo,
    ManimBanner,
    MoveAlongPath,
    PhaseFlow,
    RemoveEdges,
    RemoveTextLetterByLetter,
    RemoveVertices,
    ReplacementTransform,
    Rotate,
    Rotating,
    Scene,
    ShowIncreasingSubsets,
    ShowPassingFlash,
    ShowPassingFlashWithThinningStrokeWidth,
    ShowSubmobjectsOneByOne,
    Smooth,
    SpinInFromNothing,
    SpiralIn,
    Square,
    Succession,
    Text,
    Transform,
    TransformMatchingShapes,
    TypeWithCursor,
    Uncreate,
    UpdateFromFunc,
    Vector,
    VGroup,
    Wait,
    Wiggle,
    Write,
    linear,
    there_and_back,
    turn_animation_into_updater,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


def pair():
    return VGroup(
        Square(fill_opacity=0.5).shift(RIGHT), Circle(fill_opacity=0.7).shift(UP)
    )


def look(*mobjects):
    """The points and opacities of the mobjects, and which parts they have."""
    return [
        (
            id(part),
            part.points.tolist(),
            getattr(part, "fill_opacity", None),
            getattr(part, "stroke_opacity", None),
        )
        for mobject in mobjects
        for part in mobject.get_family()
    ]


ANIMATIONS = [
    lambda pair, scene: AddTextLetterByLetter(pair),
    lambda pair, scene: AnimationGroup(FadeIn(pair[0]), Create(pair[1])),
    lambda pair, scene: ApplyWave(pair),
    lambda pair, scene: Broadcast(pair[0], scene=scene),
    lambda pair, scene: Circumscribe(pair, scene=scene),
    lambda pair, scene: Create(pair),
    lambda pair, scene: DrawBorderThenFill(pair),
    lambda pair, scene: FadeIn(pair, shift=UP),
    lambda pair, scene: FadeOut(pair, target_position=UP),
    lambda pair, scene: FadeTransform(pair, Square(), scene=scene),
    lambda pair, scene: Flash(pair, scene=scene),
    lambda pair, scene: GrowFromCenter(pair),
    lambda pair, scene: Homotopy(lambda x, y, z, t: (x + 1, y, z), pair),
    lambda pair, scene: Indicate(pair),
    lambda pair, scene: LaggedStart(FadeIn(pair[0]), FadeIn(pair[1]), lag_ratio=0.5),
    lambda pair, scene: MoveAlongPath(pair, Circle()),
    lambda pair, scene: PhaseFlow(lambda p: p, pair),
    lambda pair, scene: RemoveTextLetterByLetter(pair),
    lambda pair, scene: ReplacementTransform(pair, Square(), scene=scene),
    lambda pair, scene: Rotate(pair, PI / 3),
    lambda pair, scene: Rotating(pair),
    lambda pair, scene: ShowIncreasingSubsets(pair),
    lambda pair, scene: ShowPassingFlash(pair[0]),
    lambda pair, scene: ShowPassingFlashWithThinningStrokeWidth(pair[0], scene=scene),
    lambda pair, scene: ShowSubmobjectsOneByOne(pair),
    lambda pair, scene: Smooth(FadeIn(pair)),
    lambda pair, scene: SpinInFromNothing(pair),
    lambda pair, scene: SpiralIn(pair),
    lambda pair, scene: Succession(FadeIn(pair[0]), FadeIn(pair[1])),
    lambda pair, scene: Transform(pair, pair.copy().shift(RIGHT)),
    lambda pair, scene: TransformMatchingShapes(pair, VGroup(Square()), scene=scene),
    lambda pair, scene: Uncreate(pair),
    lambda pair, scene: UpdateFromFunc(pair, lambda m: m.shift(RIGHT)),
    lambda pair, scene: Wiggle(pair),
    lambda pair, scene: Write(pair),
    lambda pair, scene: pair.animate.shift(RIGHT).set_opacity(0),
]


# __init__


@pytest.mark.parametrize("make", ANIMATIONS)
def test_creating_an_animation_changes_nothing(scene, make):
    mobject = pair()
    scene.add(mobject)
    mobject.save_state()
    for part in mobject:
        part.save_state()
    saved = [part.saved_state for part in mobject.get_family()[:3]]
    before = look(mobject)
    make(mobject, scene)
    assert look(mobject) == before
    assert [part.saved_state for part in mobject.get_family()[:3]] == saved
    assert scene.mobjects == [mobject]


@pytest.mark.parametrize(
    "make",
    [
        lambda graph, scene: AddEdges(graph, (1, 3), (3, 4)),
        lambda graph, scene: RemoveEdges(graph, (1, 2), scene=scene),
        lambda graph, scene: RemoveVertices(graph, 2, scene=scene),
    ],
)
def test_a_graph_changes_when_the_animation_begins(scene, make):
    graph = Graph([1, 2, 3], [(1, 2), (2, 3)])
    scene.add(graph)
    before = look(graph), list(graph.vertices), list(graph.edges), graph._graph.edges
    animation = make(graph, scene)
    assert before == (
        look(graph),
        list(graph.vertices),
        list(graph.edges),
        graph._graph.edges,
    )
    animation.begin()
    assert list(graph.edges) != before[2]


def test_all_mobjects_of_removed_vertices_are_animated_once(scene):
    graph = Graph([1, 2, 3], [(1, 2), (2, 3), (1, 3)])
    expected = [
        graph.edges[(1, 2)],
        graph.edges[(1, 3)],
        graph.vertices[1],
        graph.edges[(2, 3)],
        graph.vertices[2],
    ]
    animation = RemoveVertices(graph, 1, 2, scene=scene)
    assert animation.removed_mobjects.submobjects == expected


@pytest.mark.parametrize(
    "make",
    [
        lambda graph: RemoveVertices(graph, 7, scene=None),
        lambda graph: RemoveEdges(graph, (1, 7), scene=None),
    ],
)
def test_unknown_parts_of_a_graph_are_rejected_at_once(make):
    with pytest.raises(ValueError, match="does not contain"):
        make(Graph([1, 2], [(1, 2)]))


def test_an_animation_that_is_not_played_does_not_block_change_speed(scene):
    speeds = {0.5: 2}
    ChangeSpeed(Wait(), speeds)
    assert speeds == {0.5: 2}
    assert not ChangeSpeed.is_changing_dt
    scene.play(Succession(ChangeSpeed(Wait(), {1: 1}), ChangeSpeed(Wait(), {1: 1})))
    assert not ChangeSpeed.is_changing_dt


def test_only_one_change_of_speed_at_a_time(scene):
    group = AnimationGroup(ChangeSpeed(Wait(), {1: 1}), ChangeSpeed(Wait(), {1: 1}))
    try:
        with pytest.raises(AssertionError, match="Only one animation at a time"):
            group.begin()
    finally:
        ChangeSpeed.is_changing_dt = False


# begin


@pytest.mark.parametrize("make", ANIMATIONS)
def test_begin_does_not_show_the_first_step(scene, make):
    mobject = pair()
    scene.add(mobject)
    animation = make(mobject, scene)
    animation = animation if isinstance(animation, Animation) else animation.build()
    # Transform can add points and submobjects without changing the look.
    box = [mobject.get_corner(d) for d in (UP + RIGHT, -UP - RIGHT)]
    opacities = [part.get_fill_opacity() for part in mobject[:2]]
    animation.begin()
    np.testing.assert_allclose(
        [mobject.get_corner(d) for d in (UP + RIGHT, -UP - RIGHT)], box, atol=1e-9
    )
    assert [part.get_fill_opacity() for part in mobject[:2]] == opacities


MOVED = [
    (lambda square: GrowFromCenter(square), 0),
    (lambda square: GrowFromEdge(square, RIGHT), 1),
    (lambda square: SpinInFromNothing(square), 0),
    (lambda square: Rotate(square, PI / 2), 0),
    (lambda square: SpiralIn(VGroup(square)), 0),
]


@pytest.mark.parametrize(("make", "offset"), MOVED)
def test_the_start_is_read_when_the_turn_of_the_animation_comes(scene, make, offset):
    square = Square()
    scene.add(square)
    animation = make(square)
    square.shift(3 * RIGHT)
    animation.begin()
    animation.interpolate(0)
    if not isinstance(animation, Rotate):
        assert square.get_x() == pytest.approx(3 + offset)
    animation.interpolate(0.5)
    assert square.get_x() == pytest.approx(3 + offset / 2)
    animation.interpolate(1)
    assert square.get_x() == pytest.approx(3)


def test_a_rotation_after_a_movement(scene):
    square = Square()
    scene.add(square)
    scene.play(Succession(Transform(square, Square().shift(RIGHT)), Rotate(square)))
    assert square.get_center() == pytest.approx(RIGHT)


def test_a_rotation_keeps_its_own_path_and_point():
    def path(start, end, alpha):
        return end

    square = Square()
    animation = Rotate(square, PI, path_func=path)
    animation.begin()
    assert animation.path_func is path
    animation = Rotate(square, PI, about_point=RIGHT)
    animation.begin()
    animation.interpolate(1)
    assert square.get_center() == pytest.approx(2 * RIGHT)


def test_other_values_are_read_when_the_animation_begins(scene):
    number = DecimalNumber(1)
    count = ChangeDecimalToValue(number, 10)
    number.set_value(4)
    count.begin()
    count.interpolate(0.5)
    assert number.get_value() == 7

    arrow = Vector(UP)
    grow = GrowArrow(arrow)
    arrow.shift(RIGHT)
    grow.begin()
    grow.interpolate(0)
    assert arrow.get_center() == pytest.approx(RIGHT)

    dot, tracked = Dot(), Dot()
    follow = MaintainPositionRelativeTo(dot, tracked)
    dot.shift(UP)
    follow.begin()
    tracked.shift(RIGHT)
    follow.interpolate(1)
    assert dot.get_center() == pytest.approx(RIGHT + UP)

    fading, goal = Square(), Dot()
    fade = FadeOut(fading, target_position=goal)
    goal.shift(2 * UP)
    fade.begin()
    fade.interpolate(1)
    assert fading.get_center() == pytest.approx(2 * UP)


def test_a_wave_moves_with_its_mobject():
    square, moved = Square(), Square()
    waves = ApplyWave(square), ApplyWave(moved)
    moved.shift(5 * RIGHT)
    for wave in waves:
        wave.begin()
        wave.interpolate(0.4)
    assert square.points[:, 1].max() > 1.01
    np.testing.assert_allclose(moved.points, square.points + 5 * RIGHT)


@pytest.mark.parametrize(
    "make",
    [
        lambda square, scene: Flash(square, scene=scene),
        lambda square, scene: Circumscribe(square, scene=scene),
        lambda square, scene: Circumscribe(square, Circle, True, scene=scene),
        lambda square, scene: ShowPassingFlashWithThinningStrokeWidth(
            square, scene=scene
        ),
    ],
)
def test_helpers_are_placed_where_the_mobject_is(scene, make):
    square = Square()
    scene.add(square)
    animation = make(square, scene)
    square.shift(3 * RIGHT)
    animation.begin()
    helpers = VGroup(*scene.mobjects[1:])
    assert helpers.get_center() == pytest.approx(3 * RIGHT, abs=1e-2)


# interpolate


def test_a_group_shows_the_start_of_all_its_animations_first(scene):
    calls = []

    class Records(Animation):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def begin(self):
            calls.append((self.name, "begin"))

        def interpolate(self, alpha):
            calls.append((self.name, alpha))

        def finish(self):
            calls.append((self.name, "finish"))

    group = AnimationGroup(Records("a"), Records("b"), lag_ratio=1)
    group.begin()
    assert calls == [("a", "begin"), ("b", "begin")]
    group.interpolate(0.25)
    assert calls[2:] == [("a", 0), ("b", 0), ("a", 0.5)]

    calls.clear()
    succession = Succession(Records("a"), Records("b"))
    succession.begin()
    assert calls == [("a", "begin")]
    succession.interpolate(0.75)
    assert calls[1:] == [
        ("a", 0),
        ("a", 1),
        ("a", "finish"),
        ("b", "begin"),
        ("b", 0),
        ("b", 0.5),
    ]


@pytest.mark.parametrize("group", [LaggedStart, Succession])
def test_a_group_can_be_played_again(scene, group):
    squares = VGroup(Square(), Square())
    scene.add(squares)
    animation = group(*(FadeIn(square) for square in squares), lag_ratio=1)
    seen = []
    scene.add_updater(lambda dt: seen.append(squares[1].get_stroke_opacity()))
    scene.play(animation, rate_func=linear)
    first = seen.copy()
    seen.clear()
    scene.play(animation, rate_func=linear)
    assert seen == first
    assert (min(seen), max(seen)) == pytest.approx((0, 1), abs=0.1)


def test_showing_one_by_one_can_go_back(scene):
    parts = VGroup(*(Square() for _ in range(3)))
    animation = ShowSubmobjectsOneByOne(parts)
    animation.begin()
    for alpha, shown in [(0, []), (1, [2]), (0.5, [1]), (0.1, [0]), (0, [])]:
        animation.interpolate(alpha)
        opacities = [part.get_stroke_opacity() for part in parts]
        assert [i for i, opacity in enumerate(opacities) if opacity] == shown


def test_a_phase_flow_can_be_played_again(scene):
    dot = Dot().shift(RIGHT)
    animation = PhaseFlow(lambda p: RIGHT, dot)
    for expected in (2, 3):
        scene.play(animation)
        assert dot.get_x() == pytest.approx(expected)


def test_a_turned_animation_shows_its_start_at_once():
    square = Square()
    turn_animation_into_updater(FadeIn(square), delay=1)
    assert square.get_stroke_opacity() == 0


def test_a_banner_can_be_created_later(scene):
    banner = ManimBanner()
    scene.add(banner)
    before = banner.shapes.get_center()
    scene.play(Succession(Wait(0.1), CreateManimBanner(banner)))
    assert banner.shapes.get_center() == pytest.approx(before)


def test_typing_with_a_cursor(scene):
    text, cursor = Text("abc"), Square()
    scene.add(text)
    scene.play(TypeWithCursor(text, cursor))
    assert [letter.get_fill_opacity() for letter in text[:3]] == [1, 1, 1]
    assert cursor in text.submobjects


# finish


@pytest.mark.parametrize("make", [FadeTransform, FadeTransformPieces])
def test_a_fade_transform_restores_the_source_and_keeps_its_saved_state(scene, make):
    source, target = pair(), VGroup(Square(), Dot())
    source.save_state()
    saved = source.saved_state
    scene.add(source)
    animation = make(source, target, scene=scene)
    source.shift(RIGHT)
    target.shift(3 * UP)
    center = source.get_center()
    scene.play(animation)
    assert source.get_center() == pytest.approx(center)
    assert [part.get_fill_opacity() for part in source[:2]] == [0.5, 0.7]
    assert source.saved_state is saved
    assert scene.mobjects == [target]


def test_finish_does_not_set_the_final_state(scene):
    square = Square()
    scene.add(square)
    scene.play(
        AnimationGroup(FadeIn(square), square.animate.shift(RIGHT)),
        rate_func=there_and_back,
    )
    assert square.get_x() == 0
