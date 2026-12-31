"""Only a MobjectAnimation is tied to a mobject. The base class does nothing."""

from __future__ import annotations

import pytest

from manim import (
    PI,
    RIGHT,
    UP,
    Add,
    AddEdges,
    AddVertices,
    Animation,
    AnimationGroup,
    Broadcast,
    ChangeSpeed,
    Circle,
    Create,
    Dot,
    FadeIn,
    Flash,
    FocusOn,
    Graph,
    LaggedAnimation,
    LaggedStart,
    MobjectAnimation,
    Remove,
    RemoveEdges,
    RemoveVertices,
    Rotating,
    Scene,
    ShowPassingFlashWithThinningStrokeWidth,
    Smooth,
    Square,
    Succession,
    Transform,
    TransformMatchingShapes,
    UpdateFromFunc,
    VGroup,
    Wait,
    linear,
    turn_animation_into_updater,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


# The base class


def test_the_base_class_does_nothing(scene):
    square = Square()
    scene.add(square)
    animation = Animation(run_time=2)
    scene.play(animation)
    assert vars(animation) == {"run_time": 2}
    assert scene.mobjects == [square]
    assert str(animation) == repr(animation) == "Animation"


def test_the_base_class_takes_no_mobject():
    with pytest.raises(TypeError):
        Animation(Square())


@pytest.mark.parametrize(
    "name",
    [
        "create_starting_mobject",
        "get_all_families_zipped",
        "get_all_mobjects",
        "get_sub_alpha",
        "interpolate_submobject",
    ],
)
def test_the_submobject_methods_are_in_the_lagged_animation(name):
    assert hasattr(LaggedAnimation, name)
    assert not hasattr(MobjectAnimation, name)


def test_only_lagged_animations_have_a_starting_mobject():
    square = Square()
    plain, lagged = MobjectAnimation(square), LaggedAnimation(square)
    plain.begin()
    lagged.begin()
    assert vars(plain) == {"mobject": square, "run_time": 1}
    assert lagged.starting_mobject is not square


def test_a_mobject_is_required():
    with pytest.raises(TypeError, match="only works on Mobjects"):
        MobjectAnimation(None)


@pytest.mark.parametrize(
    "make",
    [
        AnimationGroup,
        LaggedStart,
        Smooth,
        Succession,
        lambda animation: Add(Square(), scene=None),
        lambda animation: ChangeSpeed(animation, {0: 1}, False),
        lambda animation: Remove(Square(), scene=None),
        lambda animation: Wait(),
    ],
)
def test_animations_without_a_mobject(make):
    animation = make(FadeIn(Square()))
    assert not isinstance(animation, MobjectAnimation)
    assert not hasattr(animation, "mobject")
    assert not hasattr(animation, "group")


@pytest.mark.parametrize("animation", [Create, FadeIn, LaggedAnimation, Rotating])
def test_animations_with_a_mobject(animation):
    square = Square()
    assert isinstance(animation(square), MobjectAnimation)
    assert animation(square).mobject is square


def test_animations_around_others_are_shown_with_them():
    animation = FadeIn(Square())
    assert str(ChangeSpeed(animation, {0: 1}, False)) == "ChangeSpeed(FadeIn(Square))"
    assert str(Smooth(animation)) == "Smooth(FadeIn(Square))"


def test_groups_have_no_group_argument():
    with pytest.raises(TypeError, match="group"):
        AnimationGroup(FadeIn(Square()), group=VGroup())


# Custom animations


def test_an_animation_of_two_mobjects(scene):
    class Swing(Animation):
        def __init__(self, left, right, **kwargs):
            super().__init__(**kwargs)
            self.left = left
            self.right = right

        def interpolate(self, alpha):
            self.left.set_y(alpha)
            self.right.set_y(-alpha)

    left, right = Dot(), Dot()
    scene.add(left, right)
    scene.play(Swing(left, right))
    assert (left.get_y(), right.get_y()) == (1, -1)


def test_an_animation_that_keeps_its_start(scene):
    class Turn(MobjectAnimation):
        def begin(self):
            self.start = self.mobject.copy()
            super().begin()

        def interpolate_mobject(self, alpha):
            self.mobject.become(self.start).rotate(alpha * PI / 2)

    square = Square()
    first = square.get_vertices()[0]
    scene.add(square)
    scene.play(Turn(square))
    x, y, z = first
    assert square.get_vertices()[0] == pytest.approx([-y, x, z])


def test_focus_on_follows_a_moving_mobject(scene):
    dot = Dot()
    scene.add(dot)
    focus = FocusOn(dot, scene=scene)
    scene.play(focus, dot.animate(run_time=1).shift(3 * RIGHT))
    assert focus.mobject.get_center() == pytest.approx(3 * RIGHT)


def test_the_hooks_are_called_in_order(scene):
    calls = []

    class Records(Animation):
        def begin(self):
            calls.append("begin")

        def interpolate(self, alpha):
            calls.append("interpolate")

        def finish(self):
            calls.append("finish")

    scene.play(
        AnimationGroup(Smooth(ChangeSpeed(Records(), {0: 1}, False))), rate_func=linear
    )
    assert calls[0] == "begin"
    assert calls[-1] == "finish"
    assert set(calls[1:-1]) == {"interpolate"}


# Animations that used to rely on the mobject of a group


def test_add_and_remove_several_mobjects(scene):
    first, second, third = Square(), Circle(), Dot()
    scene.add(second)
    scene.play(Add(first, second, third, scene=scene), Wait(0.1))
    assert scene.mobjects == [second, first, third]
    scene.play(Remove(first, third, scene=scene), Wait(0.1))
    assert scene.mobjects == [second]


@pytest.mark.parametrize(
    "make",
    [
        lambda circle, scene: Broadcast(circle, scene=scene),
        lambda circle, scene: Flash(circle, scene=scene),
        lambda circle, scene: ShowPassingFlashWithThinningStrokeWidth(
            circle, scene=scene
        ),
    ],
)
def test_temporary_mobjects_are_shown_and_removed(scene, make):
    circle = Circle()
    scene.add(circle)
    counts = []
    scene.add_updater(lambda dt: counts.append(len(scene.mobjects)))
    scene.play(make(circle, scene))
    assert min(counts) > 1
    assert scene.mobjects == [circle]


def test_the_parts_of_a_matching_transform_are_shown(scene):
    source, target = VGroup(Square(), Circle()), VGroup(Circle(), Dot())
    scene.add(source)
    animation = TransformMatchingShapes(source, target, scene=scene)
    shown = []
    scene.add_updater(lambda dt: shown.append(animation.parts in scene.mobjects))
    scene.play(animation)
    assert all(shown)
    assert scene.mobjects == [target]


def test_graph_animations_leave_only_the_graph(scene):
    graph = Graph([1, 2, 3], [(1, 2), (2, 3)])
    scene.add(graph)
    scene.play(RemoveEdges(graph, (1, 2), scene=scene))
    scene.play(RemoveVertices(graph, 1, scene=scene))
    scene.play(AddVertices(graph, 4, scene=scene))
    scene.play(AddEdges(graph, (3, 4)))
    assert scene.mobjects == [graph]
    assert set(graph.vertices) == {2, 3, 4}
    assert set(graph.edges) == {(2, 3), (3, 4)}


# The mobjects of an animation


def test_get_mobjects():
    first, second = Square(), Circle()
    for animation, expected in [
        (Animation(), []),
        (Wait(), []),
        (Create(first), [first]),
        (Add(first, second, scene=None), [first, second]),
        (Remove(first, second, scene=None), [first, second]),
        (Smooth(Create(first)), [first]),
        (ChangeSpeed(Create(first), {0: 1}, False), [first]),
        (AnimationGroup(Create(first), Succession(Create(second))), [first, second]),
    ]:
        assert animation.get_mobjects() == expected
    assert Transform(first, second).get_mobjects() == [first, second]


# Updaters


@pytest.mark.parametrize(
    "make",
    [
        lambda square, scene: Transform(Circle(), square),
        lambda square, scene: UpdateFromFunc(square, lambda m: m),
        lambda square, scene: Succession(Wait(0.5), FadeIn(square)),
        lambda square, scene: Smooth(AnimationGroup(FadeIn(square))),
        lambda square, scene: Succession(Add(square, scene=scene), Wait()),
    ],
)
def test_skipped_plays_run_the_updaters_of_mobjects_in_animations(dry_run, make):
    # The square is not in the scene when the play starts.
    steps = []
    for skip in (False, True):
        scene = Scene(skip_animations=skip)
        square = Square().add_updater(lambda mobject, dt: None)
        count = []
        update = scene.update_to_time
        scene.update_to_time = lambda t, update=update, count=count: (
            count.append(t) or update(t)
        )
        scene.play(make(square, scene))
        steps.append(len(count))
    assert steps[0] == steps[1] > 1


def test_an_animation_without_a_mobject_needs_one_as_an_updater():
    square, circle = Square(), Circle()
    animation = AnimationGroup(square.animate.shift(RIGHT), circle.animate.shift(UP))
    with pytest.raises(TypeError, match="mobject="):
        turn_animation_into_updater(animation)
    group = VGroup(square, circle)
    assert turn_animation_into_updater(animation, mobject=group) is group
    group.update(1)
    group.update(0)
    assert square.get_x() == pytest.approx(1)
    assert circle.get_y() == pytest.approx(1)
    assert not group.get_updaters()


def test_the_mobject_of_an_animation_gets_the_updater():
    square = Square()
    assert turn_animation_into_updater(Create(square)) is square
