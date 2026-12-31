"""Animations only add and remove the mobjects that they create themselves."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    Add,
    AnimationGroup,
    ApplyWave,
    Broadcast,
    Circle,
    Circumscribe,
    Create,
    FadeIn,
    FadeOut,
    FadeTransform,
    FadeTransformPieces,
    Flash,
    FocusOn,
    GrowFromCenter,
    LaggedStart,
    Remove,
    RemoveTextLetterByLetter,
    ReplacementTransform,
    Rotate,
    Scene,
    ShowPassingFlash,
    ShowPassingFlashWithThinningStrokeWidth,
    SpiralIn,
    Square,
    StreamLines,
    Succession,
    Text,
    Transform,
    TransformMatchingShapes,
    Uncreate,
    UntypeWithCursor,
    Unwrite,
    VGroup,
    Wait,
    Write,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


@pytest.mark.parametrize(
    "animation",
    [
        Create,
        Write,
        FadeIn,
        GrowFromCenter,
        ApplyWave,
        Rotate,
        SpiralIn,
        lambda mobject: mobject.animate.shift([1, 0, 0]),
        lambda mobject: Transform(mobject, Circle()),
        lambda mobject: AnimationGroup(Create(mobject), Wait()),
        lambda mobject: LaggedStart(Create(mobject), Rotate(mobject)),
        lambda mobject: Succession(Wait(), Create(mobject)),
    ],
)
def test_playing_does_not_add_the_mobject(scene, animation):
    other = Circle()
    scene.add(other)
    scene.play(animation(VGroup(Square())))
    assert scene.mobjects == [other]


def test_playing_a_group_of_animations_keeps_the_order_and_groups(scene):
    back, middle, front = Square(), Square(), Square()
    group = VGroup(back, middle)
    scene.add(group, front)
    scene.play(AnimationGroup(Rotate(back), Rotate(middle)))
    assert scene.mobjects == [group, front]


def test_add_adds_the_mobject_when_its_turn_comes(scene):
    seen = []
    first, second = Square(), Circle()

    def look(dt):
        shown = scene.get_mobject_family_members()
        seen.append((first in shown, second in shown))

    scene.add_updater(look)
    scene.add(first)
    scene.play(Succession(Create(first), Add(second), Create(second)))
    assert seen[0] == (True, False)
    assert seen[-1] == (True, True)
    assert seen == sorted(seen)
    assert scene.mobjects == [first, second]


@pytest.mark.parametrize(
    "animation",
    [
        Flash,
        FocusOn,
        Circumscribe,
        lambda mobject: Circumscribe(mobject, fade_out=True),
        lambda mobject: Circumscribe(mobject, fade_in=True),
        lambda mobject: Circumscribe(mobject, fade_in=True, fade_out=True),
        lambda mobject: Broadcast(Circle()),
        lambda mobject: ShowPassingFlashWithThinningStrokeWidth(Circle()),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_mobjects_created_by_an_animation_are_shown_only_while_it_is_played(
    scene, animation, nested
):
    square = Square()
    scene.add(square)
    counts = []
    scene.add_updater(lambda dt: counts.append(len(scene.get_mobject_family_members())))
    played = animation(square)
    scene.play(Succession(played, Wait(0.1)) if nested else played)
    assert max(counts) > 1
    assert scene.mobjects == [square]


@pytest.mark.parametrize(
    "transform",
    [
        ReplacementTransform,
        FadeTransform,
        FadeTransformPieces,
        TransformMatchingShapes,
    ],
)
def test_replacing_animations_leave_only_the_target(scene, transform):
    start, target = VGroup(Square(), Circle()), VGroup(Circle(), Square())
    scene.add(start)
    scene.play(transform(start, target))
    assert scene.mobjects == [target]


def test_replacement_transform_needs_its_mobject_in_the_scene(scene):
    with pytest.raises(ValueError, match="Could not find"):
        scene.play(ReplacementTransform(Square(), Circle()))


@pytest.mark.parametrize(
    "animation",
    [
        FadeOut,
        Uncreate,
        Unwrite,
        ShowPassingFlash,
        lambda mobject: Write(mobject, reverse=True),
        lambda mobject: FadeOut(*mobject),
        lambda mobject: AnimationGroup(FadeOut(mobject), Wait()),
        lambda mobject: Succession(Wait(), Uncreate(mobject)),
        lambda mobject: LaggedStart(*(FadeOut(part) for part in mobject)),
    ],
)
def test_playing_does_not_remove_the_mobject(scene, animation):
    square, group = Square(), VGroup(Circle(), Circle())
    scene.add(group, square)
    scene.play(animation(group))
    assert scene.mobjects == [group, square]


def test_remove_takes_effect_when_its_turn_comes(scene):
    first, second, kept = Square(), Circle(), Circle()
    seen = []

    def look(dt):
        shown = scene.get_mobject_family_members()
        seen.append((first in shown, second in shown))

    scene.add_updater(look)
    scene.add(first, VGroup(second, kept))
    scene.play(Succession(FadeOut(first), Remove(first, second), Rotate(kept)))
    assert seen[0] == (True, True)
    assert seen[-1] == (False, False)
    assert seen == sorted(seen, reverse=True)
    assert seen.count((True, True)) == pytest.approx(len(seen) / 2, abs=2)
    assert scene.mobjects == [kept]


def test_remove_can_wait_after_removing(scene):
    first, second = Square(), Circle()
    scene.add(first, second)
    scene.play(Remove(first, run_time=0.5))
    assert scene.mobjects == [second]
    assert scene.time == pytest.approx(0.5)


@pytest.mark.parametrize("animation", [RemoveTextLetterByLetter, UntypeWithCursor])
def test_removing_letters_does_not_remove_the_text(scene, animation):
    text = Text("ab")
    scene.add(text)
    args = [Square()] if animation is UntypeWithCursor else []
    scene.play(animation(text, *args))
    assert scene.mobjects == [text]
    assert not any(letter.get_fill_opacity() for letter in text[:2])


@pytest.mark.parametrize("animation", [FadeOut, ShowPassingFlash])
def test_hidden_mobjects_can_be_shown_again(scene, animation):
    square = Square(fill_opacity=0.5)
    points = square.points.copy()
    scene.add(square)
    scene.play(animation(square))
    scene.remove(square)
    assert scene.mobjects == []
    np.testing.assert_allclose(square.points, points)
    assert square.get_fill_opacity() == 0.5
    assert square.get_stroke_opacity() == 1


def test_remover_is_not_an_argument():
    with pytest.raises(TypeError, match="remover"):
        Create(Square(), remover=True)


@pytest.mark.parametrize("suspend", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_animations_in_a_group_decide_whether_updaters_are_suspended(
    scene, grouped, suspend
):
    calls = []
    square = Square()
    scene.add(square)
    # The animation also updates its copies of the square.
    square.add_updater(lambda mobject, dt: mobject is square and calls.append(dt))
    animation = Rotate(square, suspend_mobject_updating=suspend)
    if grouped:
        animation = AnimationGroup(animation, suspend_mobject_updating=False)
    scene.play(animation)
    # The updaters are resumed for the last step.
    assert (sum(calls) > 0.5) != suspend


def test_groups_suspend_updaters_by_default(scene):
    calls = []
    square = Square()
    scene.add(square)
    square.add_updater(lambda mobject, dt: mobject is square and calls.append(dt))
    scene.play(AnimationGroup(Rotate(square, suspend_mobject_updating=False)))
    assert sum(calls) < 0.5


def test_group_argument_suspends_the_updaters_of_the_group(scene):
    square = Square()
    group = VGroup(square).add_updater(lambda mobject: square.move_to([0, 0, 0]))
    scene.add(group)
    scene.play(AnimationGroup(square.animate.shift([1, 0, 0])))
    assert square.get_x() == pytest.approx(0)

    xs = []
    scene.add_updater(lambda dt: xs.append(square.get_x()))
    scene.play(AnimationGroup(square.animate.shift([1, 0, 0]), group=group))
    assert max(xs) > 0.5


class FlashOfACopy(ShowPassingFlash):
    def __init__(self, mobject, **kwargs):
        super().__init__(mobject.copy(), **kwargs)


@pytest.mark.parametrize("flash", [ShowPassingFlash, FlashOfACopy])
def test_stream_lines_end_with_the_whole_lines(scene, flash):
    lines = StreamLines(
        lambda pos: np.array([1.0, 0.0, 0.0]),
        x_range=[-1, 1, 1],
        y_range=[-1, 1, 1],
        virtual_time=0.5,
    )
    scene.add(lines)
    lines.start_animation(warm_up=False, line_animation_class=flash)
    scene.wait(0.2)
    scene.play(lines.end_animation())
    assert scene.mobjects == [lines]
    assert set(lines.submobjects) == set(lines.stream_lines)
