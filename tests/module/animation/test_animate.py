from __future__ import annotations

import numpy as np
import pytest

from manim import (
    PI,
    RIGHT,
    AnimationGroup,
    Scene,
    Square,
    Transform,
    VGroup,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


def test_simple_animate():
    s = Square()
    anim = s.animate.scale(2).build()
    assert type(anim) is Transform
    assert anim.mobject is s
    assert anim.target_mobject.width == 2 * s.width


def test_chained_animate():
    s = Square()
    direction = np.array((1, 1, 0))
    anim = s.animate.scale(2).shift(direction).build()
    assert anim.target_mobject.width == 2 * s.width
    assert (anim.target_mobject.get_center() == direction).all()


@pytest.mark.parametrize(
    "make",
    [
        lambda s: s.animate(run_time=2, path_arc=PI).scale(2).shift(RIGHT),
        lambda s: s.animate(run_time=2)(path_arc=PI).scale(2).shift(RIGHT),
        lambda s: s.animate.scale(2).shift(RIGHT)(run_time=2, path_arc=PI),
    ],
)
def test_animate_with_args(make):
    s = Square()
    anim = make(s).build()
    assert (anim.run_time, anim.path_arc) == (2, PI)
    assert anim.target_mobject.width == 2 * s.width
    assert anim.target_mobject.get_x() == 1


def test_unknown_args_are_rejected(scene):
    s = Square()
    with pytest.raises(TypeError, match="speed"):
        s.animate(speed=2).scale(2).build()
    with pytest.raises(TypeError, match="speed"):
        scene.play(s.animate(speed=2).scale(2))


def test_attributes_and_getters_give_their_value_for_the_target():
    s = Square()
    builder = s.animate.scale(2)
    assert builder.side_length == builder.width == 4
    np.testing.assert_allclose(builder.shift(RIGHT).get_center(), RIGHT)
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        builder.missing


def test_a_submobject_of_the_target_can_be_changed(scene):
    group = VGroup(Square(), Square())
    scene.add(group)
    builder = group.animate
    builder.submobjects[0].shift(RIGHT)
    scene.play(builder)
    assert [part.get_x() for part in group] == [1, 0]


def test_methods_without_a_result_can_be_chained(scene):
    class Stretchable(Square):
        def stretch_twice(self):
            self.stretch(2, 0)

    s = Stretchable()
    scene.add(s)
    scene.play(s.animate.stretch_twice().shift(RIGHT))
    assert (s.width, s.get_x()) == pytest.approx((4, 1))


def test_only_what_is_interpolated_changes(scene):
    s = Square()
    s.note = "before"
    scene.add(s)
    scene.play(s.animate.shift(RIGHT).set(note="after").set_z_index(5))
    assert s.get_x() == 1
    assert (s.note, s.z_index) == ("before", 0)


def test_animations_of_the_same_mobject_have_their_own_targets():
    s = Square()
    group = AnimationGroup(s.animate.scale(2), s.animate.scale(3))
    assert [a.target_mobject.width for a in group.animations] == [4, 6]


@pytest.mark.parametrize(
    ("argument", "message"),
    [
        (Square().shift, "Use Mobject.animate instead"),
        (Square(), "Unexpected argument Square"),
        (42, "Unexpected argument 42"),
    ],
)
def test_play_rejects_other_arguments(scene, argument, message):
    with pytest.raises(TypeError, match=message):
        scene.play(argument)
