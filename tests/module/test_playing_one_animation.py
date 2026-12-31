"""Scene.play turns its arguments into the one animation that is played."""

import pytest

from manim import (
    RIGHT,
    UP,
    AnimationGroup,
    Create,
    FadeIn,
    Manager,
    Scene,
    Square,
    Wait,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


def test_a_single_animation_is_played_as_it_is(scene):
    animation = Create(Square())
    scene.play(animation)
    assert scene.animation is animation


def test_several_animations_are_played_as_a_group(scene):
    square, other = Square(), Square()
    fade = FadeIn(other, run_time=2)
    scene.add(square, other)
    scene.play(square.animate.shift(RIGHT), fade)
    assert type(scene.animation) is AnimationGroup
    assert scene.animation.animations[1] is fade
    assert scene.duration == 2
    assert square.get_x() == pytest.approx(1)


@pytest.mark.parametrize("wrap", [list, tuple, iter])
def test_animations_in_an_iterable(scene, wrap):
    animations = [Create(Square()), Create(Square())]
    scene.play(wrap(animations))
    assert scene.animation.animations == animations


def test_options_are_set_on_each_animation(scene):
    first, second = Create(Square(), run_time=1), Create(Square(), run_time=3)
    scene.play(first, second, run_time=2)
    assert first.run_time == second.run_time == scene.duration == 2


def test_no_animations(scene):
    with pytest.raises(ValueError, match="no animations"):
        scene.play()


def test_the_manager_plays_an_animation(dry_run):
    scene = Scene()
    square = Square()
    scene.add(square)
    with Manager(scene) as manager:
        manager.play(square.animate.shift(UP).build())
        with pytest.raises(TypeError):
            manager.play(Wait(), Wait())
    assert square.get_y() == pytest.approx(1)


def test_a_timeline_shows_the_group(dry_run):
    class TwoAnimations(Scene):
        def construct(self):
            self.play(Create(Square()), FadeIn(Square(), run_time=2))

    manager = Manager(TwoAnimations())
    manager.evaluate(capture_timeline=True)
    [entry] = manager.timeline.to_dict()["entries"]
    assert (entry["kind"], entry["run_time"]) == ("play", 2)
    assert entry["animations"] == [
        {"type": "manim.animation.composition.AnimationGroup", "run_time": 2}
    ]
