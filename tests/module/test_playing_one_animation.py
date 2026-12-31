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
from manim._run.loop import _RunLoop


@pytest.fixture
def scene(dry_run):
    return Scene()


@pytest.fixture
def played(monkeypatch):
    """The animations that the run loop gets."""
    animations = []
    play = _RunLoop.play

    def record(loop, animation, **kwargs):
        animations.append(animation)
        play(loop, animation, **kwargs)

    monkeypatch.setattr(_RunLoop, "play", record)
    return animations


def test_a_single_animation_is_played_as_it_is(scene, played):
    animation = Create(Square())
    scene.play(animation)
    assert played == [animation]


def test_several_animations_are_played_as_a_group(scene, played):
    square, other = Square(), Square()
    fade = FadeIn(other, run_time=2)
    scene.add(square, other)
    scene.play(square.animate.shift(RIGHT), fade)
    [group] = played
    assert type(group) is AnimationGroup
    assert group.animations[1] is fade
    assert scene.time == 2
    assert square.get_x() == pytest.approx(1)


@pytest.mark.parametrize("wrap", [list, tuple, iter])
def test_animations_in_an_iterable(scene, played, wrap):
    animations = [Create(Square()), Create(Square())]
    scene.play(wrap(animations))
    assert played[0].animations == animations


def test_options_are_set_on_each_animation(scene):
    first, second = Create(Square(), run_time=1), Create(Square(), run_time=3)
    scene.play(first, second, run_time=2)
    assert first.run_time == second.run_time == scene.time == 2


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


def test_the_scene_keeps_no_state_of_a_play(scene):
    before = set(vars(scene))
    scene.play(Create(Square()))
    scene.wait(0.1)
    assert set(vars(scene)) - before <= {"manager", "_renderer"}


def test_a_wait_can_be_played_again_when_the_scene_has_changed(scene):
    wait = Wait(0.5)
    square = Square()
    scene.add(square)
    scene.play(wait)
    # Now the same wait is not frozen any more.
    square.add_updater(lambda mobject, dt: mobject.shift(dt * RIGHT))
    scene.play(wait)
    assert wait.frozen_frame is None
    assert square.get_x() == pytest.approx(0.5, abs=0.1)


def test_has_time_based_updaters(scene):
    square = Square().add_updater(lambda mobject: None)
    scene.add(square)
    assert not scene.has_time_based_updaters()
    square.add_updater(lambda mobject, dt: None)
    assert scene.has_time_based_updaters()
    scene.clear()
    assert not scene.has_time_based_updaters()
    scene.add_updater(lambda dt: None)
    assert scene.has_time_based_updaters()
    assert Scene(always_update_mobjects=True).has_time_based_updaters()
