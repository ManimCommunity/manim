"""Animations that change the scene get it as an argument."""

from __future__ import annotations

import copy

import pytest

from manim import (
    RIGHT,
    Add,
    AddVertices,
    Animation,
    AnimationGroup,
    Broadcast,
    Circle,
    Circumscribe,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    FadeTransform,
    Flash,
    FocusOn,
    Graph,
    LaggedStart,
    Remove,
    RemoveEdges,
    RemoveVertices,
    ReplacementTransform,
    Scene,
    ShowPassingFlash,
    ShowPassingFlashWithThinningStrokeWidth,
    Smooth,
    Square,
    Succession,
    Text,
    Transform,
    TransformMatchingShapes,
    TypeWithCursor,
    VGroup,
    Wait,
    Write,
    linear,
    tempconfig,
)


@pytest.fixture
def scene(dry_run):
    return Scene()


def shown_during(scene, animation, *mobjects, **kwargs):
    """Play and return, for each frame, which of the mobjects the scene contains."""
    frames = []

    def look(dt):
        shown = scene.get_mobject_family_members()
        frames.append(tuple(mobject in shown for mobject in mobjects))

    scene.add_updater(look)
    scene.play(animation, rate_func=linear, **kwargs)
    scene.remove_updater(look)
    return frames


def test_the_scene_methods_are_removed():
    for name in ("_setup_scene", "clean_up_from_scene"):
        assert not hasattr(Animation, name)
        assert not hasattr(AnimationGroup, name)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Add(Square()),
        lambda: Remove(Square()),
        lambda: ReplacementTransform(Square(), Circle()),
        lambda: FadeTransform(Square(), Circle()),
        lambda: TransformMatchingShapes(Square(), Circle()),
        lambda: Flash(Dot()),
        lambda: FocusOn(Dot()),
        lambda: Circumscribe(Dot()),
        lambda: Broadcast(Circle()),
        lambda: ShowPassingFlashWithThinningStrokeWidth(Circle()),
        lambda: AddVertices(Graph([1], []), 2),
        lambda: RemoveVertices(Graph([1], []), 1),
        lambda: RemoveEdges(Graph([1, 2], [(1, 2)]), (1, 2)),
    ],
)
def test_the_scene_is_required(make):
    with pytest.raises(TypeError, match="scene"):
        make()


def test_transform_needs_the_scene_only_to_replace_its_mobject(scene):
    first, second = Square(), Circle()
    scene.add(first)
    scene.play(Transform(first, second))
    assert scene.mobjects == [first]
    with pytest.raises(ValueError, match="scene=self"):
        Transform(first, second, replace_mobject_with_target_in_scene=True)
    scene.play(
        Transform(first, second, replace_mobject_with_target_in_scene=True, scene=scene)
    )
    assert scene.mobjects == [second]


@pytest.mark.parametrize("wrap", [Smooth, AnimationGroup, LaggedStart, Succession])
def test_nested_animations_change_the_scene(scene, wrap):
    first, second = Square(), Circle()
    scene.add(first)
    scene.play(wrap(ReplacementTransform(first, second, scene=scene)))
    assert scene.mobjects == [second]


def test_a_succession_cleans_up_after_each_animation(scene):
    dot = Dot()
    scene.add(dot)
    flash = Flash(dot, scene=scene)
    frames = shown_during(scene, Succession(flash, Wait()), flash.lines)
    half = len(frames) // 2
    assert frames[:half] == [(True,)] * half
    assert frames[half + 1 :] == [(False,)] * (len(frames) - half - 1)


def test_the_target_of_a_replacement_can_be_animated_next(scene):
    first, second = Square(), Circle()
    scene.add(first)
    frames = shown_during(
        scene,
        Succession(
            ReplacementTransform(first, second, scene=scene),
            second.animate.shift(RIGHT),
        ),
        first,
        second,
    )
    assert frames[0] == (True, False)
    assert frames[-1] == (False, True)
    assert scene.mobjects == [second]
    assert second.get_x() == pytest.approx(1)


def test_a_mobject_can_disappear_and_come_back_in_a_succession(scene):
    square, dot = Square(fill_opacity=1), Dot()
    scene.add(square, dot)
    opacities = []

    def look(dt):
        shown = square in scene.mobjects
        opacities.append(square.get_fill_opacity() if shown else None)

    scene.add_updater(look)
    scene.play(
        Succession(
            FadeOut(square),
            Remove(square, scene=scene),
            Wait(),
            Add(square, scene=scene),
            FadeIn(square),
        ),
        rate_func=linear,
    )
    third = len(opacities) // 3
    fade_out, gone, fade_in = (
        opacities[:third],
        opacities[third + 1 : 2 * third - 1],
        opacities[2 * third + 1 :],
    )
    assert fade_out == sorted(fade_out, reverse=True)
    assert set(gone) == {None}
    assert fade_in == sorted(fade_in)
    assert fade_in[0] < 0.1
    assert square.get_fill_opacity() == 1


@pytest.mark.parametrize("animation", [FadeOut, ShowPassingFlash])
def test_hidden_mobjects_get_their_look_back_when_the_animation_is_finished(animation):
    square = Square(fill_opacity=1)
    points = square.points.copy()
    hide = animation(square)
    hide.begin()
    hide.interpolate(1)
    hide.finish()
    assert square.get_fill_opacity() == 1
    assert square.points == pytest.approx(points)


def test_transform_matching_leaves_only_the_target_and_an_unchanged_source(scene):
    source, target = VGroup(Square(), Circle()), VGroup(Circle(), Dot())
    points = source.get_all_points()
    for options in ({}, {"transform_mismatches": True}):
        scene.clear()
        scene.add(source)
        scene.play(TransformMatchingShapes(source, target, scene=scene, **options))
        assert scene.mobjects == [target]
        assert source.get_all_points() == pytest.approx(points)


def test_a_cursor_that_is_not_left_on_is_removed(scene):
    text, cursor = Text("ab"), Square()
    scene.add(text)
    scene.play(TypeWithCursor(text, cursor, leave_cursor_on=False))
    assert cursor not in scene.get_mobject_family_members()
    assert cursor not in text.submobjects


def test_a_copied_animation_is_played_in_the_same_scene(scene):
    first, second = Square(), Circle()
    animation = Succession(ReplacementTransform(first, second, scene=scene))
    copied = animation.copy()
    assert copied.animations[0] is not animation.animations[0]
    assert copied.animations[0].scene is scene
    assert copied.animations[0].mobject is not first

    # When the scene is being copied as well, the copy belongs to the new scene.
    other = Scene()
    copied = copy.deepcopy(animation, {id(scene): other})
    assert copied.animations[0].scene is other


def test_the_scene_does_not_change_the_cache_key(tmp_path):
    class Replace(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.play(ReplacementTransform(square, Circle(), scene=self))
            self.play(Flash(RIGHT, scene=self))

    hashes = []
    with tempconfig(
        {
            "media_dir": str(tmp_path),
            "format": "mp4",
            "disable_caching": False,
            "pixel_width": 32,
            "pixel_height": 18,
            "frame_rate": 4,
        }
    ):
        for _ in range(2):
            scene = Replace()
            scene.render()
            hashes.append(scene._get_manager().animations_hashes)
    assert hashes[0] == hashes[1]
    assert len(set(hashes[0])) == 2


def test_custom_animation_that_adds_its_mobject(scene):
    class ShowLabel(Write):
        def __init__(self, label, *, scene, **kwargs):
            super().__init__(label, **kwargs)
            self.scene = scene

        def begin(self):
            super().begin()
            self.scene.add(self.mobject)

        def finish(self):
            super().finish()
            self.scene.remove(self.mobject)

    label, square = Text("a"), Square()
    scene.add(square)
    frames = shown_during(
        scene, AnimationGroup(ShowLabel(label, scene=scene), Create(square)), label
    )
    assert set(frames) == {(True,)}
    assert scene.mobjects == [square]
