"""Animations that hide a mobject play the matching creation backwards."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    AddTextLetterByLetter,
    Create,
    FadeIn,
    RemoveTextLetterByLetter,
    Scene,
    Square,
    Text,
    TypeWithCursor,
    Uncreate,
    UntypeWithCursor,
    Unwrite,
    VGroup,
    Write,
    linear,
    rush_into,
    smooth,
)


def look(animation, alpha):
    animation.begin()
    animation.interpolate(alpha)
    return animation.mobject


def assert_same_look(first, second):
    for a, b in zip(first.get_family(), second.get_family(), strict=True):
        np.testing.assert_allclose(a.points, b.points, atol=1e-6)
        assert a.get_fill_opacity() == pytest.approx(b.get_fill_opacity())
        assert a.get_stroke_opacity() == pytest.approx(b.get_stroke_opacity())


@pytest.mark.parametrize("rate_func", [linear, smooth, rush_into])
@pytest.mark.parametrize("alpha", [0, 0.15, 0.4, 0.8, 1])
@pytest.mark.parametrize(("show", "hide"), [(Create, Uncreate), (Write, Unwrite)])
def test_hiding_is_showing_backwards(show, hide, alpha, rate_func):
    shown = look(show(Square(), rate_func=rate_func), 1 - alpha)
    hidden = look(hide(Square(), rate_func=rate_func), alpha)
    assert_same_look(shown, hidden)


def test_uncreate_begins_with_the_first_submobject():
    first, second = look(Uncreate(VGroup(Square(), Square())), 0.5)
    assert first.width == pytest.approx(0)
    assert second.width == pytest.approx(2)


@pytest.mark.parametrize(
    ("show", "hide"),
    [
        (AddTextLetterByLetter, RemoveTextLetterByLetter),
        (
            lambda text, **kwargs: TypeWithCursor(text, Square(), **kwargs),
            lambda text, **kwargs: UntypeWithCursor(text, Square(), **kwargs),
        ),
    ],
)
def test_letters_are_removed_from_the_end(show, hide):
    def visible(animation, alpha):
        return [letter.get_fill_opacity() for letter in look(animation, alpha)[:4]]

    for animation, alpha in ((show, 0.25), (hide, 0.75)):
        assert visible(animation(Text("abcd")), alpha) == [1, 0, 0, 0]


def test_a_rate_function_passed_to_play_keeps_the_direction(dry_run):
    scene, square = Scene(), Square()
    widths = []
    scene.add(square)
    scene.add_updater(lambda dt: widths.append(square.width))
    scene.play(Uncreate(square), rate_func=linear)
    assert widths[0] == pytest.approx(2)
    assert square.width == pytest.approx(0)


@pytest.mark.parametrize("animation", [FadeIn, Uncreate, Unwrite])
def test_reverse_rate_function_is_not_an_argument(animation):
    with pytest.raises(TypeError, match="reverse_rate_function"):
        animation(Square(), reverse_rate_function=True)
