from __future__ import annotations

from typing import Any

import pytest

from manim.animation.animation import Animation
from manim.animation.creation import Uncreate
from manim.animation.fading import FadeOut
from manim.animation.overrides import override_animate, override_animation
from manim.mobject.geometry.arc import Dot
from manim.mobject.geometry.line import Line
from manim.mobject.mobject import Mobject
from manim.mobject.types.vectorized_mobject import VGroup
from manim.utils.exceptions import (
    MultiAnimateOverrideException,
    MultiAnimationOverrideException,
)


class AnimationA1(Animation):
    pass


class AnimationA2(Animation):
    pass


class AnimationA3(Animation):
    pass


class AnimationB1(AnimationA1):
    pass


class AnimationC1(AnimationB1):
    pass


class AnimationX(Animation):
    pass


class MobjectA(Mobject):
    @override_animation(AnimationA1)
    def anim_a1(self):
        return AnimationA2(self)

    @override_animation(AnimationX)
    def anim_x(self, *args, **kwargs):
        return args, kwargs


class MobjectB(MobjectA):
    pass


class MobjectC(MobjectB):
    @override_animation(AnimationA1)
    def anim_a1(self):
        return AnimationA3(self)


class MobjectX(Mobject):
    @override_animation(AnimationB1)
    def animation(self):
        return "Overridden"


def test_mobject_inheritance():
    mob = Mobject()
    a = MobjectA()
    b = MobjectB()
    c = MobjectC()

    assert type(AnimationA1(mob)) is AnimationA1
    assert type(AnimationA1(a)) is AnimationA2
    assert type(AnimationA1(b)) is AnimationA2
    assert type(AnimationA1(c)) is AnimationA3


def test_arguments():
    a = MobjectA()
    args = (1, "two", {"three": 3}, ["f", "o", "u", "r"])
    kwargs = {"test": "manim", "keyword": 42, "arguments": []}
    animA = AnimationX(a, *args, **kwargs)

    assert animA[0] == args
    assert animA[1] == kwargs


def test_multi_animation_override_exception():
    with pytest.raises(MultiAnimationOverrideException):

        class MobjectB2(MobjectA):
            @override_animation(AnimationA1)
            def anim_a1_different_name(self):
                pass


def test_overridden_animation_inheritance():
    x = MobjectX()

    assert type(AnimationA1(x)) is AnimationA1
    assert AnimationB1(x) == "Overridden"
    assert type(AnimationC1(x)) is AnimationC1


class DotsWithLine(VGroup):
    def __init__(self):
        super().__init__()
        self.left_dot = Dot().shift((-1, 0, 0))
        self.right_dot = Dot().shift((1, 0, 0))
        self.line = Line(self.left_dot, self.right_dot)
        self.add(self.left_dot, self.right_dot, self.line)

    def remove_line(self) -> None:
        self.remove(self.line)

    @override_animate(remove_line)
    def _remove_line_animation(
        self, anim_args: dict[str, Any] | None = None
    ) -> Uncreate:
        if anim_args is None:
            anim_args = {}
        self.remove_line()
        return Uncreate(self.line, **anim_args)

    def remove_dots(self) -> None:
        self.remove(self.left_dot, self.right_dot)


def test_overridden_animate():
    dots_with_line = DotsWithLine()
    anim = dots_with_line.animate.remove_line().build()
    assert len(dots_with_line.submobjects) == 2
    assert type(anim) is Uncreate


def test_chaining_overridden_animate():
    with pytest.raises(
        NotImplementedError,
        match="not supported for .animate overrides",
    ):
        DotsWithLine().animate.shift((1, 0, 0)).remove_line()

    with pytest.raises(
        NotImplementedError,
        match="not supported for .animate overrides",
    ):
        DotsWithLine().animate.remove_line().shift((1, 0, 0))


def test_override_animate_requires_anim_args():

    class MissingAnimArgsDotsWithLine(DotsWithLine):
        @override_animate(DotsWithLine.remove_dots)
        def _incomplete_remove_dots_animation(self) -> FadeOut:
            self.remove_dots()
            return FadeOut(self.left_dot, self.right_dot)

    with pytest.raises(
        TypeError,
        match="unexpected keyword argument 'anim_args'",
    ):
        MissingAnimArgsDotsWithLine().animate.remove_dots()


def test_multi_animate_override_exception():
    with pytest.raises(MultiAnimateOverrideException):

        class MultiAnimateOverriddenDotsWithLine(DotsWithLine):
            @override_animate(DotsWithLine.remove_line)
            def _remove_line_animation_2(
                self, anim_args: dict[str, Any] | None = None
            ) -> FadeOut:
                if anim_args is None:
                    anim_args = {}
                self.remove_line()
                return FadeOut(self.line, **anim_args)
