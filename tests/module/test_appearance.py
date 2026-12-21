from __future__ import annotations

import manim
import manim.appearance
from manim.appearance import material, paint

LIGHT_DEFAULTS = {
    "DEFAULT_AMBIENT_LIGHT",
    "DEFAULT_LIGHT_INTENSITY",
    "DEFAULT_LIGHT_POSITION",
}


def test_appearance_exports_the_names_of_its_modules_and_the_light_defaults() -> None:
    modules = (material, paint)
    assert set(manim.appearance.__all__) == LIGHT_DEFAULTS | {
        name for module in modules for name in module.__all__
    }
    for module in modules:
        for name in module.__all__:
            assert getattr(manim.appearance, name) is getattr(module, name)
            assert getattr(manim, name) is getattr(module, name)
    for name in LIGHT_DEFAULTS:
        assert getattr(manim.appearance, name) is getattr(manim.constants, name)


def test_lights_are_mobjects_importable_from_manim() -> None:
    # Review of #5178 (GniLudio): PointLight, a mobject, lived in
    # manim.appearance, which manim.mobject imports: a package cycle worked around
    # with a lazy __getattr__.
    from manim.mobject.light import PointLight
    from manim.mobject.mobject import Mobject

    assert manim.PointLight is PointLight
    assert issubclass(PointLight, Mobject)
    assert not hasattr(manim.appearance, "__getattr__")
