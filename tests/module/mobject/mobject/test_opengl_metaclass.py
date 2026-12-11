from __future__ import annotations

from manim import (
    Cylinder,
    Group,
    Mobject,
    Mobject1D,
    Mobject2D,
    PGroup,
    PMobject,
    PointCloudDot,
    Surface,
    VGroup,
    VMobject,
)
from manim.mobject.opengl.opengl_compatibility import ConvertToOpenGL
from manim.mobject.opengl.opengl_mobject import OpenGLMobject
from manim.mobject.opengl.opengl_point_cloud_mobject import OpenGLPMobject
from manim.mobject.opengl.opengl_surface import OpenGLSurface
from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject


def test_metaclass_registry(config):
    class SomeTestMobject(Mobject, metaclass=ConvertToOpenGL):
        pass

    assert SomeTestMobject in ConvertToOpenGL._converted_classes

    config.renderer = "opengl"
    assert OpenGLMobject in SomeTestMobject.__bases__
    assert Mobject not in SomeTestMobject.__bases__

    config.renderer = "cairo"
    assert Mobject in SomeTestMobject.__bases__
    assert OpenGLMobject not in SomeTestMobject.__bases__


def test_renderer_switch_swaps_all_mapped_bases(config):
    class SomeTestMobject2D(Mobject2D):
        pass

    try:
        config.renderer = "opengl"
        assert Group.__bases__ == (OpenGLMobject,)
        assert VGroup.__bases__ == (OpenGLVMobject,)
        assert PMobject.__bases__ == (OpenGLMobject,)
        assert Mobject1D.__bases__ == (OpenGLPMobject,)
        assert Mobject2D.__bases__ == (OpenGLPMobject,)
        assert PGroup.__bases__ == (OpenGLPMobject,)
        assert PointCloudDot.__bases__ == (OpenGLPMobject,)
        assert SomeTestMobject2D.__bases__ == (OpenGLPMobject,)
        assert Cylinder.__bases__ == (OpenGLSurface,)

        config.renderer = "cairo"
        assert Group.__bases__ == (Mobject,)
        assert VGroup.__bases__ == (VMobject,)
        assert PMobject.__bases__ == (Mobject,)
        assert Mobject1D.__bases__ == (PMobject,)
        assert Mobject2D.__bases__ == (PMobject,)
        assert PGroup.__bases__ == (PMobject,)
        assert PointCloudDot.__bases__ == (Mobject1D,)
        assert SomeTestMobject2D.__bases__ == (Mobject2D,)
        assert Cylinder.__bases__ == (Surface,)
    finally:
        config.renderer = "cairo"
        ConvertToOpenGL._converted_classes.remove(SomeTestMobject2D)
        ConvertToOpenGL._cairo_bases.pop(SomeTestMobject2D, None)


def test_class_defined_under_opengl_restores_original_cairo_bases(config):
    config.renderer = "opengl"
    try:

        class OpenGLDefinedSurface(Surface):
            pass

        class OpenGLDefinedMobject1D(Mobject1D):
            pass

        assert OpenGLDefinedSurface.__bases__ == (OpenGLSurface,)
        assert OpenGLDefinedMobject1D.__bases__ == (OpenGLPMobject,)

        config.renderer = "cairo"
        assert OpenGLDefinedSurface.__bases__ == (Surface,)
        assert OpenGLDefinedMobject1D.__bases__ == (Mobject1D,)

        config.renderer = "opengl"
        assert OpenGLDefinedSurface.__bases__ == (OpenGLSurface,)
        assert OpenGLDefinedMobject1D.__bases__ == (OpenGLPMobject,)
    finally:
        config.renderer = "cairo"
        for cls in (OpenGLDefinedSurface, OpenGLDefinedMobject1D):
            ConvertToOpenGL._converted_classes.remove(cls)
            ConvertToOpenGL._cairo_bases.pop(cls, None)
