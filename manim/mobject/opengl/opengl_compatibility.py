from __future__ import annotations

from abc import ABCMeta
from typing import Any

from manim._config import config
from manim.mobject.opengl.opengl_mobject import OpenGLMobject
from manim.mobject.opengl.opengl_point_cloud_mobject import OpenGLPMobject
from manim.mobject.opengl.opengl_three_dimensions import OpenGLSurface
from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject

from ...constants import RendererType

__all__ = ["ConvertToOpenGL"]


class ConvertToOpenGL(ABCMeta):
    """Metaclass for swapping (V)Mobject with its OpenGL counterpart at runtime
    depending on config.renderer. This metaclass should only need to be inherited
    on the lowest order inheritance classes such as Mobject and VMobject.
    """

    _converted_classes: list[type] = []
    _cairo_bases: dict[type, tuple[type, ...]] = {}
    # Must check class names to prevent cyclic importing.
    _base_names_to_opengl: dict[str, type] = {
        "Mobject": OpenGLMobject,
        "VMobject": OpenGLVMobject,
        "PMobject": OpenGLPMobject,
        "Mobject1D": OpenGLPMobject,
        "Mobject2D": OpenGLPMobject,
        "Surface": OpenGLSurface,
    }

    def __new__(
        mcls, name: str, bases: tuple[type, ...], namespace: dict[str, Any]
    ) -> type:
        if config.renderer == RendererType.OPENGL:
            bases = tuple(
                mcls._base_names_to_opengl.get(base.__name__, base) for base in bases
            )

        return super().__new__(mcls, name, bases, namespace)

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, Any]):
        super().__init__(name, bases, namespace)
        cls._converted_classes.append(cls)
        cls._cairo_bases[cls] = bases
