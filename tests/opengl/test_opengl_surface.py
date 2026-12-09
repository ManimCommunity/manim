import numpy as np

from manim.mobject.opengl.opengl_surface import OpenGLSurface
from manim.mobject.opengl.opengl_three_dimensions import OpenGLSurfaceMesh


def test_surface_initialization(using_opengl_renderer):
    surface = OpenGLSurface(
        lambda u, v: (u, v, u * np.sin(v) + v * np.cos(u)),
        u_range=(-3, 3),
        v_range=(-3, 3),
    )

    mesh = OpenGLSurfaceMesh(surface)


def test_pointwise_become_partial_signatures_match_base():
    import inspect

    from manim.mobject.opengl.opengl_mobject import OpenGLMobject
    from manim.mobject.opengl.opengl_surface import OpenGLTexturedSurface
    from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject

    base_params = len(
        inspect.signature(OpenGLMobject.pointwise_become_partial).parameters
    )
    for cls in (OpenGLVMobject, OpenGLSurface, OpenGLTexturedSurface):
        assert (
            len(inspect.signature(cls.pointwise_become_partial).parameters)
            == base_params
        )
