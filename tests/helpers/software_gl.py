"""Draw the tests' OpenGL with Apple's software renderer (macOS only).

The macOS CI runners have no GPU, so their OpenGL is Apple's software renderer,
which can differ from a GPU in what it draws. ``MANIM_TEST_SOFTWARE_GL=1`` makes
every standalone OpenGL context of a test run use it, so such differences show
locally too::

    MANIM_TEST_SOFTWARE_GL=1 uv run pytest

The contexts are made through moderngl's ``context=`` argument, with an object
that does what glcontext's own contexts do (``load``, ``__enter__``,
``__exit__``, ``release``), so moderngl switches and releases them as any other.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from typing import Any

import moderngl

__all__ = ["install_if_requested"]

ENVIRONMENT_VARIABLE = "MANIM_TEST_SOFTWARE_GL"

# CGL constants (OpenGL/CGLTypes.h, OpenGL/CGLRenderers.h).
_kCGLPFARendererID = 70
_kCGLPFAOpenGLProfile = 99
_kCGLOGLPVersion_GL4_Core = 0x4100
_kCGLRendererGenericFloatID = 0x00020400


class _SoftwareContext:
    """A CGL context of Apple's software renderer, as moderngl's ``context=``
    takes it.
    """

    def __init__(self, cgl: ctypes.CDLL, symbols: ctypes.CDLL) -> None:
        self._cgl = cgl
        self._symbols = symbols
        attributes = (ctypes.c_int * 5)(
            _kCGLPFAOpenGLProfile,
            _kCGLOGLPVersion_GL4_Core,
            _kCGLPFARendererID,
            _kCGLRendererGenericFloatID,
            0,
        )
        pixel_format, count = ctypes.c_void_p(), ctypes.c_int()
        context = ctypes.c_void_p()
        if (
            cgl.CGLChoosePixelFormat(
                attributes, ctypes.byref(pixel_format), ctypes.byref(count)
            )
            or not pixel_format
        ):
            raise RuntimeError("Apple's software renderer is not available.")
        try:
            if cgl.CGLCreateContext(pixel_format, None, ctypes.byref(context)):
                raise RuntimeError("Could not create a software OpenGL context.")
        finally:
            cgl.CGLDestroyPixelFormat(pixel_format)
        if context.value is None:
            raise RuntimeError("CGL returned a null context.")
        self._context = context.value
        self._previous: int | None = None
        cgl.CGLSetCurrentContext(self._context)

    def load(self, name: str) -> int:
        address: int | None = self._symbols.dlsym(self._cgl._handle, name.encode())
        return address or 0

    def __enter__(self) -> None:
        self._previous = self._cgl.CGLGetCurrentContext()
        self._cgl.CGLSetCurrentContext(self._context)

    def __exit__(self, *_: object) -> None:
        self._cgl.CGLSetCurrentContext(self._previous)

    def release(self) -> None:
        self._cgl.CGLSetCurrentContext(None)
        self._cgl.CGLDestroyContext(self._context)


def install_if_requested() -> None:
    """Make standalone contexts software contexts if the environment variable
    asks for it. Raises on other platforms than macOS.
    """
    if os.environ.get(ENVIRONMENT_VARIABLE) != "1":
        return
    if sys.platform != "darwin":
        raise RuntimeError(f"{ENVIRONMENT_VARIABLE}=1 works on macOS only.")
    cgl = ctypes.CDLL(ctypes.util.find_library("OpenGL"))
    cgl.CGLGetCurrentContext.restype = ctypes.c_void_p
    cgl.CGLSetCurrentContext.argtypes = [ctypes.c_void_p]
    cgl.CGLDestroyContext.argtypes = [ctypes.c_void_p]
    cgl.CGLDestroyPixelFormat.argtypes = [ctypes.c_void_p]
    symbols = ctypes.CDLL(None)
    symbols.dlsym.restype = ctypes.c_void_p
    symbols.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    create_context = moderngl.create_context

    def create(*args: Any, standalone: bool = False, **kwargs: Any) -> moderngl.Context:
        if not standalone or "context" in kwargs:
            return create_context(*args, standalone=standalone, **kwargs)
        kwargs.pop("backend", None)
        context = _SoftwareContext(cgl, symbols)
        return create_context(*args, context=context, **kwargs)

    # create_standalone_context calls create_context through the module, so it
    # gets these contexts too.
    moderngl.create_context = create
