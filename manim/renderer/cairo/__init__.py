"""Cairo rendering backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from manim.renderer.cairo.renderer import CairoRenderer

__all__ = ["CairoRenderer"]


def __getattr__(name: str) -> Any:
    if name != "CairoRenderer":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # Import on first use: importing manim.renderer.cairo (for its
    # submodules) does not load the renderer.
    from manim.renderer.cairo.renderer import CairoRenderer

    value: Any = CairoRenderer

    globals()[name] = value
    return value
