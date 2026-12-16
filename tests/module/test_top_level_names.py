"""What ``from manim import *`` gives for renderers: names to select them by, not
the renderers themselves.
"""

from __future__ import annotations

import manim


def test_renderers_are_selected_by_name_not_imported_from_manim() -> None:
    assert manim.RendererType("cairo") is manim.RendererType.CAIRO
    assert not hasattr(manim, "CairoRenderer")
    assert not hasattr(manim, "OpenGLRenderer")
