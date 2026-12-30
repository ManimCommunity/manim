"""Renderer selection by factory or by name.

A factory is a renderer selection with its options. It is immutable and knows what
its renderers can do without creating one; :meth:`create` makes a renderer (each
scene gets its own). A scene is given a factory or a renderer name::

    Scene(renderer="opengl")
    Scene(renderer=OpenGL(anti_alias_width=2))

Built-in renderers are imported when created. For other names only the selected
``manim.renderers`` entry point is loaded, to configure the factory.
"""

from __future__ import annotations

import atexit
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, Any

from manim.constants import _BUILTIN_RENDERERS, RendererType
from manim.renderer.opengl.window_settings import _WindowSettings
from manim.renderer.protocol import (
    PreviewRequest,
    Renderer,
    RendererCapabilities,
    RendererFactory,
)

if TYPE_CHECKING:
    from manim._config.utils import ManimConfig
    from manim.camera import Camera
    from manim.mobject.mobject import Mobject
    from manim.renderer.protocol import RenderConfig
    from manim.renderer.snapshot import RNode
    from manim.typing import RGBAPixelArray

__all__ = [
    "Cairo",
    "OpenGL",
    "backend",
    "close_image_renderers",
    "draw_image",
    "image_of",
]


#: Renderers that draw images apart from a run, kept by factory and thread: a loop of
#: images (``Mobject.get_image`` in a notebook, say) reuses one, with its OpenGL
#: context and compiled shaders.
_IMAGE_RENDERERS: dict[tuple[RendererFactory, int], Renderer] = {}


@dataclass(frozen=True)
class Cairo:
    """The Cairo renderer: draws on the CPU, has no preview window."""

    @property
    def name(self) -> str:
        return "cairo"

    @property
    def capabilities(self) -> RendererCapabilities:
        return RendererCapabilities(live_preview=False)

    @property
    def cache_identity(self) -> Mapping[str, Any]:
        return {}

    def create(self, preview: PreviewRequest | None = None) -> Renderer:
        if preview is not None:
            raise ValueError("The Cairo renderer has no preview window.")
        from manim.renderer.cairo.renderer import CairoRenderer

        return CairoRenderer()


def _window_settings_from_config() -> _WindowSettings:
    from manim._config import config

    return _WindowSettings.from_config(config)


@dataclass(frozen=True)
class OpenGL:
    """The OpenGL renderer, which can show frames in a preview window.

    Parameters
    ----------
    wireframe
        Draw the edges of triangles only, for debugging.
    anti_alias_width
        The width of the antialiased edge of shapes, in pixels.
    window
        The size and place of a preview window. By default, taken from the
        configuration when the factory is made (``window_size``, ``window_monitor``,
        ``fullscreen``, ``window_position``), so that later changes to it leave
        the factory as it was selected.
    """

    wireframe: bool = False
    anti_alias_width: float = 1.5
    window: _WindowSettings = field(default_factory=_window_settings_from_config)

    @property
    def name(self) -> str:
        return "opengl"

    @property
    def capabilities(self) -> RendererCapabilities:
        return RendererCapabilities(live_preview=True, main_thread=True)

    @property
    def cache_identity(self) -> Mapping[str, Any]:
        return {"wireframe": self.wireframe, "anti_alias_width": self.anti_alias_width}

    def create(self, preview: PreviewRequest | None = None) -> Renderer:
        from manim.renderer.opengl.renderer import OpenGLRenderer

        renderer = OpenGLRenderer(
            wireframe=self.wireframe, anti_alias_width=self.anti_alias_width
        )
        if preview is not None:
            renderer._request_preview(preview, self.window)
        return renderer


# Repeated get_image() calls should not rescan all installed distributions.
@cache
def _renderer_entry_point(name: str) -> EntryPoint:
    """Find one provider by name, without importing any renderer packages."""
    entries = entry_points(group="manim.renderers")
    matches = [ep for ep in entries if ep.name.lower() == name]
    if not matches:
        names = set(_BUILTIN_RENDERERS)
        names.update(ep.name.lower() for ep in entries)
        raise ValueError(
            f"Unknown renderer {name!r}. Available renderers: {', '.join(sorted(names))}."
        )
    if len(matches) > 1:
        providers = sorted(ep.dist.name if ep.dist else ep.value for ep in matches)
        raise ValueError(
            f"Multiple providers for renderer {name!r}: {', '.join(providers)}."
        )
    return matches[0]


def _installed_factory(name: str, options: Mapping[str, str]) -> RendererFactory:
    entry = _renderer_entry_point(name)
    try:
        configure = entry.load()
    except Exception as exc:
        raise ImportError(
            f"Cannot load renderer {name!r} from {entry.value!r}: {exc}"
        ) from exc
    if not callable(configure):
        raise TypeError(f"Entry point for renderer {name!r} must be callable.")
    try:
        factory = configure(options)
    except ValueError as exc:
        raise ValueError(f"Invalid options for renderer {name!r}: {exc}") from exc
    if not isinstance(factory, RendererFactory) or factory.name != name:
        raise TypeError(
            f"The provider for {name!r} must return a RendererFactory named {name!r}."
        )
    return factory


def backend(
    selection: str | RendererType | RendererFactory | None, config: ManimConfig
) -> RendererFactory:
    """The factory a scene's ``renderer`` argument selects.

    ``None`` selects ``config.renderer``. A name selects the built-in factory or
    the one configured by an installed ``manim.renderers`` entry point. An
    explicit factory selects itself.

    Raises
    ------
    TypeError
        If ``selection`` is a renderer instance or something else.
    """
    if selection is None:
        selection = config.renderer
    if isinstance(selection, RendererType):
        selection = selection.value
    if isinstance(selection, str):
        name = selection.lower()
        options = config.renderer_options.get(name, {})
        if name not in _BUILTIN_RENDERERS:
            return _installed_factory(name, options)
        if options:
            raise ValueError(
                f"Unsupported options for renderer {name!r}: {', '.join(sorted(options))}."
            )
        selection = _BUILTIN_RENDERERS[name]
    if selection is RendererType.CAIRO:
        return Cairo()
    if selection is RendererType.OPENGL:
        return OpenGL(
            wireframe=bool(config.enable_wireframe),
            window=_WindowSettings.from_config(config),
        )
    if isinstance(selection, RendererFactory):
        return selection
    if isinstance(selection, Renderer):
        raise TypeError(
            f"Scene(renderer=...) takes a renderer factory or name, not a renderer "
            f"({type(selection).__name__}); pass for example "
            "manim.renderer.backends.Cairo() or 'opengl'. Each scene creates its "
            "own renderer."
        )
    raise TypeError(
        f"Scene(renderer=...) takes a renderer factory or name, not {selection!r}."
    )


def draw_image(
    factory: RendererFactory, nodes: Sequence[RNode], config: RenderConfig
) -> RGBAPixelArray:
    """The pixels of a frame drawn by an image renderer of ``factory``: one kept for
    this factory on this thread (see :func:`close_image_renderers`), or, for a
    factory that cannot be a dictionary key, one closed before this returns.

    A renderer that fails to draw is closed and forgotten.
    """
    key: tuple[RendererFactory, int] | None
    key = (factory, threading.get_ident())
    try:
        renderer = _IMAGE_RENDERERS.get(key)
    except TypeError:
        key, renderer = None, None
    if renderer is None:
        renderer = factory.create()
        if key is not None:
            _IMAGE_RENDERERS[key] = renderer
    try:
        return renderer.render(nodes, config).pixels()
    except BaseException:
        if key is not None:
            _IMAGE_RENDERERS.pop(key, None)
        renderer.close()
        raise
    finally:
        if key is None:
            renderer.close()


def image_of(
    mobjects: Sequence[Mobject],
    camera: Camera | None = None,
    renderer: str | RendererType | RendererFactory | None = None,
) -> RGBAPixelArray:
    """The pixels of ``mobjects`` seen by ``camera`` (by default a new
    :class:`.Camera`), drawn by an image renderer of ``renderer`` (as
    :class:`.Scene` takes it; by default the one ``config.renderer`` names), at the
    configured size. What :meth:`.Mobject.get_image` draws.
    """
    from manim._config import config
    from manim.camera import Camera
    from manim.renderer.frame import FrameBuilder

    frame = FrameBuilder(config.pixel_width, config.pixel_height).build(
        Camera() if camera is None else camera, mobjects
    )
    return draw_image(backend(renderer, config), *frame)


def close_image_renderers() -> None:
    """Close the image renderers that :func:`draw_image` kept for this thread.

    Renderers kept for other threads are closed by those threads; the ones still
    open when the interpreter exits are left to it.
    """
    thread = threading.get_ident()
    for key in [key for key in _IMAGE_RENDERERS if key[1] == thread]:
        _IMAGE_RENDERERS.pop(key).close()


atexit.register(close_image_renderers)
