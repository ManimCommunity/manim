from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import moderngl_window as mglw
from moderngl_window.context.pyglet.window import Window as PygletWindow
from moderngl_window.timers.clock import Timer
from pyglet import gl
from screeninfo import Monitor, get_monitors

from manim._config import config, logger
from manim._version import __version__
from manim.constants import ORIGIN
from manim.renderer.opengl.window_settings import _WindowSettings

if TYPE_CHECKING:
    from collections.abc import Callable

    import moderngl

    from manim.renderer.protocol import PreviewInput
    from manim.typing import Point3D

    #: Maps a window position, as fractions of its width and height from the
    #: bottom left, to a scene point (or, with ``relative``, a scene offset).
    ToScene = Callable[[float, float, bool], Point3D]

__all__ = ["Window"]


def _activate_pyglet_context(context: Any) -> None:
    if sys.platform == "win32":
        from pyglet.gl import wgl

        # glcontext can change the native binding without updating Pyglet's cache.
        # set_current() alone may then skip the wglMakeCurrent call we need: it
        # makes the context current only if Pyglet thinks it is not. Pyglet has no
        # public handle to the native context, so this reads the one set_current()
        # itself uses (pyglet.gl.win32._BaseWin32Context._context).
        native = getattr(context, "_context", None)
        if native is None:
            raise RuntimeError(
                "Cannot activate the window's OpenGL context: this Pyglet version "
                "does not keep the native WGL context in Win32Context._context."
            )
        if not wgl.wglMakeCurrent(context.canvas.hdc, native):
            raise RuntimeError("Failed to activate the window's OpenGL context.")
    context.set_current()


class Window(PygletWindow):
    """The preview window: shows the frames it is given and sends input to the
    scene.

    It knows nothing of renderers. ``scene_input`` receives the scene's input
    callbacks (``on_mouse_motion``, ``on_key_press``, ...) with scene points;
    ``to_scene`` turns window positions into scene points, as the scene's camera
    sees them.
    """

    fullscreen = False
    resizable = True
    gl_version = (3, 3)
    vsync = True
    cursor = True

    def __init__(
        self,
        scene_input: PreviewInput,
        window_size: str | tuple[int, ...] | None = None,
        *,
        to_scene: ToScene | None = None,
        _settings: _WindowSettings | None = None,
        **kwargs: Any,
    ) -> None:
        self._input = scene_input
        self._to_scene: ToScene = to_scene or (lambda x, y, relative: ORIGIN.copy())
        #: The keys held down now.
        self.pressed_keys: set[int] = set()
        self._settings = (
            _WindowSettings.from_config(config) if _settings is None else _settings
        )
        if window_size is None:
            window_size = self._settings.size
        monitors = get_monitors()
        mon_index = self._settings.monitor
        monitor = monitors[min(mon_index, len(monitors) - 1)]

        invalid_window_size_error_message = (
            "window_size must be specified either as 'default', a string of the form "
            "'width,height', or a tuple of 2 ints of the form (width, height)."
        )

        if isinstance(window_size, tuple):
            if len(window_size) != 2:
                raise ValueError(invalid_window_size_error_message)
            size = window_size
        elif window_size == "default":
            # make window_width half the width of the monitor
            # but make it full screen if --fullscreen
            window_width = monitor.width
            if not self._settings.fullscreen:
                window_width //= 2

            #  by default window_height = 9/16 * window_width
            window_height = int(
                window_width
                * self._settings.frame_height
                // self._settings.frame_width,
            )
            size = (window_width, window_height)
        elif len(window_size.split(",")) == 2:
            (window_width, window_height) = tuple(map(int, window_size.split(",")))
            size = (window_width, window_height)
        else:
            raise ValueError(invalid_window_size_error_message)

        try:
            # Pixel-format extension lookup needs a current native context, even
            # when a previous standalone render left Pyglet's shadow context idle.
            if gl.current_context is not None:
                _activate_pyglet_context(gl.current_context)
            super().__init__(size=size)

            self.title = f"Manim Community {__version__}"
            self.size = size

            mglw.activate_context(window=self)
            self.timer = Timer()
            self.config = mglw.WindowConfig(ctx=self.ctx, wnd=self, timer=self.timer)
            self.timer.start()

            self.swap_buffers()

            initial_position = self.find_initial_position(size, monitor)
            self.position = initial_position
        except BaseException:
            # Pyglet may have opened the window before setup failed. Close it
            # here, since the caller will receive an exception instead of a Window.
            if getattr(self, "_window", None) is not None:
                try:
                    self.close()
                except BaseException:
                    logger.exception(
                        "Failed to close an incompletely initialized window"
                    )
            raise

    def _activate_context(self) -> None:
        _activate_pyglet_context(self._window.context)

    def present(self, framebuffer: moderngl.Framebuffer) -> None:
        """Copy the picture of ``framebuffer`` into the window, scaled to fill it,
        and show it. (Not moderngl_window's ``show``, which shows the window.)
        """
        size = self.fbo.size
        if size == framebuffer.size:
            self.ctx.copy_framebuffer(self.fbo, framebuffer)
        else:
            self._blit(framebuffer, size)
        # Swap with the window's own framebuffer bound: copy_framebuffer leaves
        # the source bound, and macOS then shows nothing.
        self.fbo.use()
        self.swap_buffers()

    def _blit(self, framebuffer: moderngl.Framebuffer, size: tuple[int, int]) -> None:
        source_width, source_height = framebuffer.size
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, framebuffer.glo)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.fbo.glo)
        gl.glBlitFramebuffer(
            0,
            0,
            source_width,
            source_height,
            0,
            0,
            size[0],
            size[1],
            gl.GL_COLOR_BUFFER_BIT,
            gl.GL_LINEAR,
        )
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    def _scene_point(self, x: float, y: float, relative: bool = False) -> Point3D:
        """The scene point under window pixel ``(x, y)`` (origin bottom left), or
        the scene offset of a move by ``(x, y)`` pixels if ``relative``.
        """
        width, height = self.size
        return self._to_scene(x / width, y / height, relative)

    # Input goes to the scene, as scene points.
    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        super().on_mouse_motion(x, y, dx, dy)
        self._input.on_mouse_motion(
            self._scene_point(x, y), self._scene_point(dx, dy, relative=True)
        )

    def on_mouse_scroll(self, x: int, y: int, x_offset: float, y_offset: float) -> None:
        super().on_mouse_scroll(x, y, x_offset, y_offset)
        self._input.on_mouse_scroll(
            self._scene_point(x, y),
            self._scene_point(x_offset, y_offset, relative=True),
        )

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        self.pressed_keys.add(symbol)
        event_handled: bool = super().on_key_press(symbol, modifiers)
        self._input.on_key_press(symbol, modifiers)
        return event_handled

    def on_key_release(self, symbol: int, modifiers: int) -> None:
        self.pressed_keys.discard(symbol)
        super().on_key_release(symbol, modifiers)
        self._input.on_key_release(symbol, modifiers)

    def on_mouse_drag(
        self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int
    ) -> None:
        super().on_mouse_drag(x, y, dx, dy, buttons, modifiers)
        self._input.on_mouse_drag(
            self._scene_point(x, y),
            self._scene_point(dx, dy, relative=True),
            buttons,
            modifiers,
        )

    def find_initial_position(
        self, size: tuple[int, int], monitor: Monitor
    ) -> tuple[int, int]:
        custom_position = self._settings.position
        window_width, window_height = size
        # Position might be specified with a string of the form x,y for integers x and y
        if len(custom_position) == 1:
            raise ValueError(
                "window_position must specify both Y and X positions (Y/X -> UR). Also accepts LEFT/RIGHT/ORIGIN/UP/DOWN.",
            )
        # in the form Y/X (UR)
        if custom_position in ["LEFT", "RIGHT"]:
            custom_position = "O" + custom_position[0]
        elif custom_position in ["UP", "DOWN"]:
            custom_position = custom_position[0] + "O"
        elif custom_position == "ORIGIN":
            custom_position = "O" * 2
        elif "," in custom_position:
            pos_y, pos_x = tuple(map(int, custom_position.split(",")))
            return (pos_x, pos_y)

        # Alternatively, it might be specified with a string like
        # UR, OO, DL, etc. specifying what corner it should go to
        char_to_n = {"L": 0, "U": 0, "O": 1, "R": 2, "D": 2}
        width_diff: int = monitor.width - window_width
        height_diff: int = monitor.height - window_height

        return (
            monitor.x + char_to_n[custom_position[1]] * width_diff // 2,
            -monitor.y + char_to_n[custom_position[0]] * height_diff // 2,
        )

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        super().on_mouse_press(x, y, button, modifiers)
        point = self._scene_point(x, y)
        mouse_button_map = {
            1: "LEFT",
            2: "MOUSE",
            4: "RIGHT",
        }
        self._input.on_mouse_press(point, mouse_button_map[button], modifiers)
