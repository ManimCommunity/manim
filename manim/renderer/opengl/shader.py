"""Shader programs of the OpenGL renderer, compiled once per context."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import moderngl

SHADER_FOLDER = Path(__file__).parent / "shaders"
#: Compiled programs, by the context that compiled them (its ``id()``) and the
#: shader's name: a program works in its own context only, and several contexts can
#: be alive at once (a scene's renderer and its image renderer).
shader_program_cache: dict[tuple[int, str], moderngl.Program] = {}
file_path_to_code_map: dict[Path, str] = {}

__all__ = ["OVER", "Shader", "release_programs"]

#: The blend function of everything drawn over the frame: Cairo's OVER on colors
#: with straight alpha (a premultiplied source over the frame) and on alpha. A
#: half-transparent fill over a transparent frame leaves alpha 0.5, as on Cairo.
OVER = (
    moderngl.SRC_ALPHA,
    moderngl.ONE_MINUS_SRC_ALPHA,
    moderngl.ONE,
    moderngl.ONE_MINUS_SRC_ALPHA,
)


def release_programs(context: moderngl.Context, release: bool = True) -> None:
    """Forget the cached programs of ``context`` and, with ``release``, release
    them (only while the context is alive).
    """
    for key in [key for key in shader_program_cache if key[0] == id(context)]:
        program = shader_program_cache.pop(key)
        if release:
            program.release()


def get_shader_code_from_file(file_path: Path) -> str:
    if file_path in file_path_to_code_map:
        return file_path_to_code_map[file_path]
    source = file_path.read_text()
    include_lines = re.finditer(
        r"^#include (?P<include_path>.*\.glsl)$",
        source,
        flags=re.MULTILINE,
    )
    for match in include_lines:
        include_path = match.group("include_path")
        included_code = get_shader_code_from_file(
            file_path.parent / include_path,
        )
        source = source.replace(match.group(0), included_code)
    file_path_to_code_map[file_path] = source
    return source


class Shader:
    def __init__(
        self,
        context: moderngl.Context,
        name: str | None = None,
        source: dict[str, Any] | None = None,
    ):
        self.context = context
        self.name = name
        self.source = source
        key = (id(context), name) if name is not None else None

        cached = shader_program_cache.get(key) if key is not None else None
        if cached is not None and cached.ctx is context:
            self.shader_program = cached
        elif self.source is not None:
            # Generate the shader from inline code if it was passed.
            self.shader_program = context.program(**self.source)
        elif self.name is not None:
            # Search for a file containing the shader.
            source_dict = {}
            source_dict_key = {
                "vert": "vertex_shader",
                "frag": "fragment_shader",
                "geom": "geometry_shader",
            }
            shader_folder = SHADER_FOLDER / self.name
            for shader_file in shader_folder.iterdir():
                shader_file_path = shader_folder / shader_file
                shader_source = get_shader_code_from_file(shader_file_path)
                source_dict[source_dict_key[shader_file_path.stem]] = shader_source
            self.shader_program = context.program(**source_dict)
        else:
            raise Exception("Must either pass shader name or shader source.")

        if key is not None:
            shader_program_cache[key] = self.shader_program

    def set_uniform(self, name: str, value: Any) -> None:
        with contextlib.suppress(KeyError):
            self.shader_program[name] = value
