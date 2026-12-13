"""GPU depth-layer composition for vector scenes opting into depth peeling."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

if TYPE_CHECKING:
    from manim.renderer.opengl.renderer import OpenGLRenderer
    from manim.scene.scene import Scene

import moderngl

from manim.mobject.opengl.opengl_vectorized_mobject import OpenGLVMobject
from manim.renderer.opengl.camera import OpenGLCamera

_VERTEX = """#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
_GATHER = """#version 330
uniform sampler2D layer_color;
uniform sampler2D layer_depth;
out vec4 result;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    if (texelFetch(layer_depth, p, 0).r >= 1.0) discard;
    vec4 c = texelFetch(layer_color, p, 0);
    result = vec4(c.rgb * c.a, c.a);
}
"""
_RESOLVE = """#version 330
uniform sampler2D accumulated;
uniform int scale;
uniform vec4 background;
out vec4 result;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) * scale;
    vec4 c = vec4(0.0);
    for (int y = 0; y < scale; y++)
        for (int x = 0; x < scale; x++)
            c += texelFetch(accumulated, p + ivec2(x, y), 0);
    c /= float(scale * scale);
    float a = c.a + background.a * (1.0 - c.a);
    vec3 rgb = c.rgb + background.rgb * background.a * (1.0 - c.a);
    result = vec4(a > 0.0 ? rgb / a : vec3(0.0), a);
}
"""


class _Releasable(Protocol):
    def release(self) -> None: ...


_Resource = TypeVar("_Resource", bound=_Releasable)


class DepthPeeler:
    def __init__(self, renderer: OpenGLRenderer) -> None:
        self.renderer = renderer
        self.resources = ExitStack()
        self.size: tuple[int, int] | None = None
        self.last_layers = 0

    def close(self) -> None:
        self.resources.close()
        self.size = None

    def _allocate(self, size: tuple[int, int]) -> None:
        if self.size == size:
            return
        self.close()
        ctx = self.renderer.context
        try:

            def own(resource: _Resource) -> _Resource:
                self.resources.callback(resource.release)
                return resource

            self.colors = [own(ctx.texture(size, 4, dtype="f4")) for _ in range(2)]
            self.depths = [own(ctx.depth_texture(size)) for _ in range(2)]
            for depth in self.depths:
                depth.compare_func = ""
            self.frames = [
                own(ctx.framebuffer(self.colors[i], self.depths[i])) for i in range(2)
            ]
            self.accumulated = own(ctx.texture(size, 4, dtype="f4"))
            self.accumulation = own(ctx.framebuffer(self.accumulated))
            gather = own(ctx.program(vertex_shader=_VERTEX, fragment_shader=_GATHER))
            self.gather = own(ctx.vertex_array(gather, []))
            self.resolve_program = own(
                ctx.program(vertex_shader=_VERTEX, fragment_shader=_RESOLVE)
            )
            self.resolve = own(ctx.vertex_array(self.resolve_program, []))
            gather["layer_color"] = 0
            gather["layer_depth"] = 1
            self.resolve_program["accumulated"] = 0
            self.size = size
        except BaseException:
            self.close()
            raise

    def draw(self, scene: Scene) -> None:
        r = self.renderer
        if scene.meshes:
            raise ValueError(
                "Depth peeling currently supports vector mobjects, not meshes"
            )
        world: list[OpenGLVMobject] = []
        overlays: list[OpenGLVMobject] = []
        for root in scene.mobjects:
            if not root.should_render:
                continue
            family = root.family_members_with_points()
            if any(not isinstance(m, OpenGLVMobject) for m in family):
                raise ValueError("Depth peeling requires vector mobjects")
            fixed = [bool(m.is_fixed_in_frame) for m in family]
            if family and isinstance(root, OpenGLVMobject) and len(set(fixed)) == 1:
                (overlays if fixed[0] else world).append(root)
            else:
                for mobject in family:
                    (overlays if mobject.is_fixed_in_frame else world).append(
                        cast(OpenGLVMobject, mobject)
                    )
        target = r.frame_buffer_object
        scale = r.depth_peeling_scale
        self._allocate(tuple(v * scale for v in target.size))
        ctx = r.context
        old_alias = r.anti_alias_width
        ctx.enable(moderngl.BLEND)
        # ModernGL does not expose reading the depth function; restore Manim's default.
        old_blend = (
            moderngl.SRC_ALPHA,
            moderngl.ONE_MINUS_SRC_ALPHA,
            moderngl.ONE,
            moderngl.ONE,
        )
        self.accumulation.clear(0, 0, 0, 0)
        try:
            r.anti_alias_width = 0.00001
            ctx.depth_func = "<="
            r._peeling_pass = True
            self.depths[1].use(0)
            for i in range(r.depth_peeling_layers + 1):
                index = i % 2
                r._peeling_previous = i > 0
                if i:
                    self.depths[1 - index].use(0)
                frame = self.frames[index]
                r.frame_buffer_object = frame
                frame.use()
                frame.clear(0, 0, 0, 0, depth=1)
                ctx.disable(moderngl.BLEND)
                r.refresh_perspective_uniforms(cast(OpenGLCamera, scene.camera))
                with ctx.query(samples=True) as query:
                    for drawable in world:
                        r.render_mobject(drawable)
                if query.samples == 0:
                    self.last_layers = i
                    break
                if i == r.depth_peeling_layers:
                    raise RuntimeError(
                        "Depth peeling layer limit reached; increase depth_peeling_layers"
                    )
                self.accumulation.use()
                self.colors[index].use(0)
                self.depths[index].use(1)
                ctx.disable(moderngl.DEPTH_TEST)
                ctx.enable(moderngl.BLEND)
                ctx.blend_func = (moderngl.ONE_MINUS_DST_ALPHA, moderngl.ONE)
                self.gather.render(vertices=3)
            target.use()
            ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.accumulated.use(0)
            self.resolve_program["scale"] = scale
            self.resolve_program["background"] = tuple(r.background_color)
            self.resolve.render(vertices=3)
        finally:
            r._peeling_pass = False
            r._peeling_previous = False
            r.anti_alias_width = old_alias
            r.frame_buffer_object = target
            target.use()
            ctx.depth_func = "<"
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = old_blend
        r.refresh_perspective_uniforms(cast(OpenGLCamera, scene.camera))
        for overlay in overlays:
            r.render_mobject(overlay)
