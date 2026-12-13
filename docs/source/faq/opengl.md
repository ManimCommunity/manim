# FAQ: OpenGL rendering

## Are there any resources on how the OpenGL renderer in the community maintained version can be used?

Yes. Unfortunately, at this point, the official online documentation does
not contain the relevant base classes like `OpenGLMobject` and `OpenGLVMobject`
or specific OpenGL classes like `OpenGLSurface`, but documentation for some of
them is available in form of docstrings
[in the source code](https://github.com/ManimCommunity/manim/tree/main/manim/mobject/opengl).

Furthermore, [this user guide by *aquabeam*](https://web.archive.org/web/20250708135737/https://www.aquabeam.me/manim/opengl_guide/)
can be helpful to get started using the OpenGL renderer.

---

## I am trying to run an interactive scene with `--renderer=opengl` and `Scene.interactive_embed`, but an error (`sqlite3.ProgrammingError`) is raised. How can I fix this?

This seems to be an issue with a recent IPython release,
in our experience it helps to downgrade the installed `IPython`
package to `8.0.1`: `pip install IPython==8.0.1`.


## How can I render overlapping transparent vector objects in 3D?

For vector-only scenes, an opt-in depth-peeling path extracts successive depth
layers and composites them on the GPU, independent of object submission order:

```python
from manim import *
from manim.renderer.opengl import OpenGLRenderer

class DepthExample(ThreeDScene):
    def __init__(self, **kwargs):
        super().__init__(renderer=OpenGLRenderer(depth_peeling=True), **kwargs)

    def construct(self):
        self.set_camera_orientation(phi=PI / 4, theta=PI / 4)
        self.add(VGroup(*[
            Cube(fill_color=color, fill_opacity=0.5).shift(i * 2 * IN)
            for i, color in enumerate([RED, BLUE, GREEN])
        ]))
```

Run with `--renderer=opengl`. This path retains material alpha and uses geometric
edge clipping with box-filtered supersampling instead of writing analytic soft
edges into the depth buffer. `depth_peeling_scale` can be 1, 2 (default), or 4.
Larger scales cost memory and time. Buffers are reused between frames and released
with the renderer. Fixed-in-frame vector objects are drawn afterward as overlays.

Depth peeling redraws the geometry for each layer and is slower than the default
single-pass renderer. The default limit is 32 layers; exceeding it raises an error
instead of silently dropping geometry. Increase `depth_peeling_layers` if needed.
Depth differences below approximately 1e-7 in window depth cannot be distinguished
reliably. Coincident surfaces retain submission-order tie semantics. This path
currently rejects mesh and textured/non-vector objects. It does not replace the
normal 2D painter-order renderer or change Cairo rendering.
