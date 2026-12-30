Writing a renderer
==================

A renderer draws frames: it is given only what to draw and never reads the scene,
mobjects or the camera. For each frame the :class:`.Manager` makes a list of
render :mod:`snapshots <manim.renderer.snapshot>` and a :class:`.RenderConfig`,
and calls :meth:`renderer.render(nodes, config) <.Renderer.render>`. Everything
else (the animation clock, the play cache, sections, sound, output files) is
handled by the manager and never passed to the renderer.

In this guide we'll build a renderer that draws each mobject as a filled
rectangle the size of its bounding box. Save the renderer and its factory in
``plain_renderer.py``.

The renderer
------------

A :class:`.Renderer` has three members:

``state``
    Where the renderer is in its life, a :class:`.RendererState`: ``UNOPENED``
    :math:`\Rightarrow` ``OPEN`` :math:`\Rightarrow` ``CLOSING``
    :math:`\Rightarrow` ``CLOSED`` or ``CLOSE_FAILED``.
``render(nodes, config)``
    Draws the snapshots in order and returns a :class:`.Frame`.
``close()``
    Releases all resources.

The renderer keeps its own state up to date, since only it knows when its
resources are open or released. The manager reads that state and gives work only
to a renderer whose state :attr:`~.RendererState.accepts_work`. The renderer
itself must also refuse work in other states, as a call can come from elsewhere
(:meth:`.Scene.get_image`).

.. code-block:: python

    from collections.abc import Sequence

    import numpy as np

    from manim.renderer.protocol import PixelFrame, RenderConfig, Renderer, RendererState
    from manim.renderer.snapshot import RNode


    class PlainRenderer(Renderer):
        def __init__(self, shade: int) -> None:
            self.shade = shade
            self._state = RendererState.UNOPENED

        @property
        def state(self) -> RendererState:
            return self._state

        def render(self, nodes: Sequence[RNode], config: RenderConfig, /) -> PixelFrame:
            if not self._state.accepts_work:
                raise RuntimeError("The renderer does not accept work.")

            self._state = RendererState.OPEN
            width, height = config.pixel_width, config.pixel_height
            camera = config.camera
            scale = np.array([width / camera.frame_width, height / camera.frame_height])

            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            for node in nodes:
                points = node.payload.points
                if points.ndim != 2 or len(points) == 0:
                    continue
                # the bounding box of the node's points, in pixels
                xy = (points[:, :2] - np.asarray(camera.center)[:2]) * scale
                low = np.floor(xy.min(axis=0) + [width / 2, height / 2]).astype(int)
                high = np.ceil(xy.max(axis=0) + [width / 2, height / 2]).astype(int)
                # clipped to the frame; row zero is the top
                x0, x1 = np.clip([low[0], high[0]], 0, width)
                y0, y1 = np.clip([height - high[1], height - low[1]], 0, height)
                pixels[y0:y1, x0:x1] = [self.shade, self.shade, self.shade, 255]
            return PixelFrame(pixels)

        def close(self) -> None:
            self._state = RendererState.CLOSED

Renderer input
~~~~~~~~~~~~~~

Each :class:`.RNode` has a ``payload``.
The built-in payloads consist of a path (:class:`.RPath`), a point cloud
(:class:`.RPoints`), an image (:class:`.RImage`), a mesh (:class:`.RMesh`) or a
camera view (:class:`.RCameraView`). Nodes come in **drawing order**:

1. *Scene order*: family order, stably sorted by ``z_index`` (unless the camera's
   ``use_z_index`` is off). Under a flat camera that is the order to paint in.
2. *Depth*: under a perspective camera (i.e., ``config.camera.focal_distance``
   is not ``None``), a renderer that paints far to near sorts nodes with a
   ``depth_reference`` by it; nodes without one keep their order and come after
   them, as the built-in renderers do. Two intersecting shapes are not resolved;
   one is drawn over the other.
3. *Depth test*: meshes with ``depth_test`` hide each other per pixel on renderers
   with a depth buffer.

Nodes which are **fixed in the frame** (``node.is_fixed_in_frame``) are drawn
after all others, in scene order among themselves, and are never ordered or
hidden by the depth of the scene.
They are drawn as if the camera had its default frame, centered at the origin.
A mesh that is fixed in the frame will occlude its own geometry, but it will not
be used in depth tests for other mobjects.

``node.key`` tells the renderer whether a node has changed since it was last
drawn: equal keys mean the same drawing from the same view, so a renderer can
keep what it made for a node (a path, a texture, etc.) and reuse it as long as
the key is unchanged. A key of ``None`` is never equal to another key; a node
with such a key is drawn anew every frame.

Colors and light
~~~~~~~~~~~~~~~~~

A path's ``fill``, its stroke's ``paint`` and its background stroke's ``paint`` are
:class:`.RSolidColor` (one RGBA color), :class:`.RLinearGradient` (color stops evenly
spaced from ``start`` to ``end``, scene points) or :class:`.RColorField` (a grid of
colors in the scene, sampled where the path is drawn; see :class:`.ColorField`
for the exact sampling). A path's and a mesh's ``material`` is an
:class:`.UnlitMaterial` or a :class:`.PbrMaterial`. ``config.lights``
(:class:`.LightState`) and ``config.ambient`` light those with a
:class:`.PbrMaterial`; without lights, nothing is shaded. Nodes fixed in the frame
are never lit. See :doc:`colors_materials_lights` for what the built-in
renderers approximate.

``config.camera_views`` lists the pictures of camera views
(:class:`.ImageMobjectFromCamera`): draw each :class:`.CameraView` from its own
``nodes`` and ``config``, then show it on each :class:`.RCameraView` node whose
``view_uid`` is the view's ``uid`` (the view's node and its copies). A renderer
that cannot draw something it is given raises :class:`~.CapabilityError`.

The frame
~~~~~~~~~

``render`` returns a :class:`.Frame`, which has a ``size`` and a ``pixels()``
method that returns the frame as an RGBA array, with row zero at the top.

- If the pixels are already in memory, return a :class:`.PixelFrame` that holds
  them.
- If the frame is somewhere else, for example on the GPU, return your own
  :class:`.Frame` class that reads the pixels when ``pixels()`` is first called.

The manager calls ``pixels()`` before it asks for the next frame or closes the
renderer, so the frame only needs to stay readable until then.
The array returned by ``pixels()`` belongs to the caller: the renderer must not
change it afterwards.

The factory
-----------

A :class:`.RendererFactory` is an immutable description of a renderer and its
settings. For example, ``Plain(shade=200)`` specifies a light gray fill for
the boxes. Before creating a renderer, Manim can check the factory's
``capabilities`` to see whether it supports live preview.

Each scene gets its own renderer. To take a snapshot with :meth:`.Scene.get_image`
without disturbing a render in progress, Manim asks the factory for a second
renderer. Outside a render, :func:`.draw_image` can reuse an image renderer
if the factory is hashable. A frozen dataclass works well here because our
only setting, ``shade``, is an integer.

.. code-block:: python

    from collections.abc import Mapping
    from dataclasses import dataclass
    from typing import Any

    from manim.renderer.protocol import (
        PreviewRequest,
        Renderer,
        RendererCapabilities,
        RendererFactory,
    )


    @dataclass(frozen=True)
    class Plain(RendererFactory):
        shade: int = 255

        @property
        def name(self) -> str:
            return "plain"

        @property
        def capabilities(self) -> RendererCapabilities:
            return RendererCapabilities(live_preview=False)

        @property
        def cache_identity(self) -> Mapping[str, Any]:
            # The options that change the pixels: a cached movie made with
            # another shade is not reused.
            return {"shade": self.shade}

        def create(self, preview: PreviewRequest | None = None) -> Renderer:
            if preview is not None:
                raise ValueError("The plain renderer has no preview window.")
            return PlainRenderer(self.shade)

To try it out, save this scene in ``scene.py``:

.. code-block:: python

    from manim import Create, Scene, Square


    class MyScene(Scene):
        def construct(self) -> None:
            self.play(Create(Square()))

With both files in the same directory, you can render the scene from a Python
shell without installing or registering the renderer:

.. code-block:: python

    from plain_renderer import Plain
    from scene import MyScene

    MyScene(renderer=Plain(shade=200)).render()

.. _local-renderer:

Trying the renderer from the command line
-----------------------------------------

To use ``Plain`` with the Manim CLI, we need a way to turn command-line
options into a factory. Manim passes a mapping with lowercase keys and string
values. Add this function to ``plain_renderer.py`` to check the options and
convert ``shade`` to an integer:

.. code-block:: python

    def configure(options: Mapping[str, str]) -> Plain:
        unknown = options.keys() - {"shade"}
        if unknown:
            raise ValueError(f"Unknown options: {', '.join(sorted(unknown))}")
        shade = int(options.get("shade", "255"))
        if not 0 <= shade <= 255:
            raise ValueError("shade must be between 0 and 255")
        return Plain(shade=shade)

Run this command from the directory containing both files:

.. code-block:: bash

    manim --renderer=plain_renderer:configure --renderer-option shade=200 scene.py MyScene

The part before the colon names the Python module, without the ``.py`` suffix.
The part after it names the callable. Manim imports ``plain_renderer`` and
calls ``configure({"shade": "200"})``, giving us the same ``Plain(shade=200)``
factory we used in the Python shell. No installation is necessary.

This also works with a package or a class method. For example, if you move
``configure`` onto ``Plain`` as a class method in ``mypackage.boxes``, use
``--renderer=mypackage.boxes:Plain.configure``. Python names are case-sensitive.

.. _registering-a-renderer:

Sharing the renderer
--------------------

If you want to use the renderer across projects, you can give it a short
name and distribute it as a Python package. Register the same ``configure``
function as an entry point in the ``manim.renderers`` group. For our example,
save this ``pyproject.toml`` next to ``plain_renderer.py``:

.. code-block:: toml

    [build-system]
    requires = ["setuptools>=61"]
    build-backend = "setuptools.build_meta"

    [tool.setuptools]
    py-modules = ["plain_renderer"]

    [project]
    name = "manim-plain-example"
    version = "0.1.0"

    [project.entry-points."manim.renderers"]
    plain = "plain_renderer:configure"

Quote ``"manim.renderers"`` so TOML treats the dot as part of the group name.
The entry point name, ``plain``, must match the factory's ``name`` property.
Choose a unique lowercase name. Manim reserves ``cairo`` and ``opengl`` and
reports an error if two packages register the same third-party name.

With Manim's virtual environment active, run these commands from the
directory containing ``pyproject.toml`` to install the package and render
``scene.py``:

.. code-block:: bash

    uv pip install .
    manim --renderer=plain --renderer-option shade=200 scene.py MyScene

You can now use ``--renderer=plain`` from any project in this environment.
Both forms call the same function and use the resulting factory's ``name``
and ``cache_identity`` for the animation cache. See :ref:`renderer-options`
to set a default shade in ``manim.cfg``.

The preview window
------------------

A renderer can show frames in a window while the scene renders (the live preview).
A preview-capable renderer must have ``live_preview`` in its capabilities; a
renderer that must draw on the main thread (as OpenGL windows must) specifies
this with ``main_thread``, and interactive scenes then run there. When a scene
renders with a live preview, the factory's ``create`` is given a
:class:`.PreviewRequest`, which contains the information needed for the window:

- where the window sends keyboard and mouse input (the scene), and
- a function that returns the current camera state, to turn window positions into
  scene points.

The renderer it creates then has a ``preview`` attribute
(:class:`.PreviewRenderer`): a :class:`.Preview` handle that the manager uses to
show frames (``present``) and, while a frame stays on screen, to let the window
handle its events (``poll``). Check for it this way:

.. code-block:: python

    from manim.renderer.protocol import PreviewRenderer

    renderer = factory.create(request)
    if isinstance(renderer, PreviewRenderer) and renderer.preview is not None:
        renderer.preview.show()

.. note::

    Manim's tests run a fuller version of this renderer through scenes, the play
    cache, images and evaluation, to check that the interface is enough to write
    one (``tests/helpers/plain_renderer.py``).
