Upgrading from Manim 0.22
=========================

This page lists relevant changes that may require modification of your code when
upgrading from Manim 0.22.

Mobject rendering attributes are backed by field descriptors
----------------------------------------------------------------

To improve rendering performance, a renderer may now choose to only redraw a
mobject if the mobject has changed since the last frame.
To facilitate this, the attributes used to render a mobject, such as ``points``,
``stroke_width``, and ``z_index``, are now implemented using the new :class:`.Field`
descriptor (a generalization of Python's ``property``) which increments the
attribute's *version* when its value is modified.

For the most part these attributes behave exactly as before, with a few notable
exceptions described below.

Array attributes are immutable
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To prevent situations where, e.g., a mobject's points are modified in-place
without triggering a version update, several of a mobject's array-valued
attributes have been made immutable using an :class:`.ArrayField` descriptor.
These arrays can be overridden, but not mutated. The affected attributes are
``points``, ``mob.fill.rgbas`` (color stops of paints, see below), and the
``pixel_array`` of :class:`.ImageMobject`.
Attempting to modify one of these arrays in-place will raise the error
``ValueError: assignment destination is read-only``:

.. code-block:: python

    mob.points[0] = ORIGIN  # raises ValueError
    mob.points += RIGHT  # raises ValueError

Instead, assign a new array directly to the attribute. For example:

.. code-block:: python

    points = mob.points.copy()
    points[0] = ORIGIN
    mob.points = points

    mob.points = mob.points + RIGHT

The new array is copied on assignment, so changing it afterwards does not affect
the mobject. To give the array another shape, assign a reshaped copy
(``mob.points = mob.points.reshape(...)``); changing ``shape`` or ``dtype`` of
the array directly is not supported.

Field-backed attributes should be set at instance level
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Descriptors are defined on the class level, so a subclass which overrides a
descriptor-backed attribute in its class body will lose the descriptor behavior.
Therefore, if you want to set one of these attributes for all instances of a
given subclass, it should be set per-instance and not as a class member.
Attempting to overwrite a :class:`.Field`-backed attribute in the class body of
a subclass will raise a ``TypeError`` as soon as the class is defined:

.. code-block:: python

    class ThickLine(Line):
        stroke_width = 8  # raises TypeError

Instead, set the value in ``__init__``. For example:

.. code-block:: python

    class ThickLine(Line):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stroke_width = 8

You can also still use ``set_default`` to set attribute defaults per-class:

.. code-block:: python

    class ThickLine(Line):
        pass

    ThickLine.set_default(stroke_width=8)

Camera-relative properties are stored on mobjects
-------------------------------------------------

Whether a mobject has a camera-relative position (is fixed in the
frame) or orientation (always faces the camera) is stored on the
mobject and its family: see ``mob.is_fixed_in_frame`` and
``mob.has_fixed_orientation``. :class:`.ThreeDCamera` no longer keeps
its own records for this, so its ``fixed_in_frame_mobjects`` and
``fixed_orientation_mobjects`` attributes have been removed.

Copies of fixed mobjects inherit the camera-relative properties of the original.

Animation overrides are removed
-------------------------------

A mobject can no longer replace an animation that is played on it: an animation
class now does the same for every mobject, and ``.animate`` always interpolates
between the mobject before and after the method calls. What used to be an override
is an animation class of its own.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``Create(banner)`` for a :class:`.ManimBanner`, ``banner.create()``
     - :class:`CreateManimBanner(banner) <.CreateManimBanner>`.
       ``Create(banner)`` now draws the banner like any other mobject.
   * - ``graph.animate.add_vertices(...)``
     - :class:`AddVertices(graph, ...) <.AddVertices>`
   * - ``graph.animate.remove_vertices(...)``
     - :class:`RemoveVertices(graph, ...) <.RemoveVertices>`
   * - ``graph.animate.add_edges(...)``
     - :class:`AddEdges(graph, ...) <.AddEdges>`. Arguments for new vertices, such as
       ``labels``, are passed as ``vertex_options={"labels": True}``.
   * - ``graph.animate.remove_edges(...)``
     - :class:`RemoveEdges(graph, ...) <.RemoveEdges>`
   * - ``@override_animation``, ``@override_animate``,
       ``Mobject.add_animation_override()``, ``Mobject.animation_override_for()``
     - Your own subclass of :class:`.Animation` or :class:`.AnimationGroup`
   * - The ``use_override`` argument of :class:`.Animation`
     - Nothing: animations are never overridden.
   * - ``MultiAnimationOverrideException``, ``manim.typing.FunctionOverride``
     - None.

Arguments given to ``.animate`` are passed to the animation class instead:

.. code-block:: python

    # before
    self.play(graph.animate(animation=FadeIn, run_time=2).add_vertices(4))
    # after
    self.play(AddVertices(graph, 4, animation=FadeIn, run_time=2, scene=self))

To replace an override of your own, move its body into the constructor of an animation
class:

.. code-block:: python

    # before
    class CircleWithContent(VGroup):
        ...

        @override_animate(clear_content)
        def _clear_content_animation(self, anim_args=None):
            anim = Uncreate(self.content, **(anim_args or {}))
            self.clear_content()
            return anim

    self.play(my_mobject.animate.clear_content())

    # after
    class ClearContent(Uncreate):
        def __init__(self, mobject, *, scene, **kwargs):
            super().__init__(mobject.content, **kwargs)
            self.scene = scene
            mobject.clear_content()

        # The content is not part of the mobject anymore, so show it only for this play.
        def begin(self):
            super().begin()
            self.scene.add(self.mobject)

        def finish(self):
            super().finish()
            self.scene.remove(self.mobject)

    self.play(ClearContent(my_mobject, scene=self))

Animations do not add mobjects to the scene
-------------------------------------------

Playing an animation used to add its mobject to the scene. Now you add every mobject
yourself with :meth:`.Scene.add`, also for animations like :class:`.Create`,
:class:`.Write` and :class:`.FadeIn`. A mobject that is not in the scene is not shown,
and :class:`.ReplacementTransform` raises a ``ValueError`` for it.

.. code-block:: python

    # before
    self.play(Create(Circle()))

    # after
    circle = Circle()
    self.add(circle)
    self.play(Create(circle))

The circle does not flash up before it is drawn: ``add`` renders no frame, and the first
frame of the play already shows the start of the animation.

In a :class:`.Succession`, every animation starts when its turn comes, so mobjects that
were added before the play are visible until then. Use the :class:`.Add` animation to
add them in time:

.. code-block:: python

    self.add(circle)
    self.play(Succession(Create(circle), Add(square, scene=self), Create(square)))

Animations still add the mobjects that they create themselves, such as the lines of
:class:`.Flash`, the frame of :class:`.Circumscribe` or the new vertices of
:class:`.AddVertices`. Animations that replace a mobject by another one, such as
:class:`.ReplacementTransform`, :class:`.FadeTransform` and
:class:`.TransformMatchingShapes`, still leave the new one in the scene; only the mobject
they start from has to be added. They all need the scene for this, see
:ref:`upgrading-scene-argument`.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - The ``introducer`` argument and attribute of :class:`.Animation`,
       ``Animation.is_introducer()``
     - :meth:`.Scene.add` before the play, or the :class:`.Add` animation. An animation
       class that creates mobjects itself can take the scene as an argument and add
       them in ``begin``.
   * - ``Scene.add_mobjects_from_animations()``
     - :meth:`.Scene.add`

Two side effects of the automatic adding are gone as well:

- An :class:`.AnimationGroup` (or :class:`.LaggedStart`, etc.) no longer brings its
  mobjects to the front. Add the mobjects in the order in which they should be drawn, or
  use :meth:`.Scene.bring_to_front`.
- It also no longer takes them out of a group which is in the scene. If that group has an
  updater that moves its submobjects, such as a :class:`.Graph`, the updater now keeps
  running and can undo the animation, see :ref:`upgrading-suspend-updating`.

Updaters only run for mobjects in the scene. This also applies to the frame of a
:class:`.MovingCameraScene`, which used to be added by animating it: if the frame has an
updater, call ``self.add(self.camera.frame)``.

Animations do not remove mobjects from the scene
------------------------------------------------

Animations like :class:`.FadeOut`, :class:`.Uncreate`, :class:`.Unwrite`,
:class:`.ShowPassingFlash`, :class:`.RemoveTextLetterByLetter` and
:class:`.UntypeWithCursor` used to remove their mobject from the scene at the end. Now
you remove it yourself with :meth:`.Scene.remove`:

.. code-block:: python

    # before
    self.play(FadeOut(circle))

    # after
    self.play(FadeOut(circle))
    self.remove(circle)

To remove a mobject in the middle of a :class:`.Succession`, use the new :class:`.Remove`
animation:

.. code-block:: python

    self.play(
        Succession(
            FadeOut(circle), Remove(circle, scene=self), square.animate.shift(RIGHT)
        )
    )

After the play, a mobject that was animated with :class:`.FadeOut` or
:class:`.ShowPassingFlash` has its original look again, as before. If you do not remove
it, it is visible again in the next frame.

Animations still remove the mobjects that they add themselves, such as the lines of
:class:`.Flash`, the frame of :class:`.Circumscribe` or the vertices and edges of
:class:`.RemoveVertices` and :class:`.RemoveEdges`. Animations that replace a mobject by
another one, such as :class:`.ReplacementTransform`, still take the first one out of the
scene.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - The ``remover`` argument and attribute of :class:`.Animation`,
       ``Animation.is_remover()``
     - :meth:`.Scene.remove` after the play, or the :class:`.Remove` animation. An
       animation class that adds mobjects in ``begin`` can remove them in ``finish``.
   * - The ``remover`` argument of :class:`.Broadcast` and
       ``ShowPassingFlashWithThinningStrokeWidth``
     - None. They always remove the copies that they show.

.. _upgrading-suspend-updating:

Animations do not suspend updaters
----------------------------------

Most animations used to suspend the updaters of their mobject during the play. Now the
updaters keep running, after each step of the animation. An updater that only moves a
label, for example, works together with a :class:`.FadeIn` of that label. But an updater
that changes the same properties as the animation undoes it. Suspend such updaters
yourself with :meth:`.Mobject.suspend_updating` and :meth:`.Mobject.resume_updating`:

.. code-block:: python

    square = always_redraw(lambda: Square(side_length=tracker.get_value()))
    self.add(square)

    # before
    self.play(Create(square))

    # after
    square.suspend_updating()
    self.play(Create(square))
    square.resume_updating()

You need this for example when you

- animate the look of a mobject that was made with :func:`.always_redraw`, also with
  :class:`.FadeOut`,
- play :class:`.Create` with a :class:`.Graph`, or animate its edges. :class:`.AddEdges`
  does it for you.
- play :class:`.Write` with a :class:`.Variable`. Without it, an error is raised.

While its updating is suspended, a mobject does not react to other mobjects at all. The
animations used to update the copies that they work with, so that for example a
:class:`.FadeIn` followed the changes of an :func:`.always_redraw` mobject. They no longer
do. Most animations compute each step from the state in which the mobject was at the
start, so small changes that an updater makes in every frame do not add up during the
animation:

.. code-block:: python

    square = always_rotate(Square())
    self.add(square)
    self.play(FadeIn(square))  # The square does not turn yet.
    self.wait()  # Now it does.

An updater that sets a state, for example with :meth:`.Mobject.move_to` or
:meth:`.Mobject.next_to`, works as before.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - The ``suspend_mobject_updating`` argument and attribute of :class:`.Animation`
     - :meth:`.Mobject.suspend_updating` before the play and
       :meth:`.Mobject.resume_updating` after it. For ``suspend_mobject_updating=False``,
       nothing.

Animations have no reverse_rate_function argument
-------------------------------------------------

The ``reverse_rate_function`` argument and attribute of :class:`.Animation` are removed.
To play an animation backwards, reverse the rate function yourself:

.. code-block:: python

    # before
    self.play(FadeIn(square, reverse_rate_function=True))

    # after
    self.play(FadeIn(square), rate_func=lambda t: smooth(1 - t))

:class:`.Uncreate`, :class:`.Unwrite`, :class:`.RemoveTextLetterByLetter` and
:class:`.UntypeWithCursor` always play backwards, with any ``rate_func``. Use
:class:`.Create`, :class:`.Write`, :class:`.AddTextLetterByLetter` and
:class:`.TypeWithCursor` for the other direction.

Animations have no name
-----------------------

The ``name`` argument and attribute of :class:`.Animation` and ``Animation.set_name()``
are removed. The progress bar shows ``str(animation)``, which is the name of the class and
of the mobject, for example ``Create(Square)``. To show something else, override
``__str__`` in your animation class:

.. code-block:: python

    # before
    self.play(Create(square, name="Drawing the square"))

    # after
    class DrawTheSquare(Create):
        def __str__(self):
            return "Drawing the square"

    self.play(DrawTheSquare(square))

Animations have no getter and setter for the run time
-----------------------------------------------------

``Animation.get_run_time()`` and ``Animation.set_run_time()`` are removed. Use the
``run_time`` attribute:

.. code-block:: python

    # before
    animation.set_run_time(2 * animation.get_run_time())

    # after
    animation.run_time = 2 * animation.run_time

``set_run_time()`` returned the animation. To set the run time in one expression, pass it
when you create the animation, as in ``FadeIn(square, run_time=2)``. A negative run time
is only rejected there, and no longer when you set the attribute.

The rate function belongs to the play
-------------------------------------

Animations have no ``rate_func`` any more. Pass it to :meth:`.Scene.play`, or give single
animations a rate function of their own with :class:`.ApplyRateFunction`. There is a
shorthand for each of the :mod:`~.utils.rate_functions`, such as :class:`.Linear`,
:class:`.ThereAndBack` and :class:`.EaseOutBounce`:

.. code-block:: python

    # before
    self.play(Create(square, rate_func=linear))
    self.play(
        first.animate(rate_func=linear).shift(RIGHT),
        second.animate(rate_func=there_and_back).shift(RIGHT),
    )

    # after
    self.play(Create(square), rate_func=linear)
    self.play(
        first.animate.shift(RIGHT),
        ThereAndBack(second.animate.shift(RIGHT)),
        rate_func=linear,
    )

The rate function of the play is always applied first, and it is :func:`~.rate_functions.smooth`
by default. This changes how some animations look:

- Animations that used another rate function by default are now played with ``smooth``.
  To play them as before, pass

  - ``rate_func=linear`` for :class:`.Write`, :class:`.Unwrite`, :class:`.Rotating`,
    :class:`.PhaseFlow`, :class:`.Blink`, :class:`.AddTextLetterByLetter` and similar,
    :meth:`.ManimBanner.expand`, and for :class:`.ChangeSpeed` with a :class:`.Wait` or
    an :class:`.AnimationGroup`,
  - ``rate_func=double_smooth`` for :class:`.DrawBorderThenFill`,
  - ``rate_func=linear`` for :class:`.Indicate`, which always goes there and back.

- An :class:`.AnimationGroup`, :class:`.LaggedStart` or :class:`.Succession` is smoothed as
  a whole, and its animations progress evenly within it. They used to be smoothed one by
  one. For this, write
  ``self.play(LaggedStart(Smooth(a), Smooth(b)), rate_func=linear)``.
- In the same way, the submobjects of an animation with a ``lag_ratio``, for example
  :class:`.Create` with a group, are no longer smoothed one by one.
- Several animations in one play are also smoothed as a whole, see
  :ref:`upgrading-one-animation`.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - The ``rate_func`` argument and attribute of animations, ``Animation.set_rate_func()``
     - The ``rate_func`` argument of :meth:`.Scene.play`, or :class:`.ApplyRateFunction`
   * - ``Animation.get_rate_func()``
     - None.
   * - ``mobject.animate(rate_func=...)``
     - ``ApplyRateFunction(mobject.animate..., ...)``. The old way raises an error.

In your own animations, the ``alpha`` of :meth:`.Animation.interpolate` and
:meth:`.MobjectAnimation.interpolate_mobject` already includes the rate function, so do not apply
one again. :meth:`.Animation.begin` no longer calls ``interpolate(0)`` and
:meth:`.Animation.finish` no longer calls ``interpolate(1)``. If you run an animation
without a scene, set its first and its last state yourself:

.. code-block:: python

    animation.begin()
    animation.interpolate(0)
    animation.interpolate(0.5)
    animation.interpolate(1)
    animation.finish()

:func:`.turn_animation_into_updater` has a new ``rate_func`` argument, which is
:func:`~.rate_functions.smooth` by default.

Only some animations have a lag_ratio
-------------------------------------

The ``lag_ratio`` argument and attribute of :class:`.Animation` are removed. The
animations that make use of it keep it: :class:`.Create`, :class:`.ShowPassingFlash`,
:class:`.DrawBorderThenFill`, :class:`.Homotopy`, :class:`.Wiggle` and their subclasses,
such as :class:`.Write`, as well as :class:`.AnimationGroup` and its subclasses.

:class:`.Transform` and its subclasses, such as :class:`.FadeIn`, :class:`.FadeOut`,
:class:`.Rotate` and :class:`.Indicate`, no longer have a ``lag_ratio``, and neither does
``mobject.animate``. Animate the parts of the mobject in a :class:`.LaggedStart` instead:

.. code-block:: python

    # before
    self.play(FadeIn(group, lag_ratio=0.5))
    self.play(group.animate(lag_ratio=0.5).shift(UP))

    # after
    self.play(LaggedStart(*[FadeIn(part) for part in group], lag_ratio=0.5))
    self.play(LaggedStart(*[part.animate.shift(UP) for part in group], lag_ratio=0.5))

The others, for example :class:`.Rotating`, :class:`.MoveAlongPath`, :class:`.SpiralIn`
and :class:`.UpdateFromFunc`, used to ignore a ``lag_ratio``. Now they raise a
``TypeError`` for it, so leave it out.

If you have an animation of your own that implements ``interpolate_submobject``, extend
:class:`.LaggedAnimation`. Other animations, including :class:`.Transform`, no longer call
this method.

Transform is simpler
--------------------

- All arguments of :class:`.Transform` after ``target_mobject`` are keyword-only, including
  ``path_func``.
- The path is made when the animation begins. Until then, you can change ``path_func``,
  ``path_arc``, ``path_arc_axis`` and ``path_arc_centers``. A ``path_func`` takes
  precedence over the others.
- ``starting_mobject`` and ``target_copy`` are removed. In a subclass, override
  ``create_starting_mobject()`` and ``create_target()`` to change the start and the end.
  Both have to return a new mobject, not ``self.mobject``.
- A mobject that is replaced, as in :class:`.ReplacementTransform`, has to be in the scene
  itself. For a group that you only make for the animation, it is not enough that its
  submobjects are in the scene. Add the group first.

Animations read and change mobjects only when they are played
-------------------------------------------------------------

Creating an animation does not change its mobjects any more, and the state from which it
starts is read when it begins. In a :class:`.Succession`, this is when its turn comes:

- :class:`.ShowIncreasingSubsets`, :class:`.ShowSubmobjectsOneByOne`,
  :class:`.AddTextLetterByLetter` and :class:`.SpiralIn` no longer hide or move their
  mobject when they are created. Like with :class:`.Create`, a mobject that is in the
  scene is visible until its animation starts.
- :class:`.AddEdges`, :class:`.RemoveEdges` and :class:`.RemoveVertices` change the graph
  when they begin. If you create several of them before you play them, each one sees the
  graph as it is at that time.
- :class:`.Rotate`, :class:`.GrowFromCenter`, :class:`.GrowFromEdge`, :class:`.GrowArrow`,
  :class:`.FadeIn` and :class:`.FadeOut` with a ``target_position``, :class:`.ApplyWave`,
  :class:`.Flash`, :class:`.Circumscribe`, :class:`.Broadcast` and
  :class:`.ChangeDecimalToValue` use the position or value that the mobject has when they
  begin. They can follow another animation of the same mobject.
- :class:`.FadeTransform` and :class:`.TransformMatchingShapes` no longer overwrite the
  state that you saved with :meth:`.Mobject.save_state`.
- Only one :class:`.ChangeSpeed` with ``affects_speed_updaters=True`` can be *played* at a
  time, but you can create several.

The target of ``mobject.animate`` is still made when you write it.

Divide the work in your own animations in the same way: store the arguments in
``__init__``, read the state of the mobjects in :meth:`.Animation.begin`, and show a state
only in :meth:`.Animation.interpolate`. ``begin`` does not have to show the start:
``interpolate`` is called right after it. If your ``begin`` relied on ``super().begin()``
to do that, call ``self.interpolate(0)`` yourself.

.. code-block:: python

    # before
    class GrowHigher(MobjectAnimation):
        def __init__(self, mobject, **kwargs):
            self.start_height = mobject.height
            super().__init__(mobject, **kwargs)

    # after
    class GrowHigher(MobjectAnimation):
        def begin(self):
            self.start_height = self.mobject.height
            super().begin()

.. _upgrading-scene-argument:

Animations that change the scene take it as an argument
-------------------------------------------------------

Animations no longer know the scene in which they are played. Those that add or remove
mobjects need it as the keyword argument ``scene``:

- :class:`.Add` and :class:`.Remove`,
- :class:`.ReplacementTransform`, :class:`.FadeTransform`, :class:`.FadeTransformPieces`,
  :class:`.TransformMatchingShapes` and :class:`.TransformMatchingTex`, and
  :class:`.Transform` with ``replace_mobject_with_target_in_scene=True``,
- :class:`.Flash`, :class:`.FocusOn`, :class:`.Circumscribe`, :class:`.Broadcast` and
  ``ShowPassingFlashWithThinningStrokeWidth``,
- :class:`.AddVertices`, :class:`.RemoveVertices` and :class:`.RemoveEdges`.

.. code-block:: python

    # before
    self.play(ReplacementTransform(square, circle))

    # after
    self.play(ReplacementTransform(square, circle, scene=self))

In your own animations, replace ``_setup_scene`` and ``clean_up_from_scene``, which are
removed:

.. code-block:: python

    # before
    class ShowLabel(Write):
        def _setup_scene(self, scene):
            scene.add(self.mobject)

        def clean_up_from_scene(self, scene):
            scene.remove(self.mobject)

    # after
    class ShowLabel(Write):
        def __init__(self, label, *, scene, **kwargs):
            super().__init__(label, **kwargs)
            self.scene = scene

        def begin(self):
            super().begin()
            self.scene.add(self.mobject)

        def finish(self):
            super().finish()
            self.scene.remove(self.mobject)

In a :class:`.Succession`, an animation now changes the scene as soon as it is over, and no
longer when the whole play ends. So the target of a :class:`.ReplacementTransform` can be
animated by the next animation. But a mobject also has its original look again right after
its :class:`.FadeOut` or :class:`.ShowPassingFlash`. Remove it before the next animation:

.. code-block:: python

    # before
    self.play(Succession(FadeOut(circle), Create(square)))

    # after
    self.play(Succession(FadeOut(circle), Remove(circle, scene=self), Create(square)))

Animations are not tied to a mobject
------------------------------------

:class:`.Animation` only has a ``run_time`` and does nothing by itself. Everything about
the mobject is now in its subclass :class:`.MobjectAnimation`. Extend that one in your own
animations:

.. code-block:: python

    # before
    class Count(Animation):
        def interpolate_mobject(self, alpha):
            self.mobject.set_value(100 * alpha)

    # after
    class Count(MobjectAnimation):
        def interpolate_mobject(self, alpha):
            self.mobject.set_value(100 * alpha)

Only a :class:`.LaggedAnimation` has a ``starting_mobject``, a copy of the mobject from the
beginning of the animation. If your animation needs one, make it yourself:

.. code-block:: python

    class Turn(MobjectAnimation):
        def begin(self):
            self.start = self.mobject.copy()
            super().begin()

        def interpolate_mobject(self, alpha):
            self.mobject.become(self.start).rotate(alpha * PI)

An animation of several mobjects, or of none, can extend :class:`.Animation` and implement
:meth:`.Animation.begin`, :meth:`.Animation.interpolate` and :meth:`.Animation.finish` as
needed:

.. code-block:: python

    class Swing(Animation):
        def __init__(self, left, right, **kwargs):
            super().__init__(**kwargs)
            self.left = left
            self.right = right

        def interpolate(self, alpha):
            self.left.set_y(alpha)
            self.right.set_y(-alpha)

        def get_mobjects(self):
            return [self.left, self.right]

With :meth:`.Animation.get_mobjects`, Manim finds the updaters of mobjects that are not in
the scene when the play starts.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``Animation(mobject)`` or ``None`` as the mobject, to play nothing
     - :class:`.Wait`
   * - ``starting_mobject``, ``create_starting_mobject()``, ``get_all_mobjects()``,
       ``get_all_families_zipped()``, ``interpolate_submobject()`` and ``get_sub_alpha()``
       of :class:`.Animation`
     - The same of :class:`.LaggedAnimation`
   * - ``TransformAnimations``
     - None. It did not work.
   * - ``Animation.update_mobjects()``, ``Animation.get_all_mobjects_to_update()``
     - None. Animations do not update their copies of the mobject, see
       :ref:`upgrading-suspend-updating`.
   * - The ``mobject`` attribute of :class:`.AnimationGroup`, :class:`.ApplyRateFunction`
       and :class:`.ChangeSpeed`
     - The ``mobject`` of the animations in them
   * - The ``mobject`` attribute of :class:`.Add` and :class:`.Remove`
     - ``mobjects``, a tuple
   * - The ``group`` argument and attribute of :class:`.AnimationGroup`
     - None.

:func:`.turn_animation_into_updater` and :func:`.cycle_animation` add the updater to the
mobject of a :class:`.MobjectAnimation`. For other animations, pass a mobject that is in the
scene:

.. code-block:: python

    group = VGroup(square, circle)
    self.add(group)
    turn_animation_into_updater(
        AnimationGroup(FadeIn(square), FadeIn(circle)), mobject=group
    )

:class:`.Add` with several mobjects now adds them to the scene one by one, and no longer in
a group.

.. _upgrading-one-animation:

A play has one animation
------------------------

:meth:`.Scene.play` still takes several animations, but plays them as one
:class:`.AnimationGroup`. You notice this only if they have different run times: the
``rate_func`` of the play now applies to the play as a whole, and no longer to each
animation. A shorter animation ends at another time, and no longer slows down at its
end. To have each animation smoothed on its own, write

.. code-block:: python

    # before
    self.play(FadeIn(square, run_time=1), Create(circle, run_time=3))

    # after
    self.play(
        Smooth(FadeIn(square, run_time=1)),
        Smooth(Create(circle, run_time=3)),
        rate_func=linear,
    )

A ``run_time`` that you pass to :meth:`.Scene.play` is still set on each animation, so
they all take equally long.

The progress bar and the :doc:`timeline <timeline>` show such a play as an
``AnimationGroup``, without its animations.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``Scene.compile_animations()``
     - None. :meth:`.Scene.play` does this.
   * - Several animations as arguments of :meth:`.Manager.play`
     - A single animation

The scene does not handle plays
-------------------------------

:meth:`.Scene.play` and :meth:`.Scene.wait` only pass the call on to the scene's
:class:`.Manager`. What the scene used to know about the current play, and the methods that
ran it, are removed:

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``Scene.animations``, ``Scene.duration``, ``Scene.last_t``, ``Scene.stop_condition``
     - None. Keep the animation in a variable of your own if you need it.
   * - ``Scene.compile_animation_data()``, ``Scene.begin_animations()``,
       ``Scene.update_to_time()``, ``Scene.is_current_animation_frozen_frame()``
     - None. To run an animation without a scene, call its :meth:`~.Animation.begin`,
       :meth:`~.Animation.interpolate` and :meth:`~.Animation.finish`.
   * - ``Scene.get_run_time()``, ``Scene.validate_run_time()``
     - The ``run_time`` of the animation
   * - ``Scene.should_update_mobjects()``
     - :meth:`.Scene.has_time_based_updaters`, which does not need a play
   * - ``Scene.time_progression``, ``Scene.get_time_progression()``
     - None. The progress bars are not accessible.
   * - ``Wait.is_static_wait``
     - ``Wait.frozen_frame``, the argument as it was passed. It is no longer changed when
       the wait is played, so you can play the same :class:`.Wait` again.

The ``.animate`` syntax
-----------------------

``mobject.animate`` works as before, with a few differences:

- It is now a plain :class:`.Transform` of the mobject into a changed copy. What cannot be
  interpolated is no longer set at the end, for example the ``z_index``, the number of a
  :class:`.DecimalNumber`, updaters and attributes of your own. Set it yourself:

  .. code-block:: python

      # before
      self.play(number.animate.set_value(5).set_z_index(2))

      # after
      self.play(number.animate.set_value(5))
      number.set_value(5).set_z_index(2)

- Options as in ``mobject.animate(run_time=2)`` are passed to :class:`.Transform`, so unknown
  ones raise a ``TypeError``. They used to be ignored. You can now also pass them after the
  methods.
- Methods can be chained if they return the mobject itself or nothing. Others, such as
  ``mobject.animate.get_center()``, return their result for the target, and so do attributes,
  such as ``mobject.animate.width``. A method of your own that changes the mobject and returns
  something else has to return ``self`` instead.

Mobjects have no target
-----------------------

``MoveToTarget``, ``Mobject.generate_target()`` and the ``target`` argument and attribute of
:class:`.Mobject` are removed. Keep the target in a variable, or use ``.animate``:

.. code-block:: python

    # before
    circle.generate_target()
    circle.target.set_fill(GREEN, 0.5).shift(RIGHT)
    self.play(MoveToTarget(circle))

    # after
    target = circle.copy().set_fill(GREEN, 0.5).shift(RIGHT)
    self.play(Transform(circle, target))

    # or
    self.play(circle.animate.set_fill(GREEN, 0.5).shift(RIGHT))

The methods of :class:`.LinearTransformationScene` that used the attribute have changed:

- ``get_piece_movement(pieces, targets)`` takes the targets as a second argument.
- ``get_transformable_label_movement(func)`` takes the function, like
  ``get_vector_movement(func)``.
- ``add_moving_mobject(mobject, target_mobject)`` works as before. The target is kept in
  ``self.moving_mobject_targets``.

.. _upgrading-opengl-mobjects:

OpenGL-specific mobject classes are removed
-------------------------------------------

Earlier versions of Manim had two sets of mobject classes: the common ones
(:class:`.Mobject`, :class:`.VMobject`, etc.) and OpenGL ones
(``OpenGLMobject``, ``OpenGLVMobject``, etc.)
When a scene was rendered using OpenGL, a metaclass swapped the base class of
every mobject class for its OpenGL counterpart, so the same scene code ran on
different classes depending on the renderer.

Now both renderers use the same mobject classes. Most users will be unaffected
by this change, but if your Manim program specifically targets the OpenGL
renderer, you may have to update your code. This section lists what was removed
and what to use instead.

Removed classes
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``OpenGLMobject``, ``OpenGLGroup``, ``OpenGLPoint``
     - :class:`.Mobject`, :class:`.Group`, :class:`.Point`
   * - ``OpenGLVMobject``, ``OpenGLVGroup``, ``OpenGLVectorizedPoint``,
       ``OpenGLCurvesAsSubmobjects``, ``OpenGLDashedVMobject``
     - :class:`.VMobject`, :class:`.VGroup`, :class:`.VectorizedPoint`,
       :class:`.CurvesAsSubmobjects`, :class:`.DashedVMobject`
   * - ``OpenGLPMobject``, ``OpenGLPGroup``, ``OpenGLPMPoint``
     - :class:`.PMobject`, :class:`.PGroup`, :class:`.Point`
   * - ``TrueDot``, ``DotCloud``
     - :class:`.Dot`, or :class:`.PMobject` / :class:`.PointCloudDot` for clouds
   * - ``OpenGLImageMobject``
     - :class:`.ImageMobject`
   * - ``OpenGLSurface``
     - :class:`.Surface`
   * - ``OpenGLTexturedSurface``
     - :class:`.Surface` using the ``texture`` keyword. One texture: the separate
       night-side texture is gone.
   * - ``OpenGLSurfaceMesh``
     - :meth:`.MeshMobject.get_wireframe`
   * - ``OpenGLArc``, ``OpenGLCircle``, ``OpenGLLine``, etc. (``opengl_geometry``)
     - :class:`.Arc`, :class:`.Circle`, :class:`.Line`, etc.
   * - ``OpenGLCamera``
     - :class:`.Camera`, :class:`.MovingCamera`, :class:`.ThreeDCamera`
       (see :doc:`cameras`)

The modules ``manim.mobject.opengl``, ``manim.mobject.utils``, ``manim.opengl``
and ``manim.utils.opengl`` are gone.

Removed functions and options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``ConvertToOpenGL`` and ``uses_opengl_mobjects()``: No longer necessary. Simply
  subclass the common classes directly.
- ``get_mobject_class()``, ``get_vectorized_mobject_class()``,
  ``get_point_mobject_class()``: use :class:`.Mobject`, :class:`.VMobject` and
  :class:`.PMobject`.
- The ``use_projection_fill_shaders`` and ``use_projection_stroke_shaders`` config
  options and ``--use_projection_fill_shaders`` / ``--use_projection_stroke_shaders``
  CLI flags.
- OpenGL-only meshes: ``Object3D``, ``Mesh`` and ``FullScreenQuad`` (from
  ``manim.opengl``), ``Scene.meshes`` and ``Scene.update_meshes``. Use
  :class:`.MeshMobject` or :class:`.Surface` instead.
  Custom GLSL shaders in scenes are no longer supported.
- The ``long_lines``, ``should_subdivide_sharp_curves`` and
  ``should_remove_null_curves`` arguments of :class:`.VMobjectFromSVGPath`, which
  only had an effect on the OpenGL classes.

Changes to mobject methods
~~~~~~~~~~~~~~~~~~~~~~~~~~

Methods that were only present in OpenGL-specific classes have been moved or
deleted. The most common ones are listed below:

.. list-table::
   :header-rows: 1

   * - OpenGL classes
     - Common classes
   * - ``mob.fix_in_frame()``, ``mob.unfix_from_frame()``,
       ``mob.fix_orientation()``
     - The same methods now exist on :class:`.Mobject`, working on both
       renderers and with every camera class.
   * - ``mob.set_color(..., recurse=False)``
     - ``mob.set_color(..., family=False)``
   * - ``mob.data[...]``, ``mob.uniforms[...]``
     - The attributes themselves (``mob.points``, ``mob.fill``, ...).
   * - ``mob.set_color_by_code(glsl)``
     - :meth:`.MeshMobject.set_color_by_xyz_func`, which takes a Python function
       that maps a position to a color.
   * - ``set_gloss``, ``set_shadow``
     - The ``material`` of :class:`.MeshMobject` (:meth:`.MeshMobject.set_material`):
       :class:`.PbrMaterial` with ``roughness`` and ``metallic`` for lit surfaces,
       :class:`.UnlitMaterial` for flat colors.
   * - ``apply_depth_test``
     - The ``depth_test`` argument and attribute of :class:`.MeshMobject`.
   * - Stroke widths per point
     - One stroke width per :class:`.VMobject`.
   * - ``get_shader_wrapper_list()`` and other shader-wrapper methods
     - None.

Visual differences
~~~~~~~~~~~~~~~~~~

- :class:`.Sphere` and :class:`.Torus` have the same default resolution on both
  renderers; on OpenGL it used to be much finer.
- Under :class:`.ThreeDScene`, lines and other paths are drawn in the order they
  are added, as with Cairo; only :class:`.MeshMobject` takes part in the depth
  test.

Surfaces are meshes
-------------------

:class:`.Surface` and the mobjects built on it (:class:`.Sphere`, :class:`.Dot3D`,
:class:`.Torus`, :class:`.Cone`, :class:`.Cylinder`, :class:`.Line3D`,
:class:`.Arrow3D`) used to be a :class:`.VGroup` of
one :class:`.VMobject` per face. They are now :class:`.MeshMobject` instances,
drawn as meshes on OpenGL and as sorted faces on Cairo.

- Instead of passing ``resolution=None`` to use the default resolution, simply
  omit the argument. Default resolutions are:
  ``(24, 12)`` for :class:`.Sphere`, ``(24, 24)`` for :class:`.Torus` and ``(8, 8)``
  for :class:`.Dot3D`.
- The faces of a surface are not submobjects anymore and can no longer be
  accessed using ``surface[i]`` or ``list_of_faces``.
  Faces should be colored using
  :meth:`~.Surface.set_fill_by_checkerboard`, :meth:`~.Surface.set_fill_by_value`,
  or :meth:`.MeshMobject.set_vertex_colors`.
- ``set_fill``, ``set_stroke``, ``set_style``, ``set_color``, and ``set_opacity`` set
  the colors of the faces and of their outlines, as they do for paths. A
  :class:`.VGroup` holds paths only; put surfaces in a :class:`.Group`, whose
  styling methods reach the paths and surfaces in it.
- The arguments ``should_make_jagged``, ``surface_piece_config`` and
  ``pre_function_handle_to_anchor_scale_factor`` are gone.
- Surfaces are lit as defined by their ``material`` (:class:`.PbrMaterial` by default)
  under the scene's lights (:mod:`manim.mobject.light`; by default a
  :class:`.ThreeDScene` has a single light):
  faces turned away from the light are darker than before, and the surface has
  highlights.
  ``material=UnlitMaterial()`` shows its colors as they are. Without lights,
  surfaces are not shaded.
- By default, surfaces are smooth, in one color and without outlines: they used to
  have a ``[BLUE_D, BLUE_E]`` checkerboard and light grey outlines of width 0.5.
  Use ``Surface(func, stroke_width=0.5).set_fill_by_checkerboard()`` to restore the
  previous look.
- Surfaces no longer take a ``checkerboard_colors`` keyword at construction. Instead,
  use :meth:`~.Surface.set_fill_by_checkerboard` after the surface has been created.
  Pass the arguments after ``resolution`` by keyword.
  The method colors the surface, not its end caps.
  A checkerboard gives each face its own vertices and flat shading; use
  ``flat=True`` for flat shading without a checkerboard.
- :meth:`~.Surface.set_fill_by_value` colors the points of a smooth surface, so the
  colors blend across faces on OpenGL (Cairo draws each face in the average color of
  its corners). On a flat surface it colors each face, with or without a checkerboard.
- ``color`` sets the color of the faces and their outlines, as it does for paths, and
  ``fill_color`` and ``stroke_color`` take precedence over it. This holds for all
  surfaces and for :class:`.Cube` and :class:`.Prism`.
- :class:`.Line3D` is now white by default; previously it was blue.
- The end caps of :class:`.Cylinder` (``base_top``, ``base_bottom``) and the base of
  :class:`.Cone` (``base_circle``) are discs of the same kind, lit as the side is,
  not :class:`.Circle` paths.
- The sides of the faces are straight lines between the sampled points (they were
  slightly curved).
- A surface can only be transformed into a mesh with the same triangles, meaning a
  surface of the same resolution and the same kind (smooth or flat). A
  surface and a path cannot be transformed into each other. In contrast,
  :meth:`.Mobject.become` replaces a surface's geometry, including its triangles,
  so it also works between surfaces of different resolutions.

3D solids use meshes for their faces
------------------------------------

The faces of :class:`.Cube`, :class:`.Prism` and the polyhedra
(:class:`.Polyhedron` and its subclasses, :class:`.ConvexHull3D`) used to be
:class:`.Square` and :class:`.Polygon` paths shaded with ``shade_in_3d``. They
are
now :class:`.PolygonFace` meshes, lit by a ``material`` (:class:`.PbrMaterial` by
default; the material can be changed using ``Cube(material=...)`` and
``faces_config={"material": ...}``):

- ``cube[i]`` and ``polyhedron.faces[i]`` are still the faces, now in a
  :class:`.Group`: :class:`.Cube`, :class:`.Prism`, :class:`.Polyhedron` and
  ``polyhedron.faces`` are groups, not :class:`.VGroup` instances. The styling
  methods of groups (``set_fill``, ``set_stroke``, ``set_color``, ``set_opacity``,
  ``match_style``, ...) work on them as before, and so do ``Create`` and
  ``Write``. Methods of paths (``get_vertices``, ``point_from_proportion``, ...)
  do not; a face's corners are its ``points``.
- :class:`.Graph` and :class:`.DiGraph` are groups too, so their vertices can be
  meshes (polyhedra use :class:`.Dot3D`).
- ``faces_config`` takes the styling arguments it took
  (``fill_color``, ``fill_opacity``, ``stroke_color``, ``stroke_width``,
  ``stroke_opacity``) and the other arguments of :class:`.PolygonFace`; other
  keys raise a ``TypeError``. The defaults (outlines 4 wide in the fill color) are
  in ``Polyhedron.default_faces_config``.
- A face can only be transformed into a face with the same number of corners; ``Create``
  shows a face at once instead of drawing its outline.

.. _upgrading-renderers:

Rendering changes
-----------------

The Cairo and OpenGL renderers are now only responsible for drawing the scene.
The :class:`.Manager` runs the scene, is responsible for the animation clock and
the output files, and tells the renderer what to draw in each frame.
This section lists what changed for code that used the renderers, cameras, or
scene classes directly.

Removed scene classes and camera options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``SpecialThreeDScene``: use :class:`.ThreeDScene` and create all axes and
  spheres manually.
- ``ThreeDCamera.exponential_projection``: points are projected with the factor
  ``focal_distance / (focal_distance - z)``.

Foreground mobjects are removed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Mobjects are drawn in the order of ``scene.mobjects``, stably sorted by
``z_index``, and mobjects fixed in the frame after all others. The separate list
of foreground mobjects only moved its mobjects back to the end of
``scene.mobjects`` whenever something was added, so it is gone:
``Scene.add_foreground_mobjects``, ``Scene.add_foreground_mobject``,
``Scene.remove_foreground_mobjects``, ``Scene.remove_foreground_mobject`` and
``Scene.foreground_mobjects`` have been removed. To keep a mobject on top, give
it a higher ``z_index``:

.. code-block:: python

    self.add(label.set_z_index(1))  # instead of self.add_foreground_mobject(label)

A ``z_index`` orders a mobject among all mobjects of the scene, so a mobject with
a higher ``z_index`` still covers it.
:meth:`.Mobject.fix_in_frame` draws a mobject after everything that is not fixed
in the frame. :class:`.ZoomedScene` sets the ``z_index`` of its zoomed frame and
display to 1 when zooming is activated, and
:meth:`.LinearTransformationScene.add_foreground_mobject` uses that of the
mobjects it is given;
``LinearTransformationScene.foreground_mobjects`` stays its own list.

Changes to drawing behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Both renderers fill the background of a frame with the camera's
  ``background_color`` and ``background_opacity``. The OpenGL renderer previously
  used the ``background_color`` of the configuration instead.
- An inset (an :class:`.ImageMobjectFromCamera`) shows the scene without other
  insets in it. Before, the Cairo renderer drew the insets inside a
  :class:`.MultiCamera` that was itself shown in an inset. Cameras that show each
  other in their insets are no longer an error.
- Mobjects fixed in the frame (:meth:`.Mobject.fix_in_frame`) are drawn after all
  other mobjects, in scene order and by ``z_index`` among themselves. Earlier, a
  fixed mobject added before another mobject could be covered by it. A fixed mesh
  hides its own triangles, but neither hides nor is hidden by the depth of the
  scene.

Drawing frames
~~~~~~~~~~~~~~

- Renderers draw what they are given:
  :meth:`renderer.render(nodes, config) <.Renderer.render>` draws the *render
  snapshots* of a frame as its :class:`.RenderConfig` sets them up and returns a
  :class:`.Frame`.
  The manager's :class:`.FrameBuilder` makes both from the scene's mobjects and
  camera. ``update_frame()``, ``render_mobjects()``, ``get_frame()``,
  ``get_image()`` and ``render(scene, time)`` of the renderers have been removed; use
  :meth:`.Scene.get_image` for an image of the scene's current state instead.
- Renderers do not keep a reference to the scene camera: ``renderer.camera``
  as well as the ``camera`` and ``camera_class`` arguments of
  :class:`.CairoRenderer` and :class:`.OpenGLRenderer` are gone.
  The scene camera is still ``scene.camera``.
- :class:`.OpenGLRenderer` takes its options as arguments (``wireframe``,
  ``anti_alias_width``); the scene passes ``config.enable_wireframe`` when it
  creates one.
- Frames are drawn at the size the scene was created with
  (``scene.session_spec.pixel_size``); renderers have no pixel size of their own.

Removed renderer methods
~~~~~~~~~~~~~~~~~~~~~~~~

Renderers are no longer responsible for non-rendering tasks
(see :class:`.Renderer`). The following methods have been removed:

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``renderer.file_writer``
     - ``scene.manager.file_writer`` (or ``scene._get_manager().file_writer``)
   * - ``renderer.play(scene, ...)``
     - :meth:`.Scene.play`
   * - ``renderer.scene_finished(scene)``
     - Nothing: :meth:`.Manager.render` finishes the movie and saves the last
       frame.
   * - ``renderer.freeze_current_frame(duration)``, ``renderer.add_frame(...)``
     - :meth:`.Scene.pause` (a frozen :meth:`.Scene.wait`)
   * - ``renderer.update_skipping_status()``
     - Nothing: each play checks whether it is part of the output.
   * - ``renderer.show_frame(scene)``
     - ``scene.get_image().show()``

Removed camera methods
~~~~~~~~~~~~~~~~~~~~~~

Cameras are no longer responsible for drawing mobjects. Instead, the renderer
draws the render snapshots of the mobjects (:mod:`manim.renderer.snapshot`), and
the camera only defines which part of the scene is visible. The methods through
which a camera took part in drawing are gone, so any camera subclasses which
make use of these methods should be rewritten:

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``transform_points_pre_display``
     - Move or deform the mobjects themselves (for example with an updater or
       ``apply_function``); :meth:`.ThreeDCamera.project_points` still projects
       points as the renderers do
   * - ``get_mobjects_to_display``
     - Nothing: a mobject is displayed if it is added to the scene and hidden otherwise.
   * - ``get_fill_rgbas``, ``get_stroke_rgbas``, ``modified_rgbas``
     - Set the colors on the mobjects; lighting comes from the scene's lights
   * - ``get_mobjects_indicating_movement``, ``get_view_transform_center``
     - Nothing
   * - ``Mobject.get_z_index_reference_point``
     - Nothing: a 3D camera orders shaded paths by the center of their own
       points

A renderer is used for a single scene and cannot be reused. Instead, a new
renderer is instantiated for every scene; see below.

The animation clock and counters now belong to the :class:`.Manager`:
``renderer.time``, ``renderer.num_plays``, ``renderer.skip_animations`` and
``renderer.animations_hashes`` are gone; use ``scene.time`` or the attributes of
the same names on ``scene.manager`` instead. ``Scene(skip_animations=True)`` now
leaves plays out with any renderer, and the renderers' ``skip_animations``
argument is gone.

Preview window
~~~~~~~~~~~~~~

- The OpenGL renderer draws every frame offscreen at the scene's size; the
  preview window shows it, scaled to the window. The size of a preview window
  does not affect the size of the output, if any.
- The preview is reached through a handle: ``scene.manager.preview`` (a
  :class:`.Preview`, or ``None`` without a live preview) has ``show()``,
  ``present(frame)``, ``is_closing`` and ``pressed_keys``. The window opens
  before :meth:`.Scene.setup` when a scene renders with a live preview.
- ``renderer.pressed_keys``, ``renderer.pixel_coords_to_space_coords()``,
  ``renderer.animation_start_time`` and ``renderer.animation_elapsed_time``,
  ``renderer.clear_screen()`` and ``renderer.init_scene()`` are gone; the
  window maps its positions to scene points itself.

Selecting a renderer
~~~~~~~~~~~~~~~~~~~~

- A scene takes a renderer *factory* or the name of a built-in renderer, not a
  renderer instance: ``Scene(renderer="opengl")`` or
  ``Scene(renderer=OpenGL(anti_alias_width=2))`` with the factories of
  :mod:`manim.renderer.backends` (``Cairo()``, ``OpenGL(wireframe=...,
  anti_alias_width=...)``). Without it, ``config.renderer`` decides, as before.
  Passing a renderer instance raises a ``TypeError``. The scene keeps its factory
  as ``scene.backend`` and uses its to create its own renderer.
- ``config.renderer`` and ``--renderer`` only accept the list of built-in names;
  other renderers are selected in code with their factory (see
  :class:`.RendererFactory`).
- ``CairoRenderer`` is no longer exported from ``manim``: select the renderer with
  ``renderer="cairo"``, or import the class from :mod:`manim.renderer.cairo` where
  you need the renderer itself.
- A renderer creates its resources when it first draws: the protocol has no
  ``open()``, and ``renderer.capabilities`` and ``renderer.cache_identity`` moved
  to the factory. ``Scene.get_image()`` and evaluation draw with a second renderer
  of the scene's factory, kept for a ``with manager:`` block, a render or an
  evaluation and closed with it. Outside these, ``Scene.get_image()`` and
  ``Mobject.get_image()`` draw with an image renderer kept per factory, which
  :func:`.close_image_renderers` closes.
- The graphical test harness takes ``renderer="opengl"`` instead of
  ``renderer_class=OpenGLRenderer``.
- The OpenGL renderer raises :class:`~.CapabilityError` for a camera's
  ``background_image``; it used to leave the image out. Use the Cairo renderer
  for background images.
- Removed from :class:`.OpenGLRenderer`: ``get_frame()``,
  ``get_raw_frame_buffer_object_data()``, ``get_pixel_shape()`` and
  ``get_frame_buffer_object()``; read a frame's pixels with ``frame.pixels()``.

Colors of vectorized mobjects are paints
-----------------------------------------

A :class:`.VMobject` stores its colors as three *paints*:
``mob.fill``, ``mob.stroke`` and ``mob.background_stroke``
(see :mod:`manim.appearance.paint`). A paint is an immutable value:
:class:`.SolidColor` (one color) or :class:`.LinearGradient` (evenly spaced
colors along a direction, ``UL`` by default, between the edges of the mobject's
own bounding box).

.. code-block:: python

    square.set_fill([RED, BLUE], opacity=1)  # as before: a gradient along UL
    square.fill = LinearGradient([RED, BLUE], direction=RIGHT)
    square.set_stroke(SolidColor(GREEN, opacity=0.5))

:meth:`~.VMobject.set_fill`, :meth:`~.VMobject.set_stroke`,
:meth:`~.VMobject.set_color`, :meth:`~.VMobject.set_opacity` and the getters
(``get_fill_color``, ``get_fill_colors``, ``get_fill_opacities``, ...) work as
before; ``set_fill`` and ``set_stroke`` also take a paint. ``fill_opacity``,
``stroke_opacity``, ``background_stroke_color`` and
``background_stroke_opacity`` are properties over the paints.
:meth:`~.VMobject.rotate` turns the direction of gradients.

:meth:`~.VMobject.get_style` returns the paints themselves, with their opacities,
under ``fill``, ``stroke`` and ``background_stroke`` (and the widths);
:meth:`~.VMobject.set_style` takes them. The colors and opacities
(``fill_color``, ``fill_opacity``, ...) are only in ``get_style(simple=True)``. A
subclass that overrides :meth:`~.VMobject.set_style` (as :meth:`~.VMobject.match_style`
calls it with such a style) takes ``fill``, ``stroke`` and ``background_stroke``.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``fill_rgbas``, ``stroke_rgbas``, ``background_stroke_rgbas``,
       ``get_fill_rgbas()``, ``get_stroke_rgbas()``
     - ``mob.fill.rgbas`` (read-only), ``mob.stroke``,
       ``mob.background_stroke``; ``get_fill_colors()``,
       ``get_fill_opacities()``
   * - ``generate_rgbas_array``, ``update_rgbas_array``, ``align_rgbas``
     - :meth:`~.VMobject.set_fill` / :meth:`~.VMobject.set_stroke`;
       :func:`.interpolate_paint` aligns paints of different lengths
   * - ``set_sheen(factor, direction)``, ``sheen_factor=``
     - a two-stop gradient: ``set_fill([color, lighter_color])``; there is no
       automatic lightened color
   * - ``set_sheen_direction(d)``, ``rotate_sheen_direction``,
       ``sheen_direction=``, ``get_sheen_direction``
     - ``mob.fill = mob.fill.with_direction(d)`` (for a gradient), or
       ``LinearGradient(colors, direction=d)``
   * - ``get_gradient_start_and_end_points``
     - none (renderers compute it)

Colors that lie in the scene: color fields
--------------------------------------------

``color_using_background_image`` colored a mobject with an image fixed to the
frame. It is replaced by a third kind of paint, :class:`.ColorField`: a grid of
colors that lies in the scene. A mobject painted with a field shows the field's
color wherever it is drawn, so moving, trimming or transforming it shows other
colors, and a moving camera keeps them where they are in the scene.

.. code-block:: python

    field = ColorField.from_function(
        lambda point: (abs(point[0]) / 7, 0.5, 1 - abs(point[1]) / 4),
        x_range=(-7, 7),
        y_range=(-4, 4),
        resolution=(140, 80),
    )
    line.set_stroke(field)

:class:`.StreamLines` color their lines with a field over the region the lines
can reach (the seed ranges widened by ``padding``); in 3D they keep a color list
per line along its bounding box, an approximation. The Cairo and OpenGL renderers
draw fields in a plane parallel to the frame under a flat camera, and raise
``CapabilityError`` (:mod:`manim.renderer.protocol`) for other cameras or planes,
and for mobjects fixed in the frame.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``color_using_background_image(image)``, ``match_background_image``,
       ``get_background_image``, ``background_image=`` of vectorized mobjects
     - ``set_stroke(field)`` / ``set_fill(field)`` with a :class:`.ColorField`
       (in scene coordinates, not fixed to the frame)
   * - ``StreamLines.get_colored_background_image``, ``background_img``
     - the lines' ``stroke`` paint

Lights belong to the scene
--------------------------

Lit materials (:class:`.PbrMaterial`, the default of meshes and surfaces) are
shaded by :class:`.PointLight` mobjects (see :mod:`manim.mobject.light`). A
:class:`.ThreeDScene` starts with one light, ``scene.light``, at the same
position of the camera's former light. This light is a mobject (so
:meth:`.Scene.clear` removes it). You can move or animate it like any mobject,
or add more lights with :meth:`.Scene.add`.

A lit scene has an ambient level of white light (``scene.ambient_light``) which
is applied to all mobjects regardless of their position and rotation.

A frame without lights is not shaded: lit materials show their base color (a
plain :class:`.Scene` has no light).

.. code-block:: python

    class Lit(ThreeDScene):
        def construct(self):
            self.add(Sphere())
            self.play(self.light.animate.move_to(3 * IN))
            self.add(PointLight(2 * UP, color=YELLOW))

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``ThreeDCamera.light_source``,
       ``ThreeDCamera(light_source_start_point=...)``
     - ``scene.light`` (a :class:`.PointLight`), ``scene.light.move_to(...)``
   * - ``ThreeDCamera(should_apply_shading=False)``
     - ``scene.remove(scene.light)`` (no shading)
   * - ``ThreeDCamera(shading_factor=...)``
     - none: lit materials follow :class:`.PbrMaterial`'s parameters

Vector mobjects have a material and a depth ordering
----------------------------------------------------

``shade_in_3d`` meant two things: "shade towards the light" and "sort by depth
under a 3D camera". They are now two settings of :class:`.VMobject`:

- ``material`` (:mod:`manim.appearance.material`, ``set_material``):
  :class:`.UnlitMaterial` by default; :class:`.PbrMaterial` lights the path by
  the scene's lights, from the normal of its plane (the closest plane, for a path
  that is not flat), each stop of a gradient alike. Color fields, strokes and
  mobjects fixed in the frame are not lit.
- ``sort_by_depth`` (``set_sort_by_depth``): under a perspective camera, the path
  is ordered far to near by the center of its own points. This is not a depth test:
  of two intersecting shapes, one is drawn over the other.

:class:`.ThreeDVMobject` has both (``PbrMaterial()`` and ``True``). The axes of
:class:`.ThreeDAxes` are ordered by depth and no longer shaded, so they no longer
darken or brighten along their length.

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``VMobject(shade_in_3d=True)``, ``set_shade_in_3d(True)``
     - ``set_material(PbrMaterial())`` and ``set_sort_by_depth(True)``, or only the
       one you need
   * - ``manim.utils.color.get_shaded_rgb``, ``manim.mobject.three_d.three_d_utils``
     - none

Other removed names
-------------------

.. list-table::
   :header-rows: 1

   * - Removed
     - Use instead
   * - ``z_index_group`` (set by ``set_shade_in_3d(z_index_as_group=True)``)
     - ``set_sort_by_depth(True)`` orders each path by its own center
   * - ``ThreeDAxes(light_source=...)``, ``ThreeDAxes(gloss=...)``
     - none: the axes are not shaded

See :doc:`colors_materials_lights` for how paints, materials and lights work
together.
