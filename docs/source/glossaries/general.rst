Glossary
========

An overview of important topics, concepts and terms.


.. glossary::

    .animate Syntax

        Syntantic sugar for creating transformation animations.

        .. tabs::
            .. tab:: .animate
                .. manim:: DotAnimateScene
                    :title: None
                    :hide_levels: 1

                    class DotAnimateScene(Scene):
                        def construct(self) -> None:
                            mobject = Circle()

                            self.play(
                                mobject.animate.shift(RIGHT).set_color(GREEN)
                            )

            .. tab:: Manual
                .. manim:: ManualScene
                    :title: None
                    :hide_levels: 1

                    class ManualScene(Scene):
                        def construct(self) -> None:
                            mobject = Circle()
                            target = mobject.copy()
                            self.play(
                                Transform(
                                    mobject,
                                    target.shift(RIGHT).set_color(GREEN)
                                )
                            )

        To pass arguments to the transform animation, use `.animate(...)`.

    Anchor Point

        One of the 27 primary points of a mobjects bounding box.

        A :math:`\{-1,0,1\}^3` vector is often used to refer to a specific anchor and
        many of these are predefined as constants, including all on the XY-plane:

        .. tabs::

            .. tab:: Constants

                .. manim:: AnchorPointsConstantsScene
                    :save_last_frame:
                    :hide_source:

                    class AnchorPointsConstantsScene(Scene):
                        def construct(self) -> None:
                            circle = Circle(radius=2, color=WHITE)
                            self.add(
                                circle,
                                SurroundingRectangle(circle, buff=0, color=WHITE, stroke_width=1),
                            )
                            anchors = (
                                UL,     UP,      UR,
                                LEFT, ORIGIN, RIGHT,
                                DL,    DOWN,     DR,
                            )

                            def get_label(target: Sequence[float]) -> str:
                                return next(name for name, val in globals().items() if val is target)

                            for anchor in anchors:
                                dot = Dot(color=BLUE).move_to(circle.get_critical_point(anchor))
                                label = Text(get_label(anchor), font_size=24).next_to(
                                    dot, DOWN if anchor is ORIGIN else anchor, buff=0.1
                                )
                                self.add(dot, label)

            .. tab:: Vectors

                .. manim:: AnchorPointsVectorScene
                    :save_last_frame:
                    :hide_source:

                    class AnchorPointsVectorScene(Scene):
                        def construct(self) -> None:
                            circle = Circle(radius=2, color=WHITE)
                            self.add(
                                circle,
                                SurroundingRectangle(circle, buff=0, color=WHITE, stroke_width=1),
                            )
                            anchors = (
                                UL,
                                UP,
                                UR,
                                LEFT,
                                ORIGIN,
                                RIGHT,
                                DL,
                                DOWN,
                                DR,
                            )

                            def get_label(target: Sequence[float]) -> str:
                                return f"{target[0]:.0f},{target[1]:.0f},{target[2]:.0f}"

                            for anchor in anchors:
                                dot = Dot(color=BLUE).move_to(circle.get_critical_point(anchor))
                                label = Text(get_label(anchor), font_size=24).next_to(
                                    dot, DOWN if anchor is ORIGIN else anchor, buff=0.1
                                )
                                self.add(dot, label)

    Animation

        Animates a mobject over time.

        .. note::
            See the :doc:`Animation Glossary </glossaries/animations>` for an overview
            of available animations.

    Animation Group

        Combines multiple animations into one, by applying the animations simultaneously
        or one after another.

    Bezier Curve

        A curve defined by a sequence of control points.

        .. tabs::

            .. tab:: Quadratic Bezier Curve

                .. manim:: QuadraticCurveScene
                    :save_last_frame:
                    :hide_source:

                    class QuadraticCurveScene(Scene):
                        def construct(self) -> None:
                            points = [LEFT * 4 + DOWN * 2, UP * 2, RIGHT * 4 + DOWN * 2]
                            curve = VMobject(color=BLUE)
                            curve.start_new_path(points[0])
                            curve.add_quadratic_bezier_curve_to(points[1], points[2])
                            dots = [Dot(point, color=YELLOW) for point in points]
                            self.add(
                                curve,
                                *dots,
                            )

            .. tab:: Cubic Bezier Curve

                .. manim:: CubicCurveScene
                    :save_last_frame:
                    :hide_source:

                    class CubicCurveScene(Scene):
                        def construct(self) -> None:
                            points = [
                                LEFT * 4 + DOWN * 2,
                                LEFT * 2 + UP * 2,
                                RIGHT * 2 + DOWN * 2,
                                RIGHT * 4 + UP * 2,
                            ]
                            curve = CubicBezier(*points, color=BLUE)
                            dots = [Dot(point, color=YELLOW) for point in points]
                            self.add(
                                curve,
                                *dots,
                            )

    Bounding Box

        The rectangular box enclosing a mobject. Most mobject operations act on the
        bounding box.

        .. manim:: BoundingBoxScene
            :save_last_frame:
            :hide_source:

            class BoundingBoxScene(Scene):
                def construct(self) -> None:
                    mobject = Star(outer_radius=2)
                    bounding_box = SurroundingRectangle(mobject, buff=0)
                    self.add(mobject, bounding_box)

    Caching

        Each play call is cached so that rerendering only needs to
        evaluate changed parts.

    Camera

        The "eyes" of the scene. Determines which part is visible and how it is
        projected onto the frame. It itself is a mobject, so its position, orientation
        and zoom can be changed and animated like with other mobjects.

    Group

        A mobject without an appearance that combines other mobjects into one.

        .. note::
            The primary difference to other mobjects, which also can contain
            submobjects, is that a group narrows the type of the submobjects, which
            allows for better type analysis (autocomplete, syntax highlighting, etc.).

    Interpolation

        Determining intermediate values between a start and an end value.

    Mobject (Mathematical Object)

        The base class of objects that can be added to a scene.

    Path Function

        A function to interpolate between two points.

        .. note::
            See :mod:`.paths` for common path functions.

        .. tabs::

            .. tab:: Straight

                .. manim:: StraightPathScene
                    :title: None
                    :hide_levels: 1

                    class StraightPathScene(Scene):
                        def construct(self) -> None:
                            path_func = straight_path()
                            mobject = Square(color=BLUE).shift(3 * LEFT)
                            target = Circle(color=GREEN).shift(3 * RIGHT)
                            self.add(TracedPath(mobject.get_center, stroke_color=GRAY))
                            self.play(Transform(mobject, target, path_func=path_func))

            .. tab:: Clockwise

                .. manim:: ClockwisePathScene
                    :title: None
                    :hide_levels: 1

                    class ClockwisePathScene(Scene):
                        def construct(self) -> None:
                            path_func = clockwise_path()
                            mobject = Square(color=BLUE).shift(3 * LEFT)
                            target = Circle(color=GREEN).shift(3 * RIGHT)
                            self.add(TracedPath(mobject.get_center, stroke_color=GRAY))
                            self.play(Transform(mobject, target, path_func=path_func))

            .. tab:: Counterclockwise

                .. manim:: CounterclockwisePathScene
                    :title: None
                    :hide_levels: 1

                    class CounterclockwisePathScene(Scene):
                        def construct(self) -> None:
                            path_func = counterclockwise_path()
                            mobject = Square(color=BLUE).shift(3 * LEFT)
                            target = Circle(color=GREEN).shift(3 * RIGHT)
                            self.add(TracedPath(mobject.get_center, stroke_color=GRAY))
                            self.play(Transform(mobject, target, path_func=path_func))


            .. tab:: Arc

                .. manim:: ArcPathScene
                    :title: None
                    :hide_levels: 1

                    class ArcPathScene(Scene):
                        def construct(self) -> None:
                            path_func = path_along_arc(-PI/2)
                            mobject = Square(color=BLUE).shift(3 * LEFT)
                            target = Circle(color=GREEN).shift(3 * RIGHT)
                            self.add(TracedPath(mobject.get_center, stroke_color=GRAY))
                            self.play(Transform(mobject, target, path_func=path_func))

            .. tab:: Spiral

                .. manim:: SpiralPathScene
                    :title: None
                    :hide_levels: 1

                    from manim.utils.paths import spiral_path

                    class SpiralPathScene(Scene):
                        def construct(self) -> None:
                            path_func = spiral_path(-PI)
                            mobject = Square(color=BLUE).shift(3 * LEFT)
                            target = Circle(color=GREEN).shift(3 * RIGHT)
                            self.add(TracedPath(mobject.get_center, stroke_color=GRAY))
                            self.play(Transform(mobject, target, path_func=path_func))

    Rate Function

        A function to interpolate between 0 and 1.

        .. note::
            See :mod:`rate functions <.rate_functions>` for common rate functions.

    Submobject

        A mobject contained in another mobject.

    Transform

        An animation that transitions from one mobject to another.

    Updater

        A function that is called once every frame.

        .. note::
            It is most commonly used to adjust mobjects based on some other data.

    Value Tracker

        A mobject without visual representation that stores a value.

        .. note::
            A value tracker is most commonly used with :meth:`.always_redraw` or other
            updaters.

        .. manim:: ValueTrackerScene
            :title: None
            :hide_levels: 1

            class ValueTrackerScene(Scene):
                def construct(self) -> None:
                    tracker = ValueTracker(0)
                    dot = always_redraw(lambda: Dot((tracker.get_value() - 5) * RIGHT))
                    label = always_redraw(lambda: DecimalNumber(tracker.get_value()).to_edge(UP))
                    self.add(dot, label)
                    self.play(tracker.animate.set_value(10), run_time=5)

    VMobject (Vectorized Mobject)

        A mobject consisting out of points and (bezier) curves.
