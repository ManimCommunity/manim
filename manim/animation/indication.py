"""Animations drawing attention to particular mobjects.

Examples
--------

.. manim:: Indications

    class Indications(Scene):
        def construct(self):
            indications = [ApplyWave,Circumscribe,Flash,FocusOn,Indicate,ShowPassingFlash,Wiggle]
            names = [Tex(i.__name__).scale(3) for i in indications]

            self.add(names[0])
            for i in range(len(names)):
                if indications[i] is Flash:
                    self.play(Flash(UP, scene=self))
                elif indications[i] is ShowPassingFlash:
                    underline = Underline(names[i])
                    self.add(underline)
                    self.play(ShowPassingFlash(underline))
                    self.remove(underline)
                elif indications[i] in (Circumscribe, FocusOn):
                    self.play(indications[i](names[i], scene=self))
                else:
                    self.play(indications[i](names[i]))
                next_name = names[(i+1)%len(names)]
                self.add(next_name)
                self.play(AnimationGroup(
                    FadeOut(names[i], shift=UP*1.5),
                    FadeIn(next_name, shift=UP*1.5),
                ))
                self.remove(names[i])

"""

from __future__ import annotations

__all__ = [
    "FocusOn",
    "Indicate",
    "Flash",
    "ShowPassingFlash",
    "ShowPassingFlashWithThinningStrokeWidth",
    "ApplyWave",
    "Circumscribe",
    "Wiggle",
    "Blink",
]

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from manim._config import config
from manim.animation.animation import LaggedAnimation
from manim.animation.composition import AnimationGroup, Succession
from manim.animation.creation import Create, ShowPartial, Uncreate
from manim.animation.fading import FadeIn, FadeOut
from manim.animation.movement import Homotopy
from manim.animation.transform import Transform
from manim.animation.updaters.update import UpdateFromFunc
from manim.constants import DEFAULT_STROKE_WIDTH, RIGHT, SMALL_BUFF, TAU, UP
from manim.mobject.geometry.arc import Circle, Dot
from manim.mobject.geometry.line import Line
from manim.mobject.geometry.polygram import Rectangle
from manim.mobject.geometry.shape_matchers import SurroundingRectangle
from manim.mobject.mobject import Mobject
from manim.mobject.types.vectorized_mobject import VGroup, VMobject
from manim.typing import Point3D, Point3DLike, Vector3DLike
from manim.utils.bezier import interpolate, inverse_interpolate
from manim.utils.color.core import ParsableManimColor
from manim.utils.color.manim_colors import GREY, PURE_YELLOW
from manim.utils.rate_functions import RateFunction, smooth, there_and_back, wiggle
from manim.utils.space_ops import normalize

if TYPE_CHECKING:
    from manim.scene.scene import Scene


class FocusOn(Transform):
    """Shrink a spotlight to a position.

    Parameters
    ----------
    focus_point
        The point at which to shrink the spotlight. If it is a :class:`.~Mobject` its center will be used.
    opacity
        The opacity of the spotlight.
    color
        The color of the spotlight.
    run_time
        The duration of the animation.
    scene
        The scene in which the animation is played, usually ``self``. The spotlight is added to it
        for the time of the animation.

    Examples
    --------
    .. manim:: UsingFocusOn

        class UsingFocusOn(Scene):
            def construct(self):
                dot = Dot(color=PURE_YELLOW).shift(DOWN)
                self.add(Tex("Focusing on the dot below:"), dot)
                self.play(FocusOn(dot, scene=self))
                self.wait()
    """

    scene: Scene

    def __init__(
        self,
        focus_point: Point3DLike | Mobject,
        opacity: float = 0.2,
        color: ParsableManimColor = GREY,
        run_time: float = 2,
        *,
        scene: Scene,
        **kwargs: Any,
    ):
        self.focus_point = focus_point
        self.color = color
        self.opacity = opacity
        starting_dot = Dot(
            radius=config.frame_x_radius + config.frame_y_radius,
            stroke_width=0,
            fill_color=self.color,
            fill_opacity=0,
        )
        super().__init__(starting_dot, scene=scene, run_time=run_time, **kwargs)

    def begin(self) -> None:
        super().begin()
        self.scene.add(self.mobject)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(self.mobject)

    def create_target(self) -> Dot:
        little_dot = Dot(radius=0)
        little_dot.set_fill(self.color, opacity=self.opacity)
        return little_dot

    def interpolate(self, alpha: float) -> None:
        # The focus point can be a mobject that moves.
        self.target_copy.move_to(self.focus_point)
        super().interpolate(alpha)


class Indicate(Transform):
    """Indicate a Mobject by temporarily resizing and recoloring it.

    Parameters
    ----------
    mobject
        The mobject to indicate.
    scale_factor
        The factor by which the mobject will be temporally scaled
    color
        The color the mobject temporally takes.
    kwargs
        Additional arguments to be passed to the :class:`~.Succession` constructor

    Examples
    --------
    .. manim:: UsingIndicate

        class UsingIndicate(Scene):
            def construct(self):
                tex = Tex("Indicate").scale(3)
                self.add(tex)
                self.play(Indicate(tex))
                self.wait()
    """

    def __init__(
        self,
        mobject: Mobject,
        scale_factor: float = 1.2,
        color: ParsableManimColor = PURE_YELLOW,
        **kwargs: Any,
    ):
        self.color = color
        self.scale_factor = scale_factor
        super().__init__(mobject, **kwargs)

    def create_target(self) -> Mobject:
        target = self.mobject.copy()
        target.scale(self.scale_factor)
        target.set_color(self.color)
        return target

    def get_sub_alpha(self, alpha: float, index: int, num_submobjects: int) -> float:
        return there_and_back(super().get_sub_alpha(alpha, index, num_submobjects))


class Flash(AnimationGroup):
    """Send out lines in all directions.

    Parameters
    ----------
    point
        The center of the flash lines. If it is a :class:`.~Mobject` its center will be used.
    line_length
        The length of the flash lines.
    num_lines
        The number of flash lines.
    flash_radius
        The distance from `point` at which the flash lines start.
    line_stroke_width
        The stroke width of the flash lines.
    color
        The color of the flash lines.
    time_width
        The time width used for the flash lines. See :class:`.~ShowPassingFlash` for more details.
    run_time
        The duration of the animation.
    scene
        The scene in which the animation is played, usually ``self``. The lines are added to it
        for the time of the animation.
    kwargs
        Additional arguments to be passed to the :class:`~.Succession` constructor

    Examples
    --------
    .. manim:: UsingFlash

        class UsingFlash(Scene):
            def construct(self):
                dot = Dot(color=PURE_YELLOW).shift(DOWN)
                self.add(Tex("Flash the dot below:"), dot)
                self.play(Flash(dot, scene=self))
                self.wait()

    .. manim:: FlashOnCircle

        class FlashOnCircle(Scene):
            def construct(self):
                radius = 2
                circle = Circle(radius)
                self.add(circle)
                self.play(Flash(
                    circle, line_length=1,
                    num_lines=30, color=RED,
                    flash_radius=radius+SMALL_BUFF,
                    time_width=0.3, run_time=2,
                    scene=self,
                ), rate_func=rush_from)
    """

    def __init__(
        self,
        point: Point3DLike | Mobject,
        line_length: float = 0.2,
        num_lines: int = 12,
        flash_radius: float = 0.1,
        line_stroke_width: int = 3,
        color: ParsableManimColor = PURE_YELLOW,
        time_width: float = 1,
        run_time: float = 1.0,
        *,
        scene: Scene,
        **kwargs: Any,
    ):
        self.scene = scene
        self.source = point
        self.point = self._get_point()
        self.color = color
        self.line_length = line_length
        self.num_lines = num_lines
        self.flash_radius = flash_radius
        self.line_stroke_width = line_stroke_width
        self.run_time = run_time
        self.time_width = time_width
        self.animation_config = kwargs

        self.lines = self.create_lines()
        animations = self.create_line_anims()
        super().__init__(*animations)

    def _get_point(self) -> Point3D:
        if isinstance(self.source, Mobject):
            return self.source.get_center()
        return np.asarray(self.source)

    def begin(self) -> None:
        # A mobject can have moved since the animation was created.
        point = self._get_point()
        self.lines.shift(point - self.point)
        self.point = point
        super().begin()
        self.scene.add(self.lines)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(self.lines)

    def create_lines(self) -> VGroup[Line]:
        lines: VGroup[Line] = VGroup()
        for angle in np.arange(0, TAU, TAU / self.num_lines):
            line = Line(self.point, self.point + self.line_length * RIGHT)
            line.shift((self.flash_radius) * RIGHT)
            line.rotate(angle, about_point=self.point)
            lines.add(line)
        lines.set_color(self.color)
        lines.set_stroke(width=self.line_stroke_width)
        return lines

    def create_line_anims(self) -> Iterable[ShowPassingFlash]:
        return [
            ShowPassingFlash(
                line,
                time_width=self.time_width,
                run_time=self.run_time,
                **self.animation_config,
            )
            for line in self.lines
        ]


class ShowPassingFlash(ShowPartial):
    r"""Show only a sliver of the VMobject each frame.

    Remove the mobject from the scene after the play. It is whole again when the animation
    is over.

    Parameters
    ----------
    mobject
        The mobject whose stroke is animated.
    time_width
        The length of the sliver relative to the length of the stroke.

    Examples
    --------
    .. manim:: TimeWidthValues

        class TimeWidthValues(Scene):
            def construct(self):
                p = RegularPolygon(5, color=DARK_GRAY, stroke_width=6).scale(3)
                lbl = VMobject()
                self.add(p, lbl)
                p = p.copy().set_color(BLUE)
                for time_width in [0.2, 0.5, 1, 2]:
                    lbl.become(Tex(r"\texttt{time\_width={{%.1f}}}"%time_width))
                    flash = p.copy()
                    self.add(flash)
                    self.play(ShowPassingFlash(
                        flash,
                        run_time=2,
                        time_width=time_width
                    ))
                    self.remove(flash)

    See Also
    --------
    :class:`~.Create`

    """

    def __init__(
        self, mobject: VMobject, time_width: float = 0.1, **kwargs: Any
    ) -> None:
        self.time_width = time_width
        super().__init__(mobject, **kwargs)

    def _get_bounds(self, alpha: float) -> tuple[float, float]:
        tw = self.time_width
        upper = interpolate(0, 1 + tw, alpha)
        lower = upper - tw
        upper = min(upper, 1)
        lower = max(lower, 0)
        return (lower, upper)

    def finish(self) -> None:
        super().finish()
        for submob, start in self.get_all_families_zipped():
            submob.pointwise_become_partial(start, 0, 1)


class ShowPassingFlashWithThinningStrokeWidth(AnimationGroup):
    def __init__(
        self,
        vmobject: VMobject,
        n_segments: int = 10,
        time_width: float = 0.1,
        *,
        scene: Scene,
        **kwargs: Any,
    ):
        self.scene = scene
        self.n_segments = n_segments
        self.time_width = time_width
        self.source = vmobject
        max_time_width = kwargs.pop("time_width", self.time_width)
        self.copies = [vmobject.copy() for _ in range(self.n_segments)]
        super().__init__(
            *(
                ShowPassingFlash(copy, time_width=time_width, **kwargs)
                for copy, time_width in zip(
                    self.copies,
                    np.linspace(max_time_width, 0, self.n_segments),
                    strict=True,
                )
            ),
        )

    def begin(self) -> None:
        stroke_widths = np.linspace(0, self.source.get_stroke_width(), self.n_segments)
        for copy, stroke_width in zip(self.copies, stroke_widths, strict=True):
            copy.become(self.source).set_stroke(width=stroke_width)
        super().begin()
        self.scene.add(*self.copies)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(*self.copies)


class ApplyWave(Homotopy):
    """Send a wave through the Mobject distorting it temporarily.

    Parameters
    ----------
    mobject
        The mobject to be distorted.
    direction
        The direction in which the wave nudges points of the shape
    amplitude
        The distance points of the shape get shifted
    wave_func
        The function defining the shape of one wave flank.
    time_width
        The length of the wave relative to the width of the mobject.
    ripples
        The number of ripples of the wave
    run_time
        The duration of the animation.

    Examples
    --------

    .. manim:: ApplyingWaves

        class ApplyingWaves(Scene):
            def construct(self):
                tex = Tex("WaveWaveWaveWaveWave").scale(2)
                self.add(tex)
                self.play(ApplyWave(tex))
                self.play(ApplyWave(
                    tex,
                    direction=RIGHT,
                    time_width=0.5,
                    amplitude=0.3
                ))
                self.play(ApplyWave(
                    tex,
                    ripples=4
                ), rate_func=linear)

    """

    def __init__(
        self,
        mobject: Mobject,
        direction: Vector3DLike = UP,
        amplitude: float = 0.2,
        wave_func: RateFunction = smooth,
        time_width: float = 1,
        ripples: int = 1,
        run_time: float = 2,
        **kwargs: Any,
    ):
        self.vect = amplitude * normalize(direction)
        self.wave_func = wave_func
        self.time_width = time_width
        self.ripples = ripples
        super().__init__(self._nudge, mobject, run_time=run_time, **kwargs)

    def begin(self) -> None:
        self.x_min = self.mobject.get_left()[0]
        self.x_max = self.mobject.get_right()[0]
        super().begin()

    def _wave(self, t: float) -> float:
        # Creates a wave with n ripples from a simple rate_func
        # This wave is build up as follows:
        # The time is split into 2*ripples phases. In every phase the amplitude
        # either rises to one or goes down to zero. Consecutive ripples will have
        # their amplitudes in opposing directions (first ripple from 0 to 1 to 0,
        # second from 0 to -1 to 0 and so on). This is how two ripples would be
        # divided into phases:

        #         ####|####        |            |
        #       ##    |    ##      |            |
        #     ##      |      ##    |            |
        # ####        |        ####|####        |        ####
        #             |            |    ##      |      ##
        #             |            |      ##    |    ##
        #             |            |        ####|####

        # However, this looks weird in the middle between two ripples. Therefore the
        # middle phases do actually use only one appropriately scaled version of the
        # rate like this:

        # 1 / 4 Time  | 2 / 4 Time            | 1 / 4 Time
        #         ####|######                 |
        #       ##    |      ###              |
        #     ##      |         ##            |
        # ####        |           #           |        ####
        #             |            ##         |      ##
        #             |              ###      |    ##
        #             |                 ######|####

        # Mirrored looks better in the way the wave is used.
        t = 1 - t

        # Clamp input
        if t >= 1 or t <= 0:
            return 0

        phases = self.ripples * 2
        phase = int(t * phases)
        if phase == 0:
            # First rising ripple
            return self.wave_func(t * phases)
        elif phase == phases - 1:
            # last ripple. Rising or falling depending on the number of ripples
            # The (ripples % 2)-term is used to make this distinction.
            t -= phase / phases  # Time relative to the phase
            return (1 - self.wave_func(t * phases)) * (2 * (self.ripples % 2) - 1)
        else:
            # Longer phases:
            phase = int((phase - 1) / 2)
            t -= (2 * phase + 1) / phases

            # Similar to last ripple:
            return (1 - 2 * self.wave_func(t * self.ripples)) * (1 - 2 * ((phase) % 2))

    def _nudge(
        self,
        x: float,
        y: float,
        z: float,
        t: float,
    ) -> tuple[float, float, float]:
        upper = interpolate(0, 1 + self.time_width, t)
        lower = upper - self.time_width
        relative_x = inverse_interpolate(self.x_min, self.x_max, x)
        wave_phase = inverse_interpolate(lower, upper, relative_x)
        nudge = self._wave(wave_phase) * self.vect
        return_value: tuple[float, float, float] = np.array([x, y, z]) + nudge
        return return_value


class Wiggle(LaggedAnimation):
    """Wiggle a Mobject.

    Parameters
    ----------
    mobject
        The mobject to wiggle.
    scale_value
        The factor by which the mobject will be temporarily scaled.
    rotation_angle
        The wiggle angle.
    n_wiggles
        The number of wiggles.
    scale_about_point
        The point about which the mobject gets scaled.
    rotate_about_point
        The point around which the mobject gets rotated.
    run_time
        The duration of the animation

    Examples
    --------

    .. manim:: ApplyingWaves

        class ApplyingWaves(Scene):
            def construct(self):
                tex = Tex("Wiggle").scale(3)
                self.add(tex)
                self.play(Wiggle(tex))
                self.wait()

    """

    def __init__(
        self,
        mobject: Mobject,
        scale_value: float = 1.1,
        rotation_angle: float = 0.01 * TAU,
        n_wiggles: int = 6,
        scale_about_point: Point3DLike | None = None,
        rotate_about_point: Point3DLike | None = None,
        run_time: float = 2,
        **kwargs: Any,
    ):
        self.scale_value = scale_value
        self.rotation_angle = rotation_angle
        self.n_wiggles = n_wiggles
        self.scale_about_point = scale_about_point
        if scale_about_point is not None:
            self.scale_about_point = np.array(scale_about_point)
        self.rotate_about_point = rotate_about_point
        if rotate_about_point is not None:
            self.rotate_about_point = np.array(rotate_about_point)
        super().__init__(mobject, run_time=run_time, **kwargs)

    def get_scale_about_point(self) -> Point3D:
        if self.scale_about_point is None:
            return self.mobject.get_center()
        return self.scale_about_point

    def get_rotate_about_point(self) -> Point3D:
        if self.rotate_about_point is None:
            return self.mobject.get_center()
        return self.rotate_about_point

    def interpolate_submobject(
        self,
        submobject: Mobject,
        starting_submobject: Mobject,
        alpha: float,
    ) -> Self:
        submobject.points = starting_submobject.points
        submobject.scale(
            interpolate(1, self.scale_value, there_and_back(alpha)),
            about_point=self.get_scale_about_point(),
        )
        submobject.rotate(
            wiggle(alpha, self.n_wiggles) * self.rotation_angle,
            about_point=self.get_rotate_about_point(),
        )
        return self


class Circumscribe(Succession):
    r"""Draw a temporary line surrounding the mobject.

    Parameters
    ----------
    mobject
        The mobject to be circumscribed.
    shape
        The shape with which to surround the given mobject. Should be either
        :class:`~.Rectangle` or :class:`~.Circle`
    fade_in
        Whether to make the surrounding shape to fade in. It will be drawn otherwise.
    fade_out
        Whether to make the surrounding shape to fade out. It will be undrawn otherwise.
    time_width
        The time_width of the drawing and undrawing. Gets ignored if either `fade_in` or `fade_out` is `True`.
    buff
        The distance between the surrounding shape and the given mobject.
    color
        The color of the surrounding shape.
    run_time
        The duration of the entire animation.
    scene
        The scene in which the animation is played, usually ``self``. The frame is added to it
        for the time of the animation.
    kwargs
        Additional arguments to be passed to the :class:`~.Succession` constructor

    Examples
    --------

    .. manim:: UsingCircumscribe

        class UsingCircumscribe(Scene):
            def construct(self):
                lbl = Tex(r"Circum-\\scribe").scale(2)
                self.add(lbl)
                self.play(Circumscribe(lbl, scene=self))
                self.play(Circumscribe(lbl, Circle, scene=self))
                self.play(Circumscribe(lbl, fade_out=True, scene=self))
                self.play(Circumscribe(lbl, time_width=2, scene=self))
                self.play(Circumscribe(lbl, Circle, True, scene=self))

    """

    def __init__(
        self,
        mobject: Mobject,
        shape: type[Rectangle] | type[Circle] = Rectangle,
        fade_in: bool = False,
        fade_out: bool = False,
        time_width: float = 0.3,
        buff: float = SMALL_BUFF,
        color: ParsableManimColor = PURE_YELLOW,
        run_time: float = 1,
        stroke_width: float = DEFAULT_STROKE_WIDTH,
        *,
        scene: Scene,
        **kwargs: Any,
    ):
        self.scene = scene
        self.source = mobject
        self.shape = shape
        self.buff = buff
        self.color = color
        self.stroke_width = stroke_width
        # A frame that was faded in is undrawn from its start.
        self.reverse_frame = fade_in and not fade_out
        self.frame = frame = self.create_frame()

        if fade_in and fade_out:
            super().__init__(
                FadeIn(frame, run_time=run_time / 2),
                FadeOut(frame, run_time=run_time / 2),
                **kwargs,
            )
        elif fade_in:
            super().__init__(
                FadeIn(frame, run_time=run_time / 2),
                Uncreate(frame, run_time=run_time / 2),
                **kwargs,
            )
        elif fade_out:
            super().__init__(
                Create(frame, run_time=run_time / 2),
                FadeOut(frame, run_time=run_time / 2),
                **kwargs,
            )
        else:
            super().__init__(
                ShowPassingFlash(frame, time_width, run_time=run_time), **kwargs
            )

    def create_frame(self) -> SurroundingRectangle | Circle:
        """Create the frame around the current state of the mobject."""
        if self.shape is Rectangle:
            frame: SurroundingRectangle | Circle = SurroundingRectangle(
                self.source,
                color=self.color,
                buff=self.buff,
                stroke_width=self.stroke_width,
            )
        elif self.shape is Circle:
            frame = Circle(color=self.color, stroke_width=self.stroke_width).surround(
                self.source,
                buffer_factor=1,
            )
            radius = frame.width / 2
            frame.scale((radius + self.buff) / radius)
        else:
            raise ValueError("shape should be either Rectangle or Circle.")
        if self.reverse_frame:
            frame.reverse_direction()
        return frame

    def begin(self) -> None:
        self.frame.become(self.create_frame())
        super().begin()
        self.scene.add(self.frame)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(self.frame)


class Blink(Succession):
    """Blink the mobject.

    Parameters
    ----------
    mobject
        The mobject to be blinked.
    time_on
        The duration that the mobject is shown for one blink.
    time_off
        The duration that the mobject is hidden for one blink.
    blinks
        The number of blinks
    hide_at_end
        Whether to hide the mobject at the end of the animation.
    kwargs
        Additional arguments to be passed to the :class:`~.Succession` constructor.

    Examples
    --------

    .. manim:: BlinkingExample

        class BlinkingExample(Scene):
            def construct(self):
                text = Text("Blinking").scale(1.5)
                self.add(text)
                self.play(Blink(text, blinks=3), rate_func=linear)

    """

    def __init__(
        self,
        mobject: Mobject,
        time_on: float = 0.5,
        time_off: float = 0.5,
        blinks: int = 1,
        hide_at_end: bool = False,
        **kwargs: Any,
    ):
        animations = [
            UpdateFromFunc(
                mobject,
                update_function=lambda mob: mob.set_opacity(1.0),
                run_time=time_on,
            ),
            UpdateFromFunc(
                mobject,
                update_function=lambda mob: mob.set_opacity(0.0),
                run_time=time_off,
            ),
        ] * blinks

        if not hide_at_end:
            animations.append(
                UpdateFromFunc(
                    mobject,
                    update_function=lambda mob: mob.set_opacity(1.0),
                    run_time=time_on,
                ),
            )

        super().__init__(*animations, **kwargs)
