=========================
Animation Quick Reference
=========================

An overview of animations.


.. note::

    An exhaustive list of all animations and their properties can be found in the :doc:`Reference Manual </reference_index/animations>`.


.. grid:: 1 1 1 2
    :gutter: 3 3 3 3

    .. grid-item-card:: Add
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: AddScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Add

            class AddScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Succession(
                            Add(
                                Square().shift(2 * LEFT),
                                run_time=0.5,
                            ),
                            Add(
                                Circle().shift(2 * RIGHT),
                                run_time=0.5,
                            ),
                        )
                    )

    .. grid-item-card:: AddTextLetterByLetter
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: AddTextLetterByLetterScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: AddTextLetterByLetter

            class AddTextLetterByLetterScene(Scene):
                def construct(self) -> None:
                    self.play(
                        AddTextLetterByLetter(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: AddTextWordByWord
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: AddTextWordByWordScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: AddTextWordByWord

            class AddTextWordByWordScene(Scene):
                def construct(self) -> None:
                    self.play(
                        AddTextWordByWord(
                            Text(
                                "Hello World",
                                font_size=96,
                            ),
                        )
                    )

    .. grid-item-card:: AnimationGroup
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: AnimationGroupScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: AnimationGroup

            class AnimationGroupScene(Scene):
                def construct(self) -> None:
                    self.play(
                        AnimationGroup(
                            Create(Square().shift(2 * LEFT)),
                            Create(Circle().shift(2 * RIGHT)),
                        )
                    )

    .. grid-item-card:: ApplyComplexFunction
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyComplexFunctionScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyComplexFunction

            class ApplyComplexFunctionScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyComplexFunction(
                            lambda z: (
                                z**2 / 2
                            ),
                            ComplexPlane(
                                x_range=(-3, 3),
                                y_range=(-3, 3),
                            ).prepare_for_nonlinear_transform(),
                        )
                    )

    .. grid-item-card:: ApplyFunction
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyFunctionScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyFunction

            class ApplyFunctionScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyFunction(
                            lambda mobject: (
                                mobject
                                .scale(2)
                                .set_color(RED)
                            ),
                            Square(),
                        )
                    )

    .. grid-item-card:: ApplyMatrix
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyMatrixScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyMatrix

            class ApplyMatrixScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyMatrix(
                            [[1, 1], [0, 1]],
                            Square(),
                        )
                    )

    .. grid-item-card:: ApplyMethod
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyMethodScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyMethod

            class ApplyMethodScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyMethod(
                            Square().shift,
                            2 * RIGHT,
                        )
                    )

    .. grid-item-card:: ApplyPointwiseFunction
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyPointwiseFunctionScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyPointwiseFunction

            class ApplyPointwiseFunctionScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyPointwiseFunction(
                            lambda point: (
                                point + np.sin(point[1] * PI) * RIGHT / 2
                            ),
                            Square(side_length=4),
                        )
                    )

    .. grid-item-card:: ApplyWave
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ApplyWaveScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ApplyWave

            class ApplyWaveScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ApplyWave(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: Blink
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: BlinkScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Blink

            class BlinkScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Blink(
                            Square(),
                            blinks=3,
                        )
                    )

    .. grid-item-card:: Broadcast
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: BroadcastScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Broadcast

            class BroadcastScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Broadcast(
                            Circle(radius=3),
                        )
                    )

    .. grid-item-card:: ChangeDecimalToValue
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ChangeDecimalToValueScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ChangeDecimalToValue

            class ChangeDecimalToValueScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ChangeDecimalToValue(
                            DecimalNumber(
                                0,
                                font_size=144,
                            ),
                            100,
                        )
                    )

    .. grid-item-card:: ChangeSpeed
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ChangeSpeedScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ChangeSpeed

            class ChangeSpeedScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ChangeSpeed(
                            Rotate(
                                Square(),
                                angle=PI,
                            ),
                            speedinfo={
                                0.3: 1,
                                0.4: 0.1,
                                0.6: 0.1,
                                1: 1,
                            },
                        )
                    )

    .. grid-item-card:: ChangingDecimal
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ChangingDecimalScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ChangingDecimal

            class ChangingDecimalScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ChangingDecimal(
                            DecimalNumber(
                                0,
                                font_size=144,
                            ),
                            lambda alpha: (
                                100 * alpha
                            ),
                        )
                    )

    .. grid-item-card:: Circumscribe
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: CircumscribeScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Circumscribe

            class CircumscribeScene(Scene):
                def construct(self) -> None:
                    self.add(Text("Hello", font_size=144))
                    self.play(
                        Circumscribe(
                            Text(
                                "Hello",
                                font_size=144,
                            )
                        )
                    )

    .. grid-item-card:: ClockwiseTransform
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ClockwiseTransformScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ClockwiseTransform

            class ClockwiseTransformScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ClockwiseTransform(
                            Square().shift(2 * LEFT),
                            Circle().shift(2 * RIGHT),
                        )
                    )

    .. grid-item-card:: ComplexHomotopy
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ComplexHomotopyScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ComplexHomotopy

            class ComplexHomotopyScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ComplexHomotopy(
                            lambda z, t: (
                                z * np.exp(1j * t * PI / 2) * (1 + t)
                            ),
                            Square(),
                        )
                    )

    .. grid-item-card:: CounterclockwiseTransform
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: CounterclockwiseTransformScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: CounterclockwiseTransform

            class CounterclockwiseTransformScene(Scene):
                def construct(self) -> None:
                    self.play(
                        CounterclockwiseTransform(
                            Square().shift(2 * LEFT),
                            Circle().shift(2 * RIGHT),
                        )
                    )

    .. grid-item-card:: Create
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: CreateScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Create

            class CreateScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Create(
                            Circle(radius=2),
                        )
                    )

    .. grid-item-card:: CyclicReplace
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: CyclicReplaceScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: CyclicReplace

            class CyclicReplaceScene(Scene):
                def construct(self) -> None:
                    self.play(
                        CyclicReplace(
                            Square().shift(3 * LEFT),
                            Circle(),
                            Triangle().shift(3 * RIGHT),
                        )
                    )

    .. grid-item-card:: DrawBorderThenFill
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: DrawBorderThenFillScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: DrawBorderThenFill

            class DrawBorderThenFillScene(Scene):
                def construct(self) -> None:
                    self.play(
                        DrawBorderThenFill(
                            Square(
                                side_length=4,
                                fill_opacity=1,
                            ),
                        )
                    )

    .. grid-item-card:: FadeIn
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FadeInScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FadeIn

            class FadeInScene(Scene):
                def construct(self) -> None:
                    self.play(
                        FadeIn(
                            Square(),
                            shift=UP,
                        )
                    )

    .. grid-item-card:: FadeOut
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FadeOutScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FadeOut

            class FadeOutScene(Scene):
                def construct(self) -> None:
                    self.play(
                        FadeOut(
                            Square(),
                            shift=DOWN,
                        )
                    )

    .. grid-item-card:: FadeToColor
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FadeToColorScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FadeToColor

            class FadeToColorScene(Scene):
                def construct(self) -> None:
                    self.play(
                        FadeToColor(
                            Square(),
                            RED,
                        )
                    )

    .. grid-item-card:: FadeTransform
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FadeTransformScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FadeTransform

            class FadeTransformScene(Scene):
                def construct(self) -> None:
                    self.play(
                        FadeTransform(
                            Square(),
                            Circle(),
                        )
                    )

    .. grid-item-card:: FadeTransformPieces
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FadeTransformPiecesScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FadeTransformPieces

            class FadeTransformPiecesScene(Scene):
                def construct(self) -> None:
                    self.play(
                        FadeTransformPieces(
                            VGroup(
                                Square(),
                                Circle(),
                            ).arrange(RIGHT),
                            VGroup(
                                Triangle(),
                                Star(),
                            ).arrange(RIGHT),
                        )
                    )

    .. grid-item-card:: Flash
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FlashScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Flash

            class FlashScene(Scene):
                def construct(self) -> None:
                    dot = Dot()
                    self.add(dot)
                    self.play(
                        Flash(
                            dot,
                            flash_radius=0.5,
                        )
                    )

    .. grid-item-card:: FocusOn
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: FocusOnScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: FocusOn

            class FocusOnScene(Scene):
                def construct(self) -> None:
                    dot = Dot()
                    self.add(dot)
                    self.play(
                        FocusOn(dot)
                    )

    .. grid-item-card:: GrowArrow
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: GrowArrowScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: GrowArrow

            class GrowArrowScene(Scene):
                def construct(self) -> None:
                    self.play(
                        GrowArrow(
                            Arrow(
                                2 * LEFT,
                                2 * RIGHT,
                            ),
                        )
                    )

    .. grid-item-card:: GrowFromCenter
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: GrowFromCenterScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: GrowFromCenter

            class GrowFromCenterScene(Scene):
                def construct(self) -> None:
                    self.play(
                        GrowFromCenter(
                            Square(),
                        )
                    )

    .. grid-item-card:: GrowFromEdge
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: GrowFromEdgeScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: GrowFromEdge

            class GrowFromEdgeScene(Scene):
                def construct(self) -> None:
                    self.play(
                        GrowFromEdge(
                            Square(),
                            DOWN,
                        )
                    )

    .. grid-item-card:: GrowFromPoint
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: GrowFromPointScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: GrowFromPoint

            class GrowFromPointScene(Scene):
                def construct(self) -> None:
                    self.play(
                        GrowFromPoint(
                            Square(),
                            (-3, -2, 0),
                        )
                    )

    .. grid-item-card:: Homotopy
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: HomotopyScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Homotopy

            class HomotopyScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Homotopy(
                            lambda x, y, z, t: (
                                (x + t * y, y, z)
                            ),
                            Square(),
                        )
                    )

    .. grid-item-card:: Indicate
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: IndicateScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Indicate

            class IndicateScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Indicate(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: LaggedStart
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: LaggedStartScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: LaggedStart

            class LaggedStartScene(Scene):
                def construct(self) -> None:
                    self.play(
                        LaggedStart(
                            *(
                                GrowFromCenter(
                                    Square().shift(x * RIGHT),
                                )
                                for x in (-3, 0, 3)
                            ),
                            lag_ratio=0.5,
                        )
                    )

    .. grid-item-card:: LaggedStartMap
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: LaggedStartMapScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: LaggedStartMap

            class LaggedStartMapScene(Scene):
                def construct(self) -> None:
                    self.play(
                        LaggedStartMap(
                            FadeIn,
                            VGroup(
                                Square() for _ in range(4)
                            ).arrange(RIGHT),
                            lag_ratio=0.5,
                        )
                    )

    .. grid-item-card:: MaintainPositionRelativeTo
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: MaintainPositionRelativeToScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: MaintainPositionRelativeTo

            class MaintainPositionRelativeToScene(Scene):
                def construct(self) -> None:
                    square = Square()
                    dot = Dot().next_to(square, UP)
                    self.play(
                        square.animate.shift(2 * RIGHT),
                        MaintainPositionRelativeTo(
                            dot,
                            square,
                        ),
                    )

    .. grid-item-card:: MoveAlongPath
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: MoveAlongPathScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: MoveAlongPath

            class MoveAlongPathScene(Scene):
                def construct(self) -> None:
                    path = Circle(radius=2, color=GRAY)
                    self.add(path)
                    self.play(
                        MoveAlongPath(
                            Dot(),
                            path,
                        )
                    )

    .. grid-item-card:: MoveToTarget
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: MoveToTargetScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: MoveToTarget

            class MoveToTargetScene(Scene):
                def construct(self) -> None:
                    square = Square()
                    square.generate_target()
                    square.target.shift(2 * RIGHT).set_color(RED)
                    self.play(
                        MoveToTarget(
                            square,
                        )
                    )

    .. grid-item-card:: PhaseFlow
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: PhaseFlowScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: PhaseFlow

            class PhaseFlowScene(Scene):
                def construct(self) -> None:
                    self.play(
                        PhaseFlow(
                            lambda point: (
                                np.array([-point[1], point[0], 0])
                            ),
                            Square().shift(2 * RIGHT),
                        )
                    )

    .. grid-item-card:: RemoveTextLetterByLetter
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: RemoveTextLetterByLetterScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: RemoveTextLetterByLetter

            class RemoveTextLetterByLetterScene(Scene):
                def construct(self) -> None:
                    self.play(
                        RemoveTextLetterByLetter(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: ReplacementTransform
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ReplacementTransformScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ReplacementTransform

            class ReplacementTransformScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ReplacementTransform(
                            Square(),
                            Circle(),
                        )
                    )

    .. grid-item-card:: Restore
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: RestoreScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Restore

            class RestoreScene(Scene):
                def construct(self) -> None:
                    square = Square()
                    square.save_state()
                    square.shift(2 * RIGHT).set_color(RED)
                    self.add(square)
                    self.play(
                        Restore(
                            square,
                        )
                    )

    .. grid-item-card:: Rotate
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: RotateScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Rotate

            class RotateScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Rotate(
                            Square(),
                            angle=PI / 2,
                        )
                    )

    .. grid-item-card:: Rotating
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: RotatingScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Rotating

            class RotatingScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Rotating(
                            Square(),
                            angle=PI,
                            run_time=2,
                        )
                    )

    .. grid-item-card:: ScaleInPlace
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ScaleInPlaceScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ScaleInPlace

            class ScaleInPlaceScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ScaleInPlace(
                            Square(),
                            2,
                        )
                    )

    .. grid-item-card:: ShowIncreasingSubsets
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ShowIncreasingSubsetsScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ShowIncreasingSubsets

            class ShowIncreasingSubsetsScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ShowIncreasingSubsets(
                            Text(
                                "Hello",
                                font_size=144,
                            )
                        )
                    )

    .. grid-item-card:: ShowPassingFlash
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ShowPassingFlashScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ShowPassingFlash

            class ShowPassingFlashScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ShowPassingFlash(
                            Circle(
                                radius=2,
                                color=YELLOW,
                            ),
                            time_width=0.5,
                        )
                    )

    .. grid-item-card:: ShowPassingFlashWithThinningStrokeWidth
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ShowPassingFlashWithThinningStrokeWidthScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ShowPassingFlashWithThinningStrokeWidth

            class ShowPassingFlashWithThinningStrokeWidthScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ShowPassingFlashWithThinningStrokeWidth(
                            Circle(
                                radius=2,
                                color=YELLOW,
                            ),
                            time_width=0.5,
                        )
                    )

    .. grid-item-card:: ShowSubmobjectsOneByOne
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ShowSubmobjectsOneByOneScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ShowSubmobjectsOneByOne

            class ShowSubmobjectsOneByOneScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ShowSubmobjectsOneByOne(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: ShrinkToCenter
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: ShrinkToCenterScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: ShrinkToCenter

            class ShrinkToCenterScene(Scene):
                def construct(self) -> None:
                    self.play(
                        ShrinkToCenter(
                            Square(),
                        )
                    )

    .. grid-item-card:: SpinInFromNothing
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: SpinInFromNothingScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: SpinInFromNothing

            class SpinInFromNothingScene(Scene):
                def construct(self) -> None:
                    self.play(
                        SpinInFromNothing(
                            Square(),
                        )
                    )

    .. grid-item-card:: SpiralIn
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: SpiralInScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: SpiralIn

            class SpiralInScene(Scene):
                def construct(self) -> None:
                    self.play(
                        SpiralIn(
                            VGroup(
                                Square(),
                                Circle(),
                                Triangle(),
                            ).arrange(RIGHT),
                        )
                    )

    .. grid-item-card:: Succession
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: SuccessionScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Succession

            class SuccessionScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Succession(
                            GrowFromCenter(
                                Square().shift(x * RIGHT),
                            )
                            for x in (-3, 0, 3)
                        )
                    )

    .. grid-item-card:: Swap
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: SwapScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Swap

            class SwapScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Swap(
                            Square().shift(2 * LEFT),
                            Circle().shift(2 * RIGHT),
                        )
                    )

    .. grid-item-card:: Transform
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: TransformScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Transform

            class TransformScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Transform(
                            Square(),
                            Circle(),
                        )
                    )

    .. grid-item-card:: TransformFromCopy
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: TransformFromCopyScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: TransformFromCopy

            class TransformFromCopyScene(Scene):
                def construct(self) -> None:
                    square = Square().shift(2 * LEFT)
                    self.add(square)
                    self.play(
                        TransformFromCopy(
                            square,
                            Circle().shift(2 * RIGHT),
                        )
                    )

    .. grid-item-card:: TransformMatchingShapes
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: TransformMatchingShapesScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: TransformMatchingShapes

            class TransformMatchingShapesScene(Scene):
                def construct(self) -> None:
                    self.play(
                        TransformMatchingShapes(
                            Text("the morse code", font_size=72),
                            Text("here come dots", font_size=72),
                        )
                    )

    .. grid-item-card:: TransformMatchingTex
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: TransformMatchingTexScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: TransformMatchingTex

            class TransformMatchingTexScene(Scene):
                def construct(self) -> None:
                    self.play(
                        TransformMatchingTex(
                            MathTex(
                                "a", "+", "b",
                                font_size=144,
                            ),
                            MathTex(
                                "b", "+", "a",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: TypeWithCursor
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: TypeWithCursorScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: TypeWithCursor

            class TypeWithCursorScene(Scene):
                def construct(self) -> None:
                    text = Text("Hello", font_size=144)
                    cursor = Rectangle(height=1.5, width=0.1, fill_opacity=1, color=WHITE).move_to(text[0])
                    self.play(
                        TypeWithCursor(
                            text,
                            cursor,
                        )
                    )

    .. grid-item-card:: Uncreate
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: UncreateScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Uncreate

            class UncreateScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Uncreate(
                            Circle(radius=2),
                        )
                    )

    .. grid-item-card:: UntypeWithCursor
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: UntypeWithCursorScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: UntypeWithCursor

            class UntypeWithCursorScene(Scene):
                def construct(self) -> None:
                    text = Text("Hello", font_size=144)
                    cursor = Rectangle(height=1.5, width=0.1, fill_opacity=1, color=WHITE).move_to(text[-1])
                    self.add(text)
                    self.play(
                        UntypeWithCursor(
                            text,
                            cursor,
                        )
                    )

    .. grid-item-card:: Unwrite
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: UnwriteScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Unwrite

            class UnwriteScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Unwrite(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: UpdateFromAlphaFunc
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: UpdateFromAlphaFuncScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: UpdateFromAlphaFunc

            class UpdateFromAlphaFuncScene(Scene):
                def construct(self) -> None:
                    self.play(
                        UpdateFromAlphaFunc(
                            Square(),
                            lambda mobject, alpha: (
                                mobject
                                .set_fill(
                                    RED,
                                    opacity=alpha,
                                )
                            ),
                        )
                    )

    .. grid-item-card:: UpdateFromFunc
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: UpdateFromFuncScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: UpdateFromFunc

            class UpdateFromFuncScene(Scene):
                def construct(self) -> None:
                    square = Square()
                    dot = Dot()
                    self.play(
                        square.animate.shift(2 * RIGHT),
                        UpdateFromFunc(
                            dot,
                            lambda mobject: (
                                mobject.move_to(square)
                            ),
                        ),
                    )

    .. grid-item-card:: Wait
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: WaitScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Wait

            class WaitScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Succession(
                            Create(Square().shift(2 * LEFT)),
                            Wait(1),
                            Create(Circle().shift(2 * RIGHT)),
                        )
                    )

    .. grid-item-card:: Wiggle
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: WiggleScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Wiggle

            class WiggleScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Wiggle(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )

    .. grid-item-card:: Write
        :class-title: sd-text-center
        :class-body: sd-p-1

        .. manim:: WriteScene
            :no_autoplay:
            :hide_levels: 3
            :title: None
            :ref_classes: Write

            class WriteScene(Scene):
                def construct(self) -> None:
                    self.play(
                        Write(
                            Text(
                                "Hello",
                                font_size=144,
                            ),
                        )
                    )
