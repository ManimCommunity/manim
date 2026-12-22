"""Paints are immutable values that vectorized mobjects are colored with."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterable

import numpy as np
import pytest

from manim import (
    BLACK,
    BLUE,
    DOWN,
    GREEN,
    LEFT,
    PI,
    RED,
    RIGHT,
    UL,
    ColorField,
    LinearGradient,
    SolidColor,
    Square,
    Transform,
    interpolate_paint,
)
from manim.appearance.paint import Paint, sample_paint
from manim.utils.color import ManimColor, ParsableManimColor
from manim.utils.space_ops import rotate_vector
from manim.utils.versioned_fields import field_version


def test_paints_cannot_be_changed() -> None:
    solid = SolidColor(RED, 0.5)
    gradient = LinearGradient([RED, BLUE])
    for paint in (solid, gradient):
        with pytest.raises(AttributeError):
            paint._rgbas = np.zeros((1, 4))
        with pytest.raises(ValueError, match="read-only"):
            paint.rgbas[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        gradient.direction[0] = 1


@pytest.mark.parametrize("protocol", [4, 5])
def test_unpickled_paints_keep_arrays_read_only(protocol: int) -> None:
    import pickle

    from manim.appearance.paint import VertexColors

    for paint in (
        SolidColor(RED),
        LinearGradient([RED, BLUE]),
        VertexColors([[1, 0, 0, 1]]),
    ):
        restored = pickle.loads(pickle.dumps(paint, protocol=protocol))
        assert restored == paint
        with pytest.raises(ValueError, match="read-only"):
            restored.rgbas[0, 0] = 0
        if isinstance(restored, LinearGradient):
            assert not restored.direction.flags.writeable


def test_a_paint_copies_what_it_is_given() -> None:
    opacities = np.array([0.2, 0.8])
    direction = np.array([1.0, 0.0, 0.0])
    gradient = LinearGradient([RED, BLUE], opacities, direction)
    opacities[0], direction[0] = 1, 0
    np.testing.assert_array_equal(gradient.opacities, [0.2, 0.8])
    np.testing.assert_array_equal(gradient.direction, RIGHT)


def test_gradients_default_to_up_left() -> None:
    np.testing.assert_array_equal(LinearGradient([RED, BLUE]).direction, UL)


def test_interpolation_keeps_the_paints_themselves() -> None:
    start, end = SolidColor(RED), LinearGradient([BLUE, GREEN], direction=RIGHT)
    assert interpolate_paint(start, end, 0) is start
    assert interpolate_paint(start, end, 1) is end
    assert interpolate_paint(start, start, 0.3) is start
    middle = interpolate_paint(start, end, 0.5)
    assert isinstance(middle, LinearGradient)
    np.testing.assert_allclose(
        middle.rgbas, (np.repeat(start.rgbas, 2, axis=0) + end.rgbas) / 2
    )
    # A solid takes the other paint's direction.
    np.testing.assert_array_equal(middle.direction, RIGHT)


@pytest.mark.parametrize("alpha", [1e-6, 0.25, 0.5, 1 - 1e-6])
def test_gradient_interpolation_preserves_both_sets_of_stops(alpha: float) -> None:
    # The half-way stop of one gradient and thirds of the other must all survive.
    a = LinearGradient([RED, GREEN, BLUE], [1, 0, 1], RIGHT)
    b = LinearGradient([GREEN, RED, BLUE, GREEN], [0, 1, 0, 0.7], RIGHT)
    points = np.linspace(-RIGHT, RIGHT, 61)
    expected = (1 - alpha) * sample_paint(a, points) + alpha * sample_paint(b, points)
    np.testing.assert_allclose(
        sample_paint(interpolate_paint(a, b, alpha), points), expected, atol=1e-14
    )


def test_large_coprime_stop_counts_do_not_require_a_product_sized_grid() -> None:
    a = LinearGradient([RED] * 1001, direction=RIGHT)
    b = LinearGradient([BLUE] * 1002, direction=RIGHT)
    middle = interpolate_paint(a, b, 0.5)
    assert len(middle.rgbas) <= 4097
    np.testing.assert_allclose(middle.rgbas[0], (a.rgbas[0] + b.rgbas[0]) / 2)


def test_opposite_gradients_can_describe_the_same_paint() -> None:
    start = LinearGradient([RED, GREEN, BLUE], [0, 1, 0.5], RIGHT)
    end = LinearGradient([BLUE, GREEN, RED], [0.5, 1, 0], -RIGHT)
    middle = interpolate_paint(start, end, 0.5)
    assert isinstance(middle, LinearGradient)
    np.testing.assert_array_equal(middle.direction, RIGHT)
    np.testing.assert_allclose(middle.rgbas, start.rgbas)


def test_a_geometry_only_transform_changes_no_paint_version() -> None:
    square = Square().set_fill(RED, opacity=1)
    target = square.copy().shift(RIGHT).scale(0.5)
    versions = {name: field_version(square, name) for name in ("fill", "stroke")}
    animation = Transform(square, target)
    animation.begin()
    for alpha in (0.25, 0.5, 1):
        animation.interpolate(alpha)
    assert {name: field_version(square, name) for name in versions} == versions


def test_rotate_turns_gradients_and_leaves_solids() -> None:
    square = Square().set_fill([RED, BLUE], opacity=1)
    stroke = square.stroke
    square.rotate(PI / 2)
    np.testing.assert_allclose(square.fill.direction, rotate_vector(UL, PI / 2))
    assert square.stroke is stroke


def test_setters_keep_what_they_are_not_given() -> None:
    square = Square().set_fill([RED, BLUE], opacity=1).rotate(PI / 4)
    direction = square.fill.direction
    square.set_fill(opacity=0.5)
    np.testing.assert_array_equal(square.fill.direction, direction)
    assert square.get_fill_colors() == [RED, BLUE]
    square.set_fill(GREEN)
    np.testing.assert_allclose(square.get_fill_opacities(), [0.5, 0.5])


def test_setters_take_paints() -> None:
    gradient = LinearGradient([RED, BLUE], direction=DOWN)
    square = Square().set_fill(gradient)
    assert square.fill is gradient
    assert square.set_stroke(SolidColor(GREEN)).stroke.color == GREEN


def test_match_style_carries_the_paint() -> None:
    source = Square().set_fill(LinearGradient([RED, BLUE], direction=DOWN))
    target = Square().match_style(source)
    assert target.fill is source.fill


def test_copies_share_their_paints() -> None:
    square = Square().set_fill(RED, opacity=1)
    assert square.copy().fill is square.fill


_HASH = """
from manim import RED, Square, LinearGradient
from manim.utils.hashing import _get_json, _Memoizer
square = Square().set_fill(LinearGradient([RED, "#00FF00"]), opacity=1)
print(_get_json(square.fill, _Memoizer()))
"""


def test_paints_hash_by_content_in_any_process() -> None:
    from manim.utils.hashing import _get_json, _Memoizer

    def json(paint: Paint) -> str:
        return _get_json(paint, _Memoizer())

    assert json(SolidColor(RED)) == json(SolidColor(RED))
    assert json(SolidColor(RED)) != json(SolidColor(BLUE))
    assert json(LinearGradient([RED, BLUE])) != json(
        LinearGradient([RED, BLUE], direction=RIGHT)
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", _HASH], capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    }
    assert len(runs) == 1


def _field(opacity=1.0, corners=None):
    return ColorField(
        [[[1, 0, 0, 1], [0, 0, 1, 1]]],
        corners or [[-2, 1, 0], [2, 1, 0], [-2, -1, 0]],
        opacity,
    )


def test_fields_on_one_grid_fade_and_other_pairs_switch_at_the_end() -> None:
    field = _field()
    faded = field.with_opacity(0)
    middle = interpolate_paint(field, faded, 0.25)
    assert middle.same_grid(field)
    assert middle.opacity == pytest.approx(0.75)
    assert interpolate_paint(field, faded, 1) is faded
    other = _field(corners=[[-2, 2, 0], [2, 2, 0], [-2, -2, 0]])
    assert interpolate_paint(field, other, 0.99) is field
    assert interpolate_paint(field, other, 1) is other
    solid = SolidColor(GREEN)
    assert interpolate_paint(solid, field, 0.5) is solid
    assert interpolate_paint(field, solid, 1) is solid


def test_a_field_comes_back_with_there_and_back() -> None:
    from manim import there_and_back

    square = Square().set_stroke(_field())
    target = square.copy().set_stroke(SolidColor(GREEN))
    animation = Transform(square, target, rate_func=there_and_back)
    animation.begin()
    animation.interpolate(1)
    assert isinstance(square.stroke, ColorField)


def test_opacity_changes_keep_the_grid() -> None:
    field = _field()
    square = Square().set_stroke(field)
    square.set_stroke(opacity=0.5)
    assert square.stroke.same_grid(field)
    assert square.stroke.opacity == 0.5
    square.fade(0.5)
    assert square.stroke.opacity == pytest.approx(0.25)
    assert square.stroke.same_grid(field)


def test_match_style_carries_a_field() -> None:
    source = Square().set_stroke(_field())
    assert Square().match_style(source).stroke is source.stroke


def test_field_hashes_depend_on_the_content() -> None:
    from manim.utils.hashing import _get_json, _Memoizer

    def json(paint):
        return _get_json(paint, _Memoizer())

    assert json(_field()) == json(_field())
    assert json(_field()) != json(_field(0.5))
    assert json(_field()) != json(_field(corners=[[-2, 2, 0], [2, 2, 0], [-2, -2, 0]]))


def test_from_function_samples_texel_centres() -> None:
    field = ColorField.from_function(
        lambda point: (point[0] > 0, 0, 1), (-2, 2), (-1, 1), (4, 2)
    )
    assert field.grid.shape == (2, 4, 4)
    np.testing.assert_array_equal(field.grid[0, :, 0], [0, 0, 1, 1])
    vectorized = ColorField.from_function(
        lambda points: np.column_stack(
            [points[:, 0] > 0, np.zeros(len(points)), np.ones(len(points))]
        ),
        (-2, 2),
        (-1, 1),
        (4, 2),
        vectorized=True,
    )
    np.testing.assert_array_equal(vectorized.grid, field.grid)


class _Stripes(Paint):
    """A paint of one's own: two colors, drawn as the built-in gradient of them."""

    __slots__ = ("_rgbas", "_turns")

    @property
    def rgbas(self):
        return self._rgbas

    def __init__(self, turns: float) -> None:
        object.__setattr__(self, "_rgbas", np.array([[1.0, 0, 0, 1], [0, 0, 1, 1]]))
        object.__setattr__(self, "_turns", float(turns))

    def resolve(self, points):
        from manim.renderer.snapshot import RLinearGradient

        return RLinearGradient(np.zeros(3), np.array([self._turns, 0, 0]), self._rgbas)

    def interpolate(self, end, alpha):
        if not isinstance(end, _Stripes):
            return super().interpolate(end, alpha)
        return _Stripes((1 - alpha) * self._turns + alpha * end._turns)


class _Opaque(Paint):
    """A paint of one's own that resolves to nothing a renderer knows."""

    __slots__ = ("_rgbas",)

    @property
    def rgbas(self):
        return self._rgbas

    def __init__(self) -> None:
        object.__setattr__(self, "_rgbas", np.ones((1, 4)))

    def resolve(self, points):
        return ("my", "paint")


def test_paints_resolve_themselves_into_snapshot_paints() -> None:
    from manim.renderer.extract import snapshot
    from manim.renderer.snapshot import RColorField, RLinearGradient, RSolidColor

    square = Square()
    for paint, kind in (
        (SolidColor(RED), RSolidColor),
        (LinearGradient([RED, BLUE], direction=RIGHT), RLinearGradient),
        (ColorField(np.ones((2, 2, 4)), np.eye(3)), RColorField),
        (_Stripes(2), RLinearGradient),
    ):
        square.fill = paint
        assert isinstance(snapshot(square).payload.fill, kind)
    # The gradient's ends: the box of the anchors along its direction.
    square.fill = LinearGradient([RED, BLUE], direction=RIGHT)
    fill = snapshot(square).payload.fill
    np.testing.assert_allclose(fill.start, [-1, 0, 0])
    np.testing.assert_allclose(fill.end, [1, 0, 0])


def test_paints_of_ones_own_interpolate_and_hash_by_their_values() -> None:
    from manim.utils.hashing import get_json

    two, three = _Stripes(2), _Stripes(3)
    # interpolate_paint asks the paint itself; at the ends, the paints themselves.
    assert interpolate_paint(two, three, 0.5)._turns == 2.5
    assert interpolate_paint(two, three, 1) is three
    # Without an interpolate of its own, a paint switches at the end.
    assert interpolate_paint(_Opaque(), two, 0.5)._rgbas.shape == (1, 4)
    assert interpolate_paint(_Opaque(), two, 1) is two
    assert get_json(two) != get_json(three)
    assert get_json(two) == get_json(_Stripes(2))
    with pytest.raises(NotImplementedError, match="resolve"):
        Paint.resolve(two, np.zeros((0, 3)))


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_renderers_raise_for_snapshot_paints_they_do_not_know(renderer: str) -> None:
    from manim import Scene, tempconfig
    from manim.renderer.protocol import CapabilityError

    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 64, "pixel_height": 36}
    ):
        for painted in (
            Square(fill_opacity=1).set_fill(_Opaque()),
            Square().set_stroke(_Opaque(), width=4),
        ):
            scene = Scene()
            scene.add(painted)
            try:
                with pytest.raises(CapabilityError, match="_Opaque|tuple"):
                    scene.get_image()
            finally:
                scene.renderer.close()
        # A paint of one's own that resolves to a built-in snapshot paint is drawn.
        scene = Scene()
        scene.add(Square(fill_opacity=1).set_fill(_Stripes(2)))
        try:
            assert np.asarray(scene.get_image())[..., :3].any()
        finally:
            scene.renderer.close()


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_mesh_samples_the_resolved_custom_paint(renderer: str) -> None:
    from manim import Scene, Surface, UnlitMaterial, tempconfig

    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 192, "pixel_height": 108}
    ):
        scene = Scene()
        try:
            surface = Surface(
                lambda u, v: (u, v, 0),
                u_range=(0, 4),
                v_range=(-1, 1),
                resolution=(16, 4),
                material=UnlitMaterial(),
            )
            surface.set_fill(_Stripes(2)).shift(-2 * RIGHT)
            scene.add(surface)
            pixel = np.asarray(scene.get_image().convert("RGB"))[54, 110]
            np.testing.assert_allclose(pixel, [0, 0, 255], atol=1)
            np.testing.assert_allclose(
                surface.rgbas[:, 2], np.clip((surface.points[:, 0] + 2) / 2, 0, 1)
            )
            with pytest.raises(TypeError, match="_Opaque"):
                surface.set_fill(_Opaque())
        finally:
            scene.renderer.close()


def test_mesh_uses_the_resolved_solid_or_field_instead_of_the_first_stop() -> None:
    class Wrapped(Paint):
        def __init__(self, paint: Paint) -> None:
            object.__setattr__(self, "_paint", paint)

        def resolve(self, points):
            return self._paint.resolve(points)

    points = np.array([[-0.5, 0, 0], [0.5, 0, 0]])
    np.testing.assert_allclose(
        sample_paint(Wrapped(SolidColor("#ff0000", 0.4)), points),
        [[1, 0, 0, 0.4], [1, 0, 0, 0.4]],
    )
    np.testing.assert_allclose(
        sample_paint(Wrapped(_field(0.7)), points),
        [[0.75, 0, 0.25, 0.7], [0.25, 0, 0.75, 0.7]],
    )


class _Radial(Paint):
    """A paint of one's own that changes its opacity and colors itself."""

    __slots__ = ("_center", "_rgbas")

    @property
    def rgbas(self):
        return self._rgbas

    def __init__(self, rgbas, center=(0.0, 0.0, 0.0)):
        object.__setattr__(self, "_rgbas", np.array(rgbas, dtype=float))
        object.__setattr__(self, "_center", tuple(center))

    def resolve(self, points):
        from manim.renderer.snapshot import RSolidColor

        return RSolidColor(self._rgbas[0])

    def with_opacity(self, opacity):
        rgbas = np.array(self._rgbas)
        rgbas[:, 3] = np.atleast_1d(np.asarray(opacity, dtype=float))[0]
        return _Radial(rgbas, self._center)

    def with_colors(self, colors):
        rgbas = np.array(self._rgbas)
        rgbas[:, :3] = ManimColor(colors[0]).to_rgb()
        return _Radial(rgbas, self._center)


def test_paints_of_ones_own_keep_their_kind_when_changed_and_pickled() -> None:
    # Review of #5178: set_opacity, fade, set_fill(opacity=...) and pickling
    # rebuilt every paint as a SolidColor or LinearGradient.
    import pickle

    radial = _Radial([[1.0, 0, 0, 1], [0, 0, 1, 1]], center=(1.0, 2.0, 0.0))
    square = Square().set_fill(radial)
    for change in (
        lambda: square.set_opacity(0.5),
        lambda: square.fade(0.5),
        lambda: square.set_fill(opacity=0.25),
        lambda: square.set_fill(BLUE),
    ):
        change()
        assert isinstance(square.fill, _Radial)
        assert square.fill._center == (1.0, 2.0, 0.0)
    copy = pickle.loads(pickle.dumps(square.fill))
    assert type(copy) is _Radial
    assert copy == square.fill


def test_paints_without_a_way_to_change_say_so() -> None:
    # A paint of one's own that does not implement the changes raises a clear
    # error instead of turning into another paint.
    square = Square().set_fill(_Opaque())
    with pytest.raises(NotImplementedError, match="with_opacity"):
        square.set_opacity(0.5)


def test_paints_compare_and_hash_by_value_as_materials_do() -> None:
    # Review of #5178: paints compared by identity, materials by value.
    from manim.appearance.material import PbrMaterial

    assert SolidColor(RED) == SolidColor(RED)
    assert hash(SolidColor(RED)) == hash(SolidColor(RED))
    assert SolidColor(RED) != SolidColor(RED, 0.5)
    assert LinearGradient([RED, BLUE]) == LinearGradient([RED, BLUE])
    assert LinearGradient([RED, BLUE]) != LinearGradient([RED, BLUE], direction=RIGHT)
    assert SolidColor(RED) != LinearGradient([RED, RED])
    grid = np.ones((2, 2, 4))
    assert ColorField(grid, np.eye(3)) == ColorField(grid, np.eye(3))
    assert ColorField(grid, np.eye(3)) != ColorField(grid * 0.5, np.eye(3))
    assert _Stripes(2) == _Stripes(2) != _Stripes(3)
    assert PbrMaterial() == PbrMaterial()
    assert len({SolidColor(RED), SolidColor(RED), SolidColor(BLUE)}) == 2


def test_paints_with_state_in_a_dict_hash_by_it() -> None:
    # A paint of one's own without __slots__ keeps its state in __dict__; the play
    # cache and equality read it.
    from manim.utils.hashing import _get_json, _Memoizer

    class Dotted(Paint):
        def __init__(self, spacing):
            object.__setattr__(self, "_rgbas", np.ones((1, 4)))
            object.__setattr__(self, "spacing", spacing)

    assert Dotted(1) == Dotted(1) != Dotted(2)
    assert _get_json(Dotted(1), _Memoizer()) != _get_json(Dotted(2), _Memoizer())


def test_get_style_gives_paints_under_their_own_keys() -> None:
    # Review of #5178: get_style put paints under fill_color/stroke_color and
    # dropped the opacities, so the keys no longer meant what they said.
    gradient = LinearGradient([RED, BLUE], opacities=0.5, direction=RIGHT)
    source = Square().set_fill(gradient).set_stroke(GREEN, 3, opacity=0.25)
    style = source.get_style()
    assert style["fill"] == gradient
    assert style["stroke"] == SolidColor(GREEN, 0.25)
    assert "fill_color" not in style
    assert "stroke_color" not in style
    simple = source.get_style(simple=True)
    assert simple["fill_color"].to_hex() == RED.to_hex()
    assert simple["fill_opacity"] == 0.5
    target = Square().set_style(**style)
    assert target.fill == gradient
    assert target.stroke == SolidColor(GREEN, 0.25)
    assert target.stroke_width == 3
    from manim import BackgroundRectangle

    rectangle = BackgroundRectangle(Square(), fill_opacity=0.9)
    rectangle.match_style(Square(fill_opacity=0.4).set_stroke(RED, 5))
    assert rectangle.get_fill_opacity() == pytest.approx(0.4)
    # Only the opacity: the rectangle stays black, without an outline.
    assert rectangle.get_fill_color().to_hex() == "#000000"
    assert rectangle.get_stroke_width() == 0
    rectangle.set_fill(RED).set_stroke(RED, 2).set_style(fill_opacity=0.5)
    assert rectangle.get_fill_color().to_hex() == "#000000"
    assert rectangle.stroke.colors == [ManimColor(BLACK)]
    background = SolidColor(BLUE, 0.7)
    source = Square().set_stroke(GREEN, 3, background=True)
    source.background_stroke = background
    assert Square().set_style(**source.get_style()).background_stroke == background


def test_the_colors_of_a_paint_are_those_of_its_stops() -> None:
    gradient = LinearGradient([RED, GREEN, BLUE])
    assert gradient.colors == [ManimColor(RED), ManimColor(GREEN), ManimColor(BLUE)]
    assert SolidColor(RED, opacity=0.5).colors == [ManimColor(RED)]


def _half_red_field(alpha=0.5):
    grid = np.zeros((3, 3, 4))
    grid[..., 0], grid[..., 3] = 1.0, alpha
    return ColorField(grid, [[-1, 1, 0], [1, 1, 0], [-1, -1, 0]])


def test_equal_paints_keep_their_version_while_animated() -> None:
    start, end = Square(color=RED), Square(color=RED).shift(RIGHT)
    moving = start.copy()
    moving.interpolate_color(start, end, 0.3)
    versions = {name: field_version(moving, name) for name in ("fill", "stroke")}
    for alpha in (0.5, 0.7):
        moving.interpolate_color(start, end, alpha)
        assert {n: field_version(moving, n) for n in versions} == versions


def test_fading_a_path_scales_each_stop_of_each_paint() -> None:
    gradient = LinearGradient([RED, BLUE], [0.0, 0.8], direction=RIGHT)
    square = Square().set_fill(gradient).set_stroke(gradient)
    square.set_stroke(gradient, background=True, width=5)
    square.fade(0)
    assert square.fill == gradient
    square.fade(0.5)
    for paint in (square.fill, square.stroke, square.background_stroke):
        assert paint == gradient.with_opacity([0.0, 0.4])


def test_a_field_fades_by_its_opacity_once() -> None:
    square = Square()
    square.fill = _half_red_field(alpha=0.5)
    assert square.get_fill_opacity() == 1.0
    square.fade(0.5)
    assert square.fill.opacity == 0.5
    assert square.get_fill_opacity() == 0.5


def test_equal_fields_interpolate_their_opacity_whatever_their_storage() -> None:
    field = _half_red_field()
    copy = ColorField(np.array(field.grid), field.corners)
    assert copy == field
    assert copy.grid_id != field.grid_id
    assert copy.same_grid(field)
    assert interpolate_paint(field.with_opacity(0), copy, 0.5).opacity == 0.5


@pytest.mark.parametrize(
    ("move", "direction"),
    [
        (lambda m: m.rotate(PI / 2), (0, 1, 0)),
        (lambda m: m.rotate(PI / 6), (3**0.5 / 2, 0.5, 0)),
        (lambda m: m.apply_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), (0, 1, 0)),
        (lambda m: m.stretch(-1, 0), (-1, 0, 0)),
        (lambda m: m.stretch(3, 0), (1, 0, 0)),
    ],
    ids=["rotate", "diagonal", "apply_matrix", "mirror", "stretch"],
)
def test_gradients_follow_every_linear_move_of_their_path(
    move: Callable[[Square], Square], direction: tuple[float, float, float]
) -> None:
    square = Square()
    square.fill = LinearGradient([RED, BLUE], direction=RIGHT)
    move(square)
    np.testing.assert_allclose(square.fill.direction, direction, atol=1e-9)


def test_a_paint_of_ones_own_without_stops_says_what_to_implement() -> None:
    class Noise(Paint):
        __slots__ = ()

    square = Square()
    square.fill = Noise()
    with pytest.raises(NotImplementedError, match="rgbas"):
        square.get_fill_color()


@pytest.mark.parametrize(
    "color",
    [(1.0, 0.0, 0.0), (255, 0, 0), np.array([1.0, 0.0, 0.0]), 0xFF0000, "#FF0000"],
    ids=["float tuple", "int tuple", "array", "int", "hex"],
)
def test_one_color_given_as_numbers_is_one_color(color: ParsableManimColor) -> None:
    # Review of #5178 (GniLudio): an RGB tuple was taken as a list of colors, one
    # per number (set_fill((255, 0, 0)) came out blue).
    square = Square().set_fill(color, opacity=1)
    assert square.fill == SolidColor("#FF0000", 1.0)
    assert Square().set_stroke(color).stroke.colors == [ManimColor("#FF0000")]


@pytest.mark.parametrize("count", [3, 4])
def test_packed_colors_are_gradient_stops(count: int) -> None:
    colors = [0xFF0000, 0x00FF00, 0x0000FF, 0xFFFFFF][:count]
    expected = LinearGradient(["#FF0000", "#00FF00", "#0000FF", "#FFFFFF"][:count])
    square = Square().set_fill(colors, opacity=1).set_stroke(np.array(colors))
    assert square.fill == expected
    assert square.stroke == expected


def test_byte_values_are_channels_unless_given_as_explicit_stops() -> None:
    colors = [0, 127, 255]
    square = Square().set_fill(colors, opacity=1)
    assert square.fill == SolidColor("#007FFF")
    square.set_fill(LinearGradient(colors))
    assert square.fill.colors == [ManimColor(c) for c in colors]


def test_iterator_stops_reach_the_path_and_its_children() -> None:
    parent = Square().add(Square())
    parent.set_fill(iter([RED]), iter([0.3]))
    parent.set_stroke(iter([BLUE]), opacity=iter([0.7]))
    for path in (parent, parent[0]):
        assert path.get_fill_color() == RED
        assert path.get_fill_opacity() == pytest.approx(0.3)
        assert path.get_stroke_color() == BLUE
        assert path.get_stroke_opacity() == pytest.approx(0.7)
    parent.set_fill(opacity=np.array(0.5))
    assert parent.get_fill_opacity() == pytest.approx(0.5)


def test_an_rgba_tuple_is_one_color_with_its_opacity() -> None:
    square = Square().set_fill((1.0, 0.0, 0.0, 0.5))
    assert square.fill.colors == [ManimColor("#FF0000")]
    assert square.fill.opacity == 0.5


@pytest.mark.parametrize(
    ("color", "alpha"),
    [
        ((1, 0, 0, 0.5), 0.5),
        (np.array([1, 0, 0, 0.5], dtype=np.float32), 0.5),
        ((255, 0, 0, 128), 128 / 255),
        ("#ff000080", 128 / 255),
        (ManimColor("#ff0000", alpha=0.5), 0.5),
    ],
)
def test_embedded_alpha_and_explicit_opacity(
    color: ParsableManimColor, alpha: float
) -> None:
    from manim import MeshMobject

    np.testing.assert_allclose(SolidColor(color).rgbas, [[1, 0, 0, alpha]])
    assert SolidColor(color, 0.1).opacity == 0.1
    assert SolidColor(color).opacity == pytest.approx(alpha)
    np.testing.assert_allclose(LinearGradient([color, BLUE]).opacities, [alpha, 1])
    np.testing.assert_allclose(LinearGradient([color, BLUE], 0.4).opacities, 0.4)
    for shape in (Square(), MeshMobject()):
        shape.set_fill(RED, 0.2).set_fill(color)
        assert shape.get_fill_opacity() == pytest.approx(alpha)
        shape.set_stroke(color, opacity=0.3)
        assert shape.get_stroke_opacity() == pytest.approx(0.3)
        shape.set_fill(BLUE)
        assert shape.get_fill_opacity() == pytest.approx(alpha)


def test_mixed_rgb_and_rgba_stops_update_only_the_supplied_alphas() -> None:
    square = Square().set_fill([RED, BLUE, GREEN], [0.3, 0.4, 0.5])
    square.set_fill([BLUE, (1.0, 0.0, 0.0, 1.0), "#0000ff00"])
    np.testing.assert_allclose(square.fill.opacities, [0.3, 1, 0])


def test_constructor_opacity_overrides_embedded_alpha() -> None:
    from manim import MeshMobject

    rgba = (1.0, 0.0, 0.0, 0.5)
    assert Square(color=rgba).get_fill_opacity() == 0.5
    assert Square(color=(255, 0, 0)).get_fill_opacity() == 0
    shared = Square(color="#ff000080", fill_opacity=0.25, stroke_opacity=0)
    assert shared.get_fill_opacity() == 0.25
    assert shared.get_stroke_opacity() == 0
    assert Square(fill_color=rgba).get_fill_opacity() == 0.5
    assert Square(fill_color=rgba, fill_opacity=0).get_fill_opacity() == 0
    assert Square(stroke_color=rgba, stroke_opacity=1).get_stroke_opacity() == 1
    assert MeshMobject(color=rgba).get_fill_opacity() == 0.5
    assert MeshMobject(color=rgba, fill_opacity=0.25).get_fill_opacity() == 0.25


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_rgba_reaches_rendered_path_and_mesh(renderer: str) -> None:
    from manim import Scene, Surface, UnlitMaterial, tempconfig

    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 192, "pixel_height": 108}
    ):
        scene = Scene()
        try:
            rgba = (1.0, 0.0, 0.0, 0.5)
            path = Square(stroke_width=0).set_fill(rgba).shift(-2 * RIGHT)
            mesh = Surface(
                lambda u, v: [u, v, 0],
                u_range=(1, 3),
                v_range=(-1, 1),
                resolution=1,
                material=UnlitMaterial(),
            ).set_fill(rgba)
            scene.add(path, mesh)
            pixels = np.asarray(scene.get_image().convert("RGB"))
            for column in (69, 123):
                np.testing.assert_allclose(pixels[52, column], [128, 0, 0], atol=1)
        finally:
            scene.renderer.close()


@pytest.mark.parametrize("name", ["fill", "stroke", "background_stroke"])
@pytest.mark.parametrize(
    "make", [list, tuple, np.array, iter], ids=["list", "tuple", "array", "iterator"]
)
def test_constructor_takes_one_opacity_per_stop(
    name: str, make: Callable[[list[float]], Iterable[float]]
) -> None:
    # Regression of #5178: VMobject(stroke_opacity=[0, 1]) raised a ValueError.
    square = Square(**{f"{name}_opacity": make([0, 0.5, 1])})
    np.testing.assert_allclose(getattr(square, name).opacities, [0, 0.5, 1])
    # With a color as well, which is set after the opacities.
    square = Square(**{f"{name}_color": RED, f"{name}_opacity": make([0, 0.5, 1])})
    assert getattr(square, name) == LinearGradient([RED] * 3, [0, 0.5, 1])


def test_constructor_opacities_are_the_ones_of_the_setters() -> None:
    rgba = (1.0, 0.0, 0.0, 0.5)
    square = Square(color=rgba, fill_opacity=[0, 1])
    assert square.fill == LinearGradient(["#FF0000"] * 2, [0, 1])
    assert square.stroke == SolidColor("#FF0000", 0.5)
    square = Square(stroke_color=[RED, BLUE], stroke_opacity=[0, 1])
    assert square.stroke == Square().set_stroke([RED, BLUE], opacity=[0, 1]).stroke
    assert Square(fill_opacity=[0.5]).fill == Square(fill_opacity=0.5).fill


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_traced_path_with_opacity_stops_fades_along_its_direction(
    renderer: str,
) -> None:
    # The DissipatingPathExample in the docstring of TracedPath.
    from manim import Dot, Scene, TracedPath, tempconfig

    with tempconfig(
        {"renderer": renderer, "dry_run": True, "pixel_width": 192, "pixel_height": 108}
    ):
        scene = Scene()
        try:
            dot = Dot(3 * RIGHT)
            path = TracedPath(dot.get_center, stroke_width=20, stroke_opacity=[0, 1])
            path.update(0)
            dot.move_to(3 * LEFT)
            path.update(0)
            scene.add(path)
            pixels = np.asarray(scene.get_image().convert("L")).astype(int)
            # The stops run along UL: transparent on the right, opaque on the left.
            columns = np.array([60, 80, 96, 112, 132])
            x = (columns + 0.5 - 96) / 108 * 8  # the frame is 8 units high
            np.testing.assert_allclose(pixels[54, columns], 255 * (3 - x) / 6, atol=2)
        finally:
            scene.renderer.close()


def test_opacity_and_rgb_updates_keep_intermediate_stops() -> None:
    square = Square().set_fill(LinearGradient([RED, BLUE], direction=RIGHT))
    square.set_fill(opacity=[0, 1, 0])
    expected = (RED.to_rgb() + BLUE.to_rgb()) / 2
    np.testing.assert_allclose(square.fill.rgbas[1, :3], expected)
    square.set_fill([BLUE, RED])
    np.testing.assert_allclose(square.fill.rgbas[1, :3], expected)
    np.testing.assert_allclose(square.fill.opacities, [0, 1, 0])


def test_a_list_of_rgb_tuples_is_a_gradient() -> None:
    square = Square().set_fill([(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)], opacity=1)
    assert square.fill.colors == [ManimColor("#FF0000"), ManimColor("#0000FF")]


def test_a_color_field_function_may_return_an_int() -> None:
    field = ColorField.from_function(lambda p: 0xFF0000, (-1, 1), (-1, 1), (2, 2))
    np.testing.assert_allclose(field.sample(np.zeros((1, 3)))[0], [1, 0, 0, 1])
