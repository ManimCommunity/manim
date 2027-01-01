from __future__ import annotations

import pytest

from manim import BLUE, GREEN, RED, WHITE
from manim.mobject.text.text_mobject import MarkupText, Text


def test_font_size():
    """Test that Text and MarkupText return the
    correct font_size value after being scaled.
    """
    text_string = Text("0").scale(0.3)
    markuptext_string = MarkupText("0").scale(0.3)

    assert round(text_string.font_size, 5) == 14.4
    assert round(markuptext_string.font_size, 5) == 14.4


def test_font_warnings(manim_caplog):
    def warning_logged(font: str, **kwargs) -> bool:
        manim_caplog.clear()
        Text("hi!", font=font, **kwargs)
        return any(
            record.levelname == "WARNING" and record.getMessage().startswith("Font ")
            for record in manim_caplog.records
        )

    # check for normal fonts (no warning)
    assert not warning_logged("System-ui", warn_missing_font=True)
    # should be converted to sans before checking
    assert not warning_logged("Sans-serif", warn_missing_font=True)

    # check random string (should be warning)
    assert warning_logged("Manim!" * 3, warn_missing_font=True)


def test_gen_chars_raises_clear_error_on_glyph_mismatch():
    """``_gen_chars`` should raise a clear, actionable error instead of an
    opaque ``IndexError`` when a font renders fewer glyphs than there are
    non-space characters. This happens when a font implements some of its
    ligatures (e.g. programming ligatures like ``<=``) through an OpenType
    feature that ``disable_ligatures`` doesn't disable, such as ``calt``
    (see issue #3237). This test simulates that mismatch directly, without
    depending on any particular font being installed.
    """
    text = Text("ab", disable_ligatures=True)
    # Simulate a font that merged "ab" into a single ligature glyph.
    text.submobjects = text.submobjects[:1]
    with pytest.raises(ValueError, match="glyph"):
        text._gen_chars()


def test_gen_chars_handles_spaces_with_disable_ligatures():
    """``_gen_chars`` must not raise for ordinary text containing spaces when
    ``disable_ligatures=True``. Spaces are rendered as their own glyph, so the
    number of submobjects legitimately exceeds the number of non-space
    characters; this should not be mistaken for a glyph/char mismatch.
    """
    text = Text("fl ligature", disable_ligatures=True)
    chars = text._gen_chars()
    # One entry per character of the (whitespace-stripped) indexing text.
    assert len(chars) == len(text.text)


def test_text_color_attribute_applied():
    """``Text``/``MarkupText`` should apply the ``color`` argument to the mobject itself.

    Regression test for #4817: the color was baked into the SVG glyphs but not
    propagated to the :class:`~.SVGMobject`, so ``get_color()`` reported black
    regardless of the ``color`` argument.
    """
    assert Text("test", color=WHITE).get_color() == WHITE
    assert Text("test", color=RED).get_color() == RED
    assert MarkupText("test", color=RED).get_color() == RED
    # the default color is white
    assert Text("test").get_color() == WHITE


def test_text_color_does_not_break_t2c():
    """Per-character colors from ``t2c`` should still override the default color."""
    text = Text("ab", t2c={"a": RED})
    assert text.get_color() == WHITE
    assert [c.get_color() for c in text.chars] == [RED, WHITE]


def test_rtl_text_renders_with_gradient_t2g_and_t2c():
    """RTL ``Text`` should render glyphs rather than clipping or emptying with styles."""
    # Font fallback on minimal runners (e.g. Windows without Hebrew/Arabic fonts)
    # may split missing glyphs into multi-subpath tofu boxes, so compare styled
    # glyph counts against the unstyled baseline instead of hardcoding path counts.
    plain_short = Text("שלום")
    assert len(plain_short) >= 4

    hebrew_baseline = len(Text("שלום עולם"))
    assert hebrew_baseline >= 8

    hebrew_grad = Text("שלום עולם", gradient=(RED, BLUE, GREEN))
    assert len(hebrew_grad) == hebrew_baseline
    assert len({char.get_color().to_hex() for char in hebrew_grad}) > 1

    hebrew_t2g = Text("שלום עולם", t2g={"עולם": (RED, BLUE)})
    assert len(hebrew_t2g) == hebrew_baseline
    assert len({char.get_color().to_hex() for char in hebrew_t2g}) > 1

    hebrew_t2c = Text("שלום עולם", t2c={"שלום": RED})
    assert len(hebrew_t2c) == hebrew_baseline
    assert {char.get_color() for char in hebrew_t2c} == {RED, WHITE}
    red_x = [char.get_center()[0] for char in hebrew_t2c if char.get_color() == RED]
    white_x = [char.get_center()[0] for char in hebrew_t2c if char.get_color() == WHITE]
    assert sum(red_x) / len(red_x) > sum(white_x) / len(white_x)
    if hebrew_baseline == 8:
        assert min(red_x) > max(white_x)

    arabic_baseline = len(Text("مرحبا بالعالم"))
    arabic_grad = Text("مرحبا بالعالم", gradient=(RED, BLUE))
    assert len(arabic_grad) == arabic_baseline >= 12


def test_rtl_multiline_text_with_special_xml_chars():
    """RTL Pango markup serialization should escape XML chars and keep newlines."""
    baseline = len(Text("שלום & <עולם>\nבוקר"))
    text = Text("שלום & <עולם>\nבוקר", t2c={"שלום": RED})
    assert len(text) == baseline >= 15
    assert {char.get_color() for char in text} == {RED, WHITE}
