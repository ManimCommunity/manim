import logging
from pathlib import Path

import numpy as np
import pytest

from manim import (
    BarChart,
    Circle,
    FadeIn,
    Group,
    MarkupText,
    Mobject,
    Scene,
    Surface,
    Text,
    ThreeDAxes,
)
from manim.utils.deprecation import deprecated, deprecated_params


def test_duplicate_submobject_warning_includes_stack_trace(manim_caplog):
    m = Mobject()
    c = Mobject()
    m.add(c, c)

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "more than once" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_surface_colorscale_none_warning_includes_stack_trace(manim_caplog):
    surface = Surface(lambda u, v: np.array([u, v, 0]), resolution=(1, 1))
    surface.set_fill_by_value(ThreeDAxes(), colorscale=None)

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "colorscale" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_barchart_string_bar_colors_warning_includes_stack_trace(manim_caplog):
    with pytest.raises(ValueError):
        BarChart(
            [1, 2],
            bar_colors="red",
            y_axis_config={"include_numbers": False},
        )

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "bar_colors" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_text_missing_font_warning_includes_stack_trace(manim_caplog):
    Text("hi", font="NonExistentFontXYZ")

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "NonExistentFontXYZ" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_markuptext_missing_font_warning_includes_stack_trace(manim_caplog):
    MarkupText("hi", font="NonExistentFontXYZ")

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "NonExistentFontXYZ" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_markuptext_deprecated_color_tag_warning_includes_stack_trace(manim_caplog):
    MarkupText('<color col="red">hi</color>')

    assert len(manim_caplog.records) == 1
    record = manim_caplog.records[0]
    assert "<color>" in record.message
    assert record.stack_info is not None
    assert record.filename == Path(__file__).name


def test_scene_replace_self_warning_includes_stack_trace(manim_caplog):
    scene = Scene()
    mob = Mobject()
    scene.add(mob)
    scene.replace(mob, mob)

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "replace" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name


def test_scene_replace_nested_self_warning_includes_stack_trace(manim_caplog):
    scene = Scene()
    child = Mobject()
    group = Group(Group(child))
    scene.add(group)
    scene.replace(child, child)

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "replace" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name


def test_scene_wait_short_duration_warning_includes_stack_trace(manim_caplog, dry_run):
    scene = Scene()
    scene.wait(0.001)

    warnings = [
        r
        for r in manim_caplog.records
        if r.levelno == logging.WARNING and "too short" in r.message
    ]
    assert len(warnings) >= 1
    for record in warnings:
        assert record.stack_info is not None
        assert record.filename == Path(__file__).name


def test_scene_play_short_run_time_warning_includes_stack_trace(manim_caplog, dry_run):
    scene = Scene()
    scene.play(FadeIn(Circle()), run_time=0.001)

    warnings = [
        r
        for r in manim_caplog.records
        if r.levelno == logging.WARNING and "too short" in r.message
    ]
    assert len(warnings) >= 1
    for record in warnings:
        assert record.stack_info is not None
        assert record.filename == Path(__file__).name


def test_scene_embed_without_live_preview_warning_includes_stack_trace(manim_caplog):
    scene = Scene()
    scene.embed()

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "embed()" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name


def test_deprecated_function_warning_includes_stack_trace(manim_caplog):
    @deprecated
    def old_func():
        return 42

    assert old_func() == 42

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "old_func" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name


def test_deprecated_class_warning_includes_stack_trace(manim_caplog):
    @deprecated
    class OldClass:
        pass

    OldClass()

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "OldClass" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name


def test_deprecated_params_warning_includes_stack_trace(manim_caplog):
    @deprecated_params(params="old_param")
    def func(new_param=1, **kwargs):
        return new_param

    func(old_param=2)

    warnings = [r for r in manim_caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "old_param" in warnings[0].message
    assert warnings[0].stack_info is not None
    assert warnings[0].filename == Path(__file__).name
