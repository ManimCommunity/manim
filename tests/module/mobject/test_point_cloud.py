from __future__ import annotations

import numpy as np

from manim import (
    BLUE_E,
    RED,
    Camera,
    FadeIn,
    FadeOut,
    PGroup,
    PointCloudDot,
)
from manim.renderer.cairo import CairoRenderer
from manim.renderer.frame import FrameBuilder


def test_pmobject_set_opacity_and_fade():
    dot1 = PointCloudDot(color=RED, density=4)
    dot2 = PointCloudDot(color=RED, density=4)
    group = PGroup(dot1, dot2)

    group.set_opacity(0.4)
    assert np.allclose(dot1.rgbas[:, 3], 0.4)
    assert np.allclose(dot2.rgbas[:, 3], 0.4)

    group.fade(0.5)
    assert np.allclose(dot1.rgbas[:, 3], 0.2)
    assert np.allclose(dot2.rgbas[:, 3], 0.2)

    parent = PointCloudDot(color=RED, density=4)
    child = PointCloudDot(color=RED, density=4)
    parent.add(child)
    parent.set_opacity(0.3, family=False)
    assert np.allclose(parent.rgbas[:, 3], 0.3)
    assert np.allclose(child.rgbas[:, 3], 1.0)

    parent.fade(0.5, family=False)
    assert np.allclose(parent.rgbas[:, 3], 0.15)
    assert np.allclose(child.rgbas[:, 3], 1.0)


def test_pmobject_fade_to_respects_family():
    parent = PointCloudDot(color=RED, density=4)
    child = PointCloudDot(color=RED, density=4)
    parent.add(child)
    initial_child = child.rgbas.copy()

    parent.fade_to(BLUE_E, 1.0, family=False)
    assert not np.allclose(parent.rgbas, initial_child)
    assert np.allclose(child.rgbas, initial_child)


def test_point_cloud_fade_in_and_out_alpha():
    dot = PointCloudDot(color=RED, density=4)
    fade_in = FadeIn(dot)
    fade_in.begin()
    assert np.allclose(fade_in.starting_mobject.rgbas[:, 3], 0.0)
    fade_in.interpolate(0.5)
    assert np.allclose(dot.rgbas[:, 3], 0.5)
    fade_in.interpolate(1.0)
    assert np.allclose(dot.rgbas[:, 3], 1.0)

    fade_out = FadeOut(dot)
    fade_out.begin()
    assert np.allclose(fade_out.target_mobject.rgbas[:, 3], 0.0)
    fade_out.interpolate(0.5)
    assert np.allclose(dot.rgbas[:, 3], 0.5)
    fade_out.interpolate(1.0)
    assert np.allclose(dot.rgbas[:, 3], 0.0)


def test_cairo_point_cloud_alpha_compositing():
    camera = Camera(background_color=BLUE_E)
    frames = FrameBuilder(80, 80)
    dot = PointCloudDot(color=RED, stroke_width=5, density=5)
    dot.set_opacity(0.0)

    with CairoRenderer() as renderer:
        nodes, frame_config = frames.build(camera, [dot])
        frame_transparent = renderer.render(nodes, frame_config).pixels().copy()
        bg = frame_transparent[0, 0]
        assert np.array_equal(
            frame_transparent, np.broadcast_to(bg, frame_transparent.shape)
        )

        dot.set_opacity(0.5)
        nodes, frame_config = frames.build(camera, [dot])
        frame_half = renderer.render(nodes, frame_config).pixels()
        changed = frame_half[(frame_half != bg).any(axis=-1)]
        assert len(changed) > 0
        assert np.all(changed[:, 3] == 255)
        assert np.all(changed[:, 0] > bg[0])
