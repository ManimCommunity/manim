from __future__ import annotations

import numpy as np
import pytest

from manim import BLUE, DEGREES, RED, Cube, Prism, ThreeDScene, VGroup, tempconfig


@pytest.mark.parametrize("solid", [Cube, Prism])
@pytest.mark.parametrize(("phi", "near_color"), [(0, RED), (180, BLUE)])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_opaque_solids_occlude_by_depth(
    using_opengl_renderer, solid, phi, near_color, reverse, grouped
):
    # Sample face interiors, away from antialiased edges and coplanar faces.
    with tempconfig({"pixel_width": 160, "pixel_height": 120, "dry_run": True}):
        scene = ThreeDScene()
        scene.set_camera_orientation(phi=phi * DEGREES, theta=0)
        solids = [
            solid(fill_color=RED, fill_opacity=1, stroke_width=0),
            solid(fill_color=BLUE, fill_opacity=1, stroke_width=0).shift([0, 0, -4]),
        ]
        if reverse:
            solids.reverse()
        if grouped:
            scene.add(VGroup(*solids))
        else:
            scene.add(*solids)
        scene.renderer.update_frame(scene)
        frame = scene.renderer.get_frame()
        center = frame[58:62, 78:82, :3].astype(float)
        expected = np.array(near_color.to_rgb()) * 255
        # Flat face interiors retain the hue even if lighting changes brightness.
        actual = center.mean(axis=(0, 1))
        np.testing.assert_allclose(
            actual / actual.max(), expected / expected.max(), atol=0.04
        )


@pytest.mark.parametrize("solid", [Cube, Prism])
@pytest.mark.parametrize("opacity", [0, 0.5, 0.75])
def test_translucent_solids_keep_depth_disabled(using_opengl_renderer, solid, opacity):
    assert not solid(fill_opacity=opacity).depth_test


@pytest.mark.parametrize("solid", [Cube, Prism])
@pytest.mark.parametrize("enabled", [False, True])
def test_solid_explicit_depth_setting(using_opengl_renderer, solid, enabled):
    obj = solid(fill_opacity=1, depth_test=enabled)
    assert all(member.depth_test == enabled for member in obj.get_family())


@pytest.mark.parametrize("solid", [Cube, Prism])
def test_translucent_strokes_keep_depth_disabled(using_opengl_renderer, solid):
    assert not solid(fill_opacity=1, stroke_width=2, stroke_opacity=0.5).depth_test


@pytest.mark.parametrize("solid", [Cube, Prism])
def test_cairo_solid_initialization(config, solid):
    with tempconfig({"renderer": "cairo"}):
        obj = solid(fill_opacity=1)
        assert len(obj) == 6
