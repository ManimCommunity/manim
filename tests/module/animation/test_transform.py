from __future__ import annotations

import numpy as np

from manim import (
    Circle,
    CyclicReplace,
    Group,
    ReplacementTransform,
    Scene,
    Sphere,
    Square,
    TransformMatchingShapes,
    VGroup,
)


def test_no_duplicate_references():
    scene = Scene()
    c = Circle()
    sq = Square()
    scene.add(c, sq)

    scene.play(ReplacementTransform(c, sq))
    assert len(scene.mobjects) == 1
    assert scene.mobjects[0] is sq


def test_duplicate_references_in_group():
    scene = Scene()
    c = Circle()
    sq = Square()
    vg = VGroup(c, sq)
    scene.add(vg)

    scene.play(ReplacementTransform(c, sq))
    submobs = vg.submobjects
    assert len(submobs) == 1
    assert submobs[0] is sq


def test_cyclic_replace_moves_members_of_one_mixed_group() -> None:
    square, sphere = Square(), Sphere(resolution=(8, 4))
    group = Group(square, sphere).arrange()
    left, right = square.get_center(), sphere.get_center()
    anim = CyclicReplace(group)
    anim.begin()
    anim.finish()
    np.testing.assert_allclose(square.get_center(), right, atol=1e-8)
    np.testing.assert_allclose(sphere.get_center(), left, atol=1e-8)


def test_transform_matching_shapes_accepts_meshes_as_parts() -> None:
    source = Group(Square(), Sphere(resolution=(8, 4)))
    target = source.copy().arrange()
    anim = TransformMatchingShapes(source, target)
    anim.begin()
    anim.interpolate(0.5)
    anim.finish()
