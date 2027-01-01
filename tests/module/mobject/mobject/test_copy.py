from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    BraceLabel,
    Circle,
    Dot,
    Mobject,
    Square,
    VGroup,
)
from manim.renderer.extract import placement_of
from manim.renderer.snapshot import FacingCamera

if TYPE_CHECKING:
    from manim._config.utils import ManimConfig
    from manim.typing import Point3D


def test_mobject_copy() -> None:
    """Test that a copy is a deepcopy."""
    orig = Mobject()
    orig.add(*(Mobject() for _ in range(10)))
    copy = orig.copy()

    assert orig is orig
    assert orig is not copy
    assert orig.submobjects is not copy.submobjects
    for i in range(10):
        assert orig.submobjects[i] is not copy.submobjects[i]


def test_bracelabel_copy(tmp_path: Path, config: ManimConfig) -> None:
    """Test that a copy is a deepcopy."""
    # For this test to work, we need to tweak some folders temporarily
    original_text_dir = config["text_dir"]
    original_tex_dir = config["tex_dir"]
    mediadir = Path(tmp_path) / "deepcopy"
    config["text_dir"] = str(mediadir.joinpath("Text"))
    config["tex_dir"] = str(mediadir.joinpath("Tex"))
    for el in ["text_dir", "tex_dir"]:
        Path(config[el]).mkdir(parents=True, exist_ok=True)

    # Before the refactoring of Mobject.copy(), the class BraceLabel was the
    # only one to have a non-trivial definition of copy.  Here we test that it
    # still works after the refactoring.
    orig = BraceLabel(Mobject(), "label")
    copy = orig.copy()

    assert orig is orig
    assert orig is not copy
    assert orig.brace is not copy.brace
    assert orig.label is not copy.label
    assert orig.submobjects is not copy.submobjects
    assert orig.submobjects[0] is orig.brace
    assert copy.submobjects[0] is copy.brace
    assert orig.submobjects[0] is not copy.brace
    assert copy.submobjects[0] is not orig.brace

    # Restore the original folders
    config["text_dir"] = original_text_dir
    config["tex_dir"] = original_tex_dir


def _anchor(mobject: Mobject) -> Point3D:
    """The point ``mobject`` faces the camera from."""
    placement = placement_of(mobject)
    assert isinstance(placement, FacingCamera)
    return placement.center


def test_a_member_copied_alone_faces_the_camera_from_its_own_center() -> None:
    # A copy behaves as the copied object (review of #5173): the member's copy is
    # not in the group, so it follows its own center. The group is not copied.
    group = VGroup(Square(), Circle().shift(3 * RIGHT))
    group.fix_orientation()

    member = group[0].copy().shift(3 * RIGHT)

    assert member.has_fixed_orientation
    np.testing.assert_allclose(_anchor(member), member.get_center())
    member.shift(UP)
    np.testing.assert_allclose(_anchor(member), member.get_center())


def test_a_copied_group_with_a_fixed_orientation_follows_its_copy() -> None:
    group = VGroup(Square(), Circle().shift(3 * RIGHT))
    group.fix_orientation()

    copied = group.copy().shift(2 * UP)

    for mob in copied.get_family():
        np.testing.assert_allclose(_anchor(mob), copied.get_center())
    # Moving one member moves the copied group's center, which all follow.
    copied[1].shift(2 * RIGHT)
    for mob in copied.get_family():
        np.testing.assert_allclose(_anchor(mob), copied.get_center())
    np.testing.assert_allclose(_anchor(group[0]), group.get_center())


def test_a_static_or_given_center_is_kept_when_copied() -> None:
    anchor = Dot().shift(LEFT)
    label = Square().fix_orientation(center_func=anchor.get_center)
    still = Square().shift(UP).fix_orientation(use_static_center_func=True)

    np.testing.assert_allclose(_anchor(label.copy().shift(RIGHT)), LEFT)
    np.testing.assert_allclose(_anchor(still.copy().shift(RIGHT)), UP)
    anchor.shift(DOWN)
    np.testing.assert_allclose(_anchor(label.copy()), LEFT + DOWN)


def test_changing_a_color_in_place_does_not_change_a_copy() -> None:
    # HSV colors have setters: copies do not share colors (review of #5173).
    from manim.utils.color import HSV

    mob = Mobject()
    mob.color = HSV((0.1, 1, 1))
    copied = mob.copy()
    assert copied.color is not mob.color
    mob.color.hue = 0.6
    assert copied.color.to_hex() == HSV((0.1, 1, 1)).to_hex()
