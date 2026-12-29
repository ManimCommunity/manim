"""Plugin-style group subclasses with named parts and animation overrides."""

from __future__ import annotations

import numpy as np

from manim import (
    RED,
    Create,
    Dot,
    FadeIn,
    Group,
    ImageMobject,
    Square,
    VGroup,
    Write,
    override_animate,
    override_animation,
)


def test_group_create_override_precedes_drawability_check() -> None:
    class Picture(VGroup):
        @override_animation(Create)
        def reveal(self) -> FadeIn:
            return FadeIn(self)

    picture = Picture(ImageMobject(np.zeros((2, 2, 3), dtype=np.uint8)))
    animation = Create(picture)
    assert isinstance(animation, FadeIn)
    assert animation.mobject is picture


def test_animated_append_keeps_named_parts_and_nested_members_together() -> None:
    class Row(VGroup):
        def __init__(self) -> None:
            super().__init__()
            self.cells: list[Group] = []

        def append_cell(self) -> None:
            cell = VGroup(Square(), Dot())
            self.cells.append(cell)
            self += cell

        @override_animate(append_cell)
        def write_cell(self, anim_args: dict) -> Write:
            self.append_cell()
            return Write(self.cells[-1], **anim_args)

    row = Row()
    animation = row.animate.append_cell().build()
    assert isinstance(animation, Write)
    assert animation.mobject is row[0] is row.cells[0]
    duplicate = row.copy()
    assert duplicate[0] is duplicate.cells[0]
    assert duplicate[0] is not row[0]


def test_group_color_assignment_does_not_reenter_override():
    class Grid(VGroup):
        def set_color(self, color):
            self.color = color
            return self

    grid = Grid(Square(), Square())
    grid.set_color(RED)
    assert all(cell.get_color() == RED for cell in grid)


def test_parent_visits_members_not_a_nested_groups_aggregate_override():
    class Picture(Group):
        def set_opacity(self, opacity):
            return self[0].set_opacity(opacity / 2)

    image = ImageMobject(np.full((2, 2, 4), 255, dtype=np.uint8))
    picture = Picture(image)
    picture.set_opacity(1)
    assert image.pixel_array[0, 0, 3] == 127
    Group(picture).set_opacity(1)
    assert image.pixel_array[0, 0, 3] == 255
