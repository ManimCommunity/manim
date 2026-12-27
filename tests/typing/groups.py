"""Static regression cases for Pyright and mypy (with --warn-unused-ignores)."""

# pyright: reportUnnecessaryTypeIgnoreComment=true

from typing import assert_type

from manim import (
    UP,
    Axes,
    Circle,
    Group,
    Mobject,
    NumberLine,
    Square,
    VDict,
    VGroup,
    VMobject,
)


class Row(VMobject[Square]):
    pass


def append_circle(group: Group) -> None:
    group.add(Circle())


def check_members(row: Row, axes: Axes) -> None:
    group = Group(Square())
    group.add(Circle())
    assert_type(group, Group[Mobject])
    assert_type(axes.get_axes()[0], NumberLine)
    assert_type(row.submobjects, list[Square])
    assert_type(row[0], Row | Square)
    assert_type(next(iter(row)), Row | Square)

    squares = VGroup[Square](Square())
    assert_type(Group[Square]().add(Square()), Group[Square])
    assert_type(squares[1:], Group[Square])
    assert_type(squares.copy().shift(UP)[0], Square)
    assert_type(squares.submobjects, list[Square])
    grid = Group[Group[Square]](squares)
    assert_type(grid[0][0], Square)
    other = Group[Square]()
    squares.add(*other)
    squares.add([Square()], (Square() for _ in range(2)))
    squares.add(other)  # type: ignore[arg-type]
    squares.add(Circle())  # type: ignore[arg-type]
    squares.insert(0, Circle())  # type: ignore[arg-type]
    squares.add_to_back(Circle())  # type: ignore[arg-type]
    squares[0] = Circle()  # type: ignore[assignment]
    append_circle(squares)  # type: ignore[arg-type]
    squares.get_anchors()  # type: ignore[attr-defined]
    squares += Circle()  # type: ignore[arg-type]


def check_vdict() -> None:
    shapes = VDict({"s": Square()})
    assert_type(shapes["s"], Mobject)
    circles = {1: Circle()}
    shapes.add(circles)
    assert_type(shapes[1], Mobject)
    shapes.add([("m", Mobject())])
    assert_type(next(iter(shapes.get_all_submobjects())), Mobject)
