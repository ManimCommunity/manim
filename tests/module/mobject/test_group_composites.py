"""Composite mobjects keep their own behavior and expose groups of their parts."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    LEFT,
    RED,
    RIGHT,
    UP,
    Axes,
    Circle,
    Cross,
    Cube,
    Dot3D,
    Graph,
    Group,
    Label,
    Line,
    ManimBanner,
    MobjectMatrix,
    MobjectTable,
    NumberLine,
    NumberPlane,
    Paragraph,
    PolarPlane,
    Square,
    Table,
    Tetrahedron,
    VectorField,
    VMobject,
)
from manim.mobject.text.text_mobject import remove_invisible_chars


@pytest.mark.parametrize(
    "cls", [Axes, Cross, Graph, Label, ManimBanner, Paragraph, Table, VectorField]
)
def test_vector_composites_are_not_groups(cls: type[VMobject]) -> None:
    assert issubclass(cls, VMobject)
    assert not issubclass(cls, Group)


def test_cross_keeps_both_lines_and_their_style() -> None:
    cross = Cross(stroke_color=BLUE, stroke_width=3)
    assert len(cross.submobjects) == 2
    for line in cross.submobjects:
        assert isinstance(line, Line)
        assert line.get_stroke_color() == BLUE
        assert line.get_stroke_width() == 3


def test_graph_with_mesh_vertices_keeps_its_edge_updater() -> None:
    graph = Graph([1, 2], [(1, 2)], layout={1: LEFT, 2: RIGHT}, vertex_type=Dot3D)
    graph[1].shift(UP)
    graph.update()
    edge = graph.edges[1, 2]
    np.testing.assert_allclose(edge.get_start(), graph[1].get_center(), atol=1e-8)
    removed = graph.remove_vertices(1)
    assert isinstance(removed, Group)
    assert edge in removed
    assert any(isinstance(m, Dot3D) for m in removed)


def test_axes_accept_a_group_as_a_label_and_plot_a_real_path() -> None:
    axes = Axes()
    label = Group(Square(), Circle())
    assert axes.get_x_axis_label(label) is label
    plot = axes.plot_line_graph([0, 1, 2], [1, 0, 1], line_color=BLUE)
    path = plot["line_graph"]
    assert isinstance(path, VMobject)
    assert path.get_num_curves() == 2
    assert path.get_stroke_color() == BLUE
    assert isinstance(plot["vertex_dots"], Group)
    assert len(plot["vertex_dots"]) == 3


@pytest.mark.parametrize("plane_type", [NumberPlane, PolarPlane])
def test_prepare_for_nonlinear_transform_only_subdivides_paths(
    plane_type: type[NumberPlane] | type[PolarPlane],
) -> None:
    plane = plane_type()
    vertex = Dot3D()
    line = Line()
    plane.add(Group(vertex, line))
    points = vertex.points.copy()
    plane.prepare_for_nonlinear_transform(8)
    np.testing.assert_array_equal(vertex.points, points)
    assert line.get_num_curves() == 8


def test_number_line_labels_follow_the_tick_range_by_default() -> None:
    line = NumberLine(x_range=[-1, 1, 1], numbers_to_exclude=[0])
    labels = line.get_labels()
    assert isinstance(labels, Group)
    assert [label.get_value() for label in labels] == [-1, 1]
    assert line.get_number_mobjects(0)[0].get_value() == 0


def test_groups_are_single_table_and_matrix_entries() -> None:
    entry = Group(Square(), Circle())
    label = Group(Circle())
    table = MobjectTable([[entry]], row_labels=[label])
    assert table.get_entry((1, 1)) is label
    assert table.get_entry_without_labels((1, 1)) is entry
    assert table.get_rows()[0][1] is entry
    matrix = MobjectMatrix([[entry]])
    assert matrix.get_columns()[0][0] is entry


def test_paragraph_exposes_groups_of_characters() -> None:
    paragraph = Paragraph("a b", "c", disable_ligatures=True)
    assert isinstance(paragraph.chars, Group)
    assert all(isinstance(line, Group) for line in paragraph.submobjects)
    visible = remove_invisible_chars(paragraph.chars)
    assert [len(line) for line in visible] == [2, 1]
    assert visible[0][0] is paragraph.chars[0][0]


@pytest.mark.parametrize("solid_type", [Cube, Tetrahedron])
def test_solids_restore_their_parts_without_a_group_base(
    solid_type: type[Cube] | type[Tetrahedron],
) -> None:
    solid = solid_type()
    assert not isinstance(solid, (Group, VMobject))
    solid.set_fill(BLUE)
    points = solid.get_all_points().copy()
    solid.save_state().shift(UP).set_fill(RED).restore()
    np.testing.assert_allclose(solid.get_all_points(), points, atol=1e-8)
    faces = solid.faces if isinstance(solid, Tetrahedron) else solid.submobjects
    assert all(face.get_fill_color() == BLUE for face in faces)
