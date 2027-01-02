"""Animate adding and removing the vertices and edges of a graph.

.. manim:: GraphModule
    :hide_source:

    class GraphModule(Scene):
        def construct(self):
            graph = Graph(
                [1, 2, 3],
                [(1, 2), (2, 3)],
                layout={1: 3 * LEFT, 2: UP, 3: 3 * RIGHT},
            )
            self.add(graph)
            self.play(AddVertices(graph, 4, positions={4: 2 * DOWN}, scene=self))
            self.play(AddEdges(graph, (1, 4), (3, 4)))
            self.play(RemoveEdges(graph, (1, 2), scene=self))
            self.play(RemoveVertices(graph, 2, scene=self))
            self.wait()

"""

from __future__ import annotations

__all__ = ["AddVertices", "RemoveVertices", "AddEdges", "RemoveEdges"]

from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Any

from manim.animation.animation import Animation
from manim.animation.composition import AnimationGroup
from manim.animation.creation import Create, Uncreate
from manim.mobject.geometry.arc import Dot
from manim.mobject.geometry.line import Line
from manim.mobject.mobject import Mobject
from manim.utils.color.manim_colors import BLACK

if TYPE_CHECKING:
    from manim.mobject.graph import GenericGraph
    from manim.scene.scene import Scene
    from manim.typing import Point3DLike
    from manim.utils.color import ParsableManimColor


class AddVertices(AnimationGroup):
    """Add vertices to a graph and animate their creation.

    The vertices become part of the graph when the animation ends.

    Parameters
    ----------
    graph
        The :class:`~.Graph` or :class:`~.DiGraph` to add the vertices to.
    vertices
        Hashable identifiers of the new vertices.
    animation
        The animation played for each new vertex.
    positions, labels, label_fill_color, vertex_type, vertex_config, vertex_mobjects
        How the vertices are created, see :meth:`.GenericGraph.add_vertices`.
    scene
        The scene that contains the graph, usually ``self``. The new vertices are shown in
        it until they become part of the graph.
    kwargs
        Additional arguments to be passed to the ``animation`` of each vertex.

    Examples
    --------
    .. manim:: AddVerticesExample

        class AddVerticesExample(Scene):
            def construct(self):
                graph = Graph([1, 2], [(1, 2)], layout={1: 2 * LEFT, 2: 2 * RIGHT})
                self.add(graph)
                self.play(AddVertices(graph, 3, positions={3: UP}, scene=self))
                self.play(
                    AddVertices(
                        graph,
                        4,
                        positions={4: DOWN},
                        labels=True,
                        animation=GrowFromCenter,
                        run_time=2,
                        scene=self,
                    )
                )

    See Also
    --------
    :meth:`.GenericGraph.add_vertices`
    """

    def __init__(
        self,
        graph: GenericGraph,
        *vertices: Hashable,
        animation: Callable[..., Animation] = Create,
        positions: dict[Hashable, Point3DLike] | None = None,
        labels: bool | dict[Hashable, bool | Mobject] = False,
        label_fill_color: ParsableManimColor = BLACK,
        vertex_type: type[Mobject] = Dot,
        vertex_config: dict[Any, Any] | None = None,
        vertex_mobjects: dict[Hashable, Mobject] | None = None,
        scene: Scene,
        **kwargs: Any,
    ) -> None:
        self.scene = scene
        self.graph = graph
        self.created_vertices = graph._create_vertices(
            *vertices,
            positions=positions,
            labels=labels,
            label_fill_color=label_fill_color,
            vertex_type=vertex_type,
            vertex_config=vertex_config,
            vertex_mobjects=vertex_mobjects,
        )
        super().__init__(
            *(animation(vertex[-1], **kwargs) for vertex in self.created_vertices)
        )

    def begin(self) -> None:
        super().begin()
        self.scene.add(*(vertex[-1] for vertex in self.created_vertices))

    def finish(self) -> None:
        super().finish()
        for vertex in self.created_vertices:
            self.scene.remove(vertex[-1])
            self.graph._add_created_vertex(*vertex)


class RemoveVertices(AnimationGroup):
    """Remove vertices and their incident edges from a graph and animate their removal.

    The vertices stop being part of the graph as soon as this animation starts.

    Parameters
    ----------
    graph
        The :class:`~.Graph` or :class:`~.DiGraph` to remove the vertices from.
    vertices
        Identifiers of the vertices to remove.
    animation
        The animation played for each removed vertex and edge.
    scene
        The scene that contains the graph, usually ``self``. The removed mobjects are shown
        in it while they disappear.
    kwargs
        Additional arguments to be passed to the ``animation`` of each vertex and edge.

    Examples
    --------
    .. manim:: RemoveVerticesExample

        class RemoveVerticesExample(Scene):
            def construct(self):
                graph = Graph([1, 2, 3], [(1, 2), (2, 3), (3, 1)], layout="circular")
                self.add(graph)
                self.play(RemoveVertices(graph, 1, scene=self))
                self.play(RemoveVertices(graph, 2, animation=FadeOut, shift=DOWN, scene=self))

    See Also
    --------
    :meth:`.GenericGraph.remove_vertices`
    """

    def __init__(
        self,
        graph: GenericGraph,
        *vertices: Hashable,
        animation: Callable[..., Animation] = Uncreate,
        scene: Scene,
        **kwargs: Any,
    ) -> None:
        self.scene = scene
        self.graph = graph
        self.removed_vertices = vertices
        removed_mobjects = []
        for vertex in vertices:
            for edge in map(graph._get_edge, graph._incident_edges(vertex)):
                # An edge between two of the vertices is removed only once.
                if edge not in removed_mobjects:
                    removed_mobjects.append(edge)
            removed_mobjects.append(graph.vertices[vertex])
        self.removed_mobjects = graph.get_group_class()(*removed_mobjects)
        super().__init__(
            *(animation(mobject, **kwargs) for mobject in self.removed_mobjects)
        )

    def begin(self) -> None:
        self.graph.remove_vertices(*self.removed_vertices)
        super().begin()
        # They are not part of the graph anymore.
        self.scene.add(*self.removed_mobjects)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(*self.removed_mobjects)


class AddEdges(AnimationGroup):
    """Add edges to a graph and animate their creation.

    The edges become part of the graph as soon as this animation starts.

    Parameters
    ----------
    graph
        The :class:`~.Graph` or :class:`~.DiGraph` to add the edges to.
    edges
        The new edges, as tuples of vertex identifiers. Vertices that are not part of the
        graph yet are created as well.
    animation
        The animation played for each new edge and vertex.
    edge_type, edge_config
        How the edges are created, see :meth:`.GenericGraph.add_edges`.
    vertex_options
        Keyword arguments for :meth:`.GenericGraph.add_vertices`, which creates the
        vertices that are not part of the graph yet.
    kwargs
        Additional arguments to be passed to the ``animation`` of each edge and vertex.

    Examples
    --------
    .. manim:: AddEdgesExample

        class AddEdgesExample(Scene):
            def construct(self):
                graph = Graph(
                    [1, 2, 3], [(1, 2)], layout={1: 2 * LEFT, 2: UP, 3: 2 * RIGHT}
                )
                self.add(graph)
                self.play(AddEdges(graph, (2, 3), edge_config={"color": RED}))
                self.play(
                    AddEdges(
                        graph,
                        (1, 4),
                        (3, 4),
                        vertex_options={"positions": {4: DOWN}},
                        run_time=2,
                    )
                )

    See Also
    --------
    :meth:`.GenericGraph.add_edges`
    """

    def __init__(
        self,
        graph: GenericGraph,
        *edges: tuple[Hashable, Hashable],
        animation: Callable[..., Animation] = Create,
        edge_type: type[Mobject] = Line,
        edge_config: dict[Any, Any] | None = None,
        vertex_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.graph = graph
        self.created_vertices, self.created_edges = graph._create_edges(
            *edges,
            edge_type=edge_type,
            edge_config=edge_config,
            **(vertex_options or {}),
        )
        super().__init__(
            *(
                animation(created[-1], **kwargs)
                for created in (*self.created_vertices, *self.created_edges)
            )
        )

    def begin(self) -> None:
        # The updater of the graph would show the new edges in full.
        self._graph_was_suspended = self.graph.updating_suspended
        self.graph.suspend_updating(recursive=False)
        for vertex in self.created_vertices:
            self.graph._add_created_vertex(*vertex)
        for edge in self.created_edges:
            self.graph._add_created_edge(*edge)
        super().begin()

    def finish(self) -> None:
        super().finish()
        if not self._graph_was_suspended:
            self.graph.resume_updating(recursive=False)


class RemoveEdges(AnimationGroup):
    """Remove edges from a graph and animate their removal.

    The edges stop being part of the graph as soon as this animation starts.

    Parameters
    ----------
    graph
        The :class:`~.Graph` or :class:`~.DiGraph` to remove the edges from.
    edges
        The edges to remove, as tuples of vertex identifiers.
    animation
        The animation played for each removed edge.
    scene
        The scene that contains the graph, usually ``self``. The removed mobjects are shown
        in it while they disappear.
    kwargs
        Additional arguments to be passed to the ``animation`` of each edge.

    Examples
    --------
    .. manim:: RemoveEdgesExample

        class RemoveEdgesExample(Scene):
            def construct(self):
                graph = Graph([1, 2, 3], [(1, 2), (2, 3), (3, 1)], layout="circular")
                self.add(graph)
                self.play(RemoveEdges(graph, (1, 2), scene=self))
                self.play(RemoveEdges(graph, (2, 3), (3, 1), animation=FadeOut, scene=self))

    See Also
    --------
    :meth:`.GenericGraph.remove_edges`
    """

    def __init__(
        self,
        graph: GenericGraph,
        *edges: tuple[Hashable, Hashable],
        animation: Callable[..., Animation] = Uncreate,
        scene: Scene,
        **kwargs: Any,
    ) -> None:
        self.scene = scene
        self.graph = graph
        self.removed_edges = edges
        self.removed_mobjects = graph.get_group_class()(
            *(graph._get_edge(edge) for edge in edges)
        )
        super().__init__(
            *(animation(mobject, **kwargs) for mobject in self.removed_mobjects)
        )

    def begin(self) -> None:
        self.graph.remove_edges(*self.removed_edges)
        super().begin()
        # They are not part of the graph anymore.
        self.scene.add(*self.removed_mobjects)

    def finish(self) -> None:
        super().finish()
        self.scene.remove(*self.removed_mobjects)
