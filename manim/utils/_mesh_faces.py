"""The faces of a mesh, without a mobject.

A mesh is made of polygons (:attr:`.MeshMobject.faces`); empty faces mean its
triangles. :meth:`.MeshMobject.get_faces` and the renderers, which see only a
snapshot of the mesh, take its faces from :func:`faces_or_triangles`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from manim.typing import Face_Array, TriangleIndices_Array

__all__ = ["faces_or_triangles"]


def faces_or_triangles(
    faces: Face_Array, triangles: TriangleIndices_Array
) -> Face_Array:
    """The polygons of a mesh, as vertex indices: ``faces``, or, if there are
    none, ``triangles``.
    """
    faces = np.asarray(faces)
    return faces if len(faces) else np.asarray(triangles)
