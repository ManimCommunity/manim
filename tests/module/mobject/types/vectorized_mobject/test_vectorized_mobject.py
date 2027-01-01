from itertools import pairwise
from math import cos, sin

import numpy as np
import pytest

from manim import (
    Circle,
    CurvesAsSubmobjects,
    Line,
    Mobject,
    Polygon,
    RegularPolygon,
    Square,
    VDict,
    VGroup,
    VMobject,
)
from manim.constants import PI, RIGHT
from manim.typing import CubicSpline, Point3D_Array


def test_vmobject_add() -> None:
    """Test the VMobject add method."""
    obj = VMobject()
    assert len(obj.submobjects) == 0

    obj.add(VMobject())
    assert len(obj.submobjects) == 1

    # Can't add non-VMobject values to a VMobject.
    with pytest.raises(TypeError) as add_int_info:
        obj.add(3)
    assert str(add_int_info.value) == (
        "Only values of type VMobject can be added as submobjects of VMobject, "
        "but the value 3 (at index 0) is of type int."
    )
    assert len(obj.submobjects) == 1

    # Plain Mobjects can't be added to a VMobject if they're not
    # VMobjects. Suggest adding them into a Group instead.
    with pytest.raises(TypeError) as add_mob_info:
        obj.add(Mobject())
    assert str(add_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VMobject, "
        "but the value Mobject (at index 0) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )
    assert len(obj.submobjects) == 1

    with pytest.raises(TypeError) as add_vmob_and_mob_info:
        # If only one of the added objects is not an instance of VMobject, none of them should be added
        obj.add(VMobject(), Mobject())
    assert str(add_vmob_and_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VMobject, "
        "but the value Mobject (at index 1) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )
    assert len(obj.submobjects) == 1

    # A VMobject or VGroup cannot contain itself.
    with pytest.raises(ValueError) as add_self_info:
        obj.add(obj)
    assert str(add_self_info.value) == (
        "Cannot add VMobject as a submobject of itself (at index 0)."
    )
    assert len(obj.submobjects) == 1


def test_vmobject_add_points_as_corners() -> None:
    points = np.array(
        [
            [2, 0, 0],
            [1, 1, 0],
            [-1, 1, 0],
            [-2, 0, 0],
            [-1, -1, 0],
            [1, -1, 0],
            [2, 0, 0],
        ]
    )

    # Test that add_points_as_corners(points) is equivalent to calling
    # add_line_to(point) for every point in points.
    obj1 = VMobject().start_new_path(points[0]).add_points_as_corners(points[1:])
    obj2 = VMobject().start_new_path(points[0])
    for point in points[1:]:
        obj2.add_line_to(point)
    np.testing.assert_allclose(obj1.points, obj2.points)

    # Test that passing an array with no points does nothing.
    obj3 = VMobject().start_new_path(points[0])
    points3_old = obj3.points.copy()
    obj3.add_points_as_corners([])
    np.testing.assert_allclose(points3_old, obj3.points)

    obj3.add_points_as_corners(points[1:]).add_points_as_corners([])
    np.testing.assert_allclose(obj1.points, obj3.points)


def test_add_points_as_corners_single_point_connects_to_existing_path() -> None:
    """Regression test for #4218 / fix f6cdb547 (PR #4219).

    When ``add_points_as_corners`` is called with a single new point on a
    VMobject whose last subpath is complete (so ``has_new_path_started()``
    returns False), the buggy version silently dropped the new point — the
    ``else`` branch computed ``start_corners = points[:-1]`` which is empty
    for a one-point input. The fix unifies the two branches so the existing
    path's last point is always used as the start corner.
    """
    v = VMobject()
    v.start_new_path(np.array([0.0, 0.0, 0.0]))
    v.add_line_to(np.array([1.0, 0.0, 0.0]))
    assert not v.has_new_path_started()
    n_before = len(v.points)

    v.add_points_as_corners([[2.0, 0.0, 0.0]])

    # Post-fix: a cubic from [1, 0, 0] to [2, 0, 0] is appended.
    assert len(v.points) > n_before
    np.testing.assert_array_equal(v.points[-1], [2.0, 0.0, 0.0])


def test_vmobject_point_from_proportion() -> None:
    obj = VMobject()

    # One long line, one short line
    obj.set_points_as_corners(
        [
            np.array([0, 0, 0]),
            np.array([4, 0, 0]),
            np.array([4, 2, 0]),
        ],
    )

    # Total length of 6, so halfway along the object
    # would be at length 3, which lands in the first, long line.
    np.testing.assert_array_equal(obj.point_from_proportion(0.5), np.array([3, 0, 0]))

    with pytest.raises(ValueError, match="between 0 and 1"):
        obj.point_from_proportion(2)

    obj.clear_points()
    with pytest.raises(
        ValueError,
        match=rf"{obj!r} has no points",
    ):
        obj.point_from_proportion(0)


def test_no_points_error_reports_pointful_family_members() -> None:
    child = VMobject().set_points_as_corners([[0, 0, 0], [1, 0, 0]])
    group = VGroup(VGroup(child))

    with pytest.raises(ValueError) as error:
        group.point_from_proportion(0)

    message = str(error.value)
    assert message.startswith(
        f"{group!r} has no points",
    )
    assert message.endswith("Its family contains 1 mobject with points.")


def test_curves_as_submobjects_point_from_proportion() -> None:
    obj = CurvesAsSubmobjects(VGroup())

    with pytest.raises(ValueError, match="between 0 and 1"):
        obj.point_from_proportion(2)
    with pytest.raises(ValueError, match="does not have any submobjects with points"):
        obj.point_from_proportion(0)

    obj.add(VMobject())
    with pytest.raises(ValueError, match="does not have any submobjects with points"):
        obj.point_from_proportion(0)

    # submobject[0] is a line of length 4
    obj.submobjects[0].set_points_as_corners(
        [
            np.array([0, 0, 0]),
            np.array([4, 0, 0]),
        ],
    )
    obj.add(VMobject())
    # submobject[1] is a line of length 2
    obj.submobjects[1].set_points_as_corners(
        [
            np.array([4, 0, 0]),
            np.array([4, 2, 0]),
        ],
    )

    # point at proportion 0.5 should be at length 3, point [3, 0, 0]
    np.testing.assert_array_equal(obj.point_from_proportion(0.5), np.array([3, 0, 0]))


def test_vgroup_init() -> None:
    """Test the VGroup instantiation."""
    VGroup()
    VGroup(VMobject())
    VGroup(VMobject(), VMobject())

    # A VGroup cannot contain non-VMobject values.
    with pytest.raises(TypeError) as init_with_float_info:
        VGroup(3.0)
    assert str(init_with_float_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value 3.0 (at index 0 of parameter 0) is of type float."
    )

    with pytest.raises(TypeError) as init_with_mob_info:
        VGroup(Mobject())
    assert str(init_with_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 0 of parameter 0) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )

    with pytest.raises(TypeError) as init_with_vmob_and_mob_info:
        VGroup(VMobject(), Mobject())
    assert str(init_with_vmob_and_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 0 of parameter 1) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )


def test_vgroup_init_with_iterable() -> None:
    """Test VGroup instantiation with an iterable type."""

    def type_generator(type_to_generate, n):
        return (type_to_generate() for _ in range(n))

    def mixed_type_generator(major_type, minor_type, minor_type_positions, n):
        return (
            minor_type() if i in minor_type_positions else major_type()
            for i in range(n)
        )

    obj = VGroup(VMobject())
    assert len(obj.submobjects) == 1

    obj = VGroup(type_generator(VMobject, 38))
    assert len(obj.submobjects) == 38

    obj = VGroup(VMobject(), [VMobject(), VMobject()], type_generator(VMobject, 38))
    assert len(obj.submobjects) == 41

    # A VGroup cannot be initialised with an iterable containing a Mobject
    with pytest.raises(TypeError) as init_with_mob_iterable:
        VGroup(type_generator(Mobject, 5))
    assert str(init_with_mob_iterable.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 0 of parameter 0) is of type Mobject."
    )

    # A VGroup cannot be initialised with an iterable containing a Mobject in any position
    with pytest.raises(TypeError) as init_with_mobs_and_vmobs_iterable:
        VGroup(mixed_type_generator(VMobject, Mobject, [3, 5], 7))
    assert str(init_with_mobs_and_vmobs_iterable.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 3 of parameter 0) is of type Mobject."
    )

    # A VGroup cannot be initialised with an iterable containing non VMobject's in any position
    with pytest.raises(TypeError) as init_with_float_and_vmobs_iterable:
        VGroup(mixed_type_generator(VMobject, float, [6, 7], 9))
    assert str(init_with_float_and_vmobs_iterable.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value 0.0 (at index 6 of parameter 0) is of type float."
    )


def test_vgroup_add() -> None:
    """Test the VGroup add method."""
    obj = VGroup()
    assert len(obj.submobjects) == 0

    obj.add(VMobject())
    assert len(obj.submobjects) == 1

    # Can't add non-VMobject values to a VMobject or VGroup.
    with pytest.raises(TypeError) as add_int_info:
        obj.add(3)
    assert str(add_int_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value 3 (at index 0 of parameter 0) is of type int."
    )
    assert len(obj.submobjects) == 1

    # Plain Mobjects can't be added to a VMobject or VGroup if they're not
    # VMobjects. Suggest adding them into a Group instead.
    with pytest.raises(TypeError) as add_mob_info:
        obj.add(Mobject())
    assert str(add_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 0 of parameter 0) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )
    assert len(obj.submobjects) == 1

    with pytest.raises(TypeError) as add_vmob_and_mob_info:
        # If only one of the added objects is not an instance of VMobject, none of them should be added
        obj.add(VMobject(), Mobject())
    assert str(add_vmob_and_mob_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value Mobject (at index 0 of parameter 1) is of type Mobject. You can try "
        "adding this value into a Group instead."
    )
    assert len(obj.submobjects) == 1

    # A VMobject or VGroup cannot contain itself.
    with pytest.raises(ValueError) as add_self_info:
        obj.add(obj)
    assert str(add_self_info.value) == (
        "Cannot add VGroup as a submobject of itself (at index 0)."
    )
    assert len(obj.submobjects) == 1


def test_vgroup_add_dunder() -> None:
    """Test the VGroup __add__ magic method."""
    obj = VGroup()
    assert len(obj.submobjects) == 0
    obj + VMobject()
    assert len(obj.submobjects) == 0
    obj += VMobject()
    assert len(obj.submobjects) == 1
    with pytest.raises(TypeError):
        obj += Mobject()
    assert len(obj.submobjects) == 1
    with pytest.raises(TypeError):
        # If only one of the added object is not an instance of VMobject, none of them should be added
        obj += (VMobject(), Mobject())
    assert len(obj.submobjects) == 1
    with pytest.raises(ValueError):
        # a Mobject cannot contain itself
        obj += obj


def test_vgroup_remove() -> None:
    """Test the VGroup remove method."""
    a = VMobject()
    c = VMobject()
    b = VGroup(c)
    obj = VGroup(a, b)
    assert len(obj.submobjects) == 2
    assert len(b.submobjects) == 1
    obj.remove(a)
    b.remove(c)
    assert len(obj.submobjects) == 1
    assert len(b.submobjects) == 0
    obj.remove(b)
    assert len(obj.submobjects) == 0


def test_vgroup_remove_dunder() -> None:
    """Test the VGroup __sub__ magic method."""
    a = VMobject()
    c = VMobject()
    b = VGroup(c)
    obj = VGroup(a, b)
    assert len(obj.submobjects) == 2
    assert len(b.submobjects) == 1
    assert len(obj - a) == 1
    assert len(obj.submobjects) == 2
    obj -= a
    b -= c
    assert len(obj.submobjects) == 1
    assert len(b.submobjects) == 0
    obj -= b
    assert len(obj.submobjects) == 0


def test_vmob_add_to_back() -> None:
    """Test the Mobject add_to_back method."""
    a = VMobject()
    b = Line()
    c = "text"
    with pytest.raises(ValueError):
        # Mobject cannot contain self
        a.add_to_back(a)
    with pytest.raises(TypeError):
        # All submobjects must be of type Mobject
        a.add_to_back(c)

    # No submobject gets added twice
    a.add_to_back(b)
    a.add_to_back(b, b)
    assert len(a.submobjects) == 1
    a.submobjects.clear()
    a.add_to_back(b, b, b)
    a.add_to_back(b, b)
    assert len(a.submobjects) == 1
    a.submobjects.clear()

    # Make sure the ordering has not changed
    o1, o2, o3 = Square(), Line(), Circle()
    a.add_to_back(o1, o2, o3)
    assert a.submobjects.pop() == o3
    assert a.submobjects.pop() == o2
    assert a.submobjects.pop() == o1


def test_vdict_init() -> None:
    """Test the VDict instantiation."""
    # Test empty VDict
    VDict()
    # Test VDict made from list of pairs
    VDict([("a", VMobject()), ("b", VMobject()), ("c", VMobject())])
    # Test VDict made from a python dict
    VDict({"a": VMobject(), "b": VMobject(), "c": VMobject()})
    # Test VDict made using zip
    VDict(zip(["a", "b", "c"], [VMobject(), VMobject(), VMobject()], strict=True))
    # If the value is of type Mobject, must raise a TypeError
    with pytest.raises(TypeError):
        VDict({"a": Mobject()})


def test_vdict_add() -> None:
    """Test the VDict add method."""
    obj = VDict()
    assert len(obj.submob_dict) == 0
    obj.add([("a", VMobject())])
    assert len(obj.submob_dict) == 1
    with pytest.raises(TypeError):
        obj.add([("b", Mobject())])


def test_vdict_remove() -> None:
    """Test the VDict remove method."""
    obj = VDict([("a", VMobject())])
    assert len(obj.submob_dict) == 1
    obj.remove("a")
    assert len(obj.submob_dict) == 0
    with pytest.raises(KeyError):
        obj.remove("a")


def test_vgroup_supports_item_assigment() -> None:
    """Test VGroup supports array-like assignment for VMObjects"""
    a = VMobject()
    b = VMobject()
    vgroup = VGroup(a)
    assert vgroup[0] == a
    vgroup[0] = b
    assert vgroup[0] == b
    assert len(vgroup) == 1


def test_vgroup_item_assignment_at_correct_position() -> None:
    """Test VGroup item-assignment adds to correct position for VMobjects"""
    n_items = 10
    vgroup = VGroup()
    for _i in range(n_items):
        vgroup.add(VMobject())
    new_obj = VMobject()
    vgroup[6] = new_obj
    assert vgroup[6] == new_obj
    assert len(vgroup) == n_items


def test_vgroup_item_assignment_only_allows_vmobjects() -> None:
    """Test VGroup item-assignment raises TypeError when invalid type is passed"""
    vgroup = VGroup(VMobject())
    with pytest.raises(TypeError) as assign_str_info:
        vgroup[0] = "invalid object"
    assert str(assign_str_info.value) == (
        "Only values of type VMobject can be added as submobjects of VGroup, "
        "but the value invalid object (at index 0) is of type str."
    )


def test_vgroup_str_name() -> None:
    """Test VGroup's string representation correctly includes class name"""

    class VGroupSubclass(VGroup):
        pass

    for cls, name in (VGroup, "VGroup"), (VGroupSubclass, "VGroupSubclass"):
        group = cls(VMobject())
        expected = f"{name} of"
        actual = str(group)
        assert actual.startswith(expected), f"'{actual}'.startswith('{expected}')"


def test_vgroup_str_pluralization() -> None:
    """Test VGroup's string representation correctly pluralizes 'submobject(s)'"""
    for i in (0, 1, 2):
        group = VGroup(VMobject() for _ in range(i))
        expected = f"of {i} {'submobject' if i == 1 else 'submobjects'}"
        actual = str(group)
        assert actual.endswith(expected), f"'{actual}'.endswith('{expected}')"


def test_trim_dummy() -> None:
    o = VMobject()
    o.start_new_path(np.array([0, 0, 0]))
    o.add_line_to(np.array([1, 0, 0]))
    o.add_line_to(np.array([2, 0, 0]))
    o.add_line_to(np.array([2, 0, 0]))  # Dummy point, will be stripped from points
    o.start_new_path(np.array([0, 1, 0]))
    o.add_line_to(np.array([1, 2, 0]))

    o2 = VMobject()
    o2.start_new_path(np.array([0, 0, 0]))
    o2.add_line_to(np.array([0, 1, 0]))
    o2.start_new_path(np.array([1, 0, 0]))
    o2.add_line_to(np.array([1, 1, 0]))
    o2.add_line_to(np.array([1, 2, 0]))

    def path_length(p):
        return len(p) // o.n_points_per_cubic_curve

    assert tuple(map(path_length, o.get_subpaths())) == (3, 1)
    assert tuple(map(path_length, o2.get_subpaths())) == (1, 2)

    o.align_points(o2)

    assert tuple(map(path_length, o.get_subpaths())) == (2, 2)
    assert tuple(map(path_length, o2.get_subpaths())) == (2, 2)


def _reference_subpaths(
    vmob: VMobject, points: Point3D_Array, n_dims: int
) -> list[CubicSpline]:
    """Scalar reference for subpath splitting, independent of the vectorized
    implementation: split wherever two consecutive anchors are not equal
    according to consider_points_equals (3D) or consider_points_equals_2d (2D).
    """
    nppcc = vmob.n_points_per_cubic_curve
    equals = (
        vmob.consider_points_equals_2d if n_dims == 2 else vmob.consider_points_equals
    )
    split_indices = [
        n
        for n in range(nppcc, len(points), nppcc)
        if not equals(points[n - 1], points[n])
    ]
    split_indices = [0, *split_indices, len(points)]
    return [points[i1:i2] for i1, i2 in pairwise(split_indices) if (i2 - i1) >= nppcc]


def test_get_subpath_split_indices_from_points() -> None:
    # A VMobject made of three subpaths of differing lengths.
    o = VMobject()
    o.start_new_path(np.array([0.0, 0, 0]))
    o.add_line_to(np.array([1.0, 0, 0]))
    o.add_line_to(np.array([2.0, 0, 0]))
    o.start_new_path(np.array([0.0, 1, 0]))
    o.add_line_to(np.array([1.0, 2, 0]))
    o.start_new_path(np.array([3.0, 3, 0]))
    o.add_line_to(np.array([4.0, 4, 0]))

    # Many subpaths in one VMobject, long enough for the vectorized 2D path
    # of get_subpaths_from_points (short 2D paths use a scalar loop).
    many = VMobject()
    many.points = np.concatenate([Circle().shift(i * RIGHT).points for i in range(10)])

    for mob in (o, Circle(), Square(), RegularPolygon(n=5), many):
        points = mob.points
        nppcc = mob.n_points_per_cubic_curve
        # The vectorized splitter must agree with the scalar reference, and
        # so must the public getter built on top of it.
        for n_dims in (2, 3):
            reference = _reference_subpaths(mob, points, n_dims)
            subpaths = mob.get_subpaths_from_points(points, n_dims=n_dims)
            assert len(subpaths) == len(reference)
            for got, expected in zip(subpaths, reference, strict=True):
                np.testing.assert_array_equal(got, expected)
            split_indices = mob.get_subpath_split_indices_from_points(
                points, n_dims=n_dims
            )
            assert split_indices.ndim == 2
            assert split_indices.shape[1] == 2
            # Rebuild subpaths, dropping incomplete trailing runs the way the
            # reference getters do, then compare element-for-element.
            rebuilt = [
                points[start:end]
                for start, end in split_indices
                if end - start >= nppcc
            ]
            assert len(rebuilt) == len(reference)
            for got, expected in zip(rebuilt, reference, strict=True):
                np.testing.assert_array_equal(got, expected)


def test_get_subpath_split_indices_from_points_edge_cases() -> None:
    v = VMobject()
    nppcc = v.n_points_per_cubic_curve
    # No points -> no subpaths.
    assert v.get_subpath_split_indices_from_points(np.zeros((0, 3))).shape == (0, 2)
    # Fewer points than a single curve -> no subpaths.
    too_few = v.get_subpath_split_indices_from_points(np.zeros((nppcc - 1, 3)))
    assert too_few.shape == (0, 2)
    # Exactly one curve -> a single [0, nppcc] range.
    one_curve = v.get_subpath_split_indices_from_points(np.zeros((nppcc, 3)))
    np.testing.assert_array_equal(one_curve, [[0, nppcc]])


@pytest.mark.parametrize(
    ("p0", "p1", "expected"),
    [
        ([np.nan, 0], [np.nan, 0], False),
        ([np.inf, 0], [np.inf, 0], True),
        ([-np.inf, 0], [-np.inf, 0], True),
        ([np.inf, 0], [-np.inf, 0], False),
        ([np.inf, 0], [0, 0], False),
        ([0, np.nan], [0, np.nan], False),
        ([0, np.inf], [0, np.inf], True),
        ([0, np.inf], [0, -np.inf], False),
    ],
)
def test_consider_points_equals_2d_non_finite(
    p0: tuple[float, float], p1: tuple[float, float], expected: bool
) -> None:
    assert VMobject().consider_points_equals_2d(p0, p1) is expected


def test_get_subpath_split_indices_from_points_non_finite() -> None:
    """Non-finite anchors (NaN/inf) must be split consistently by the scalar
    and vectorized implementations, even when a projection produces them.
    """
    v = VMobject()
    nppcc = v.n_points_per_cubic_curve

    for bad in (np.nan, np.inf, -np.inf):
        for coord in (0, 1, 2):
            points = np.array(
                [
                    [0.0, 0, 0],
                    [0.3, 0, 0],
                    [0.6, 0, 0],
                    [1.0, 0, 0],  # curve 1
                    [1.0, 0, 0],
                    [1.3, 0, 0],
                    [1.6, 0, 0],
                    [2.0, 0, 0],  # curve 2 (joint coincides with curve 1 end)
                ]
            )
            points[nppcc, coord] = bad  # contaminate the joint anchor

            # The vectorized splitter must agree with the scalar reference
            # for every non-finite case, in both 2D and 3D.
            for n_dims in (2, 3):
                reference = _reference_subpaths(v, points, n_dims)
                split_indices = v.get_subpath_split_indices_from_points(
                    points, n_dims=n_dims
                )
                rebuilt = [end - start >= nppcc for start, end in split_indices].count(
                    True
                )
                assert rebuilt == len(reference), (
                    f"bad={bad} coord={coord} n_dims={n_dims}"
                )


def test_bounded_become() -> None:
    """Tests that align_points generates a bounded number of points.
    https://github.com/ManimCommunity/manim/issues/1959
    """
    o = VMobject()

    def draw_circle(m: VMobject, n_points, x=0, y=0, r=1):
        center = np.array([x, y, 0])
        m.start_new_path(center + [r, 0, 0])
        for i in range(1, n_points + 1):
            theta = 2 * PI * i / n_points
            m.add_line_to(center + [cos(theta) * r, sin(theta) * r, 0])

    # Start the repeated replacements with an existing path.
    draw_circle(o, 2)

    for _ in range(20):
        # Alternate between calls to become with different subpath sizes
        a = VMobject()
        draw_circle(a, 20)
        o.become(a)
        b = VMobject()
        draw_circle(b, 15)
        draw_circle(b, 15, x=3)
        o.become(b)

    # The number of points should be similar to the size of a and b
    assert len(o.points) <= (20 + 15 + 15) * 4


def test_empty_vmobject_becomes_path_without_changing_target() -> None:
    path = VMobject()
    for target in (Line(), VMobject(), Line([0, 0, 0], [2, 1, 0]), VGroup()):
        points = target.points.copy()
        path.become(target)
        np.testing.assert_array_equal(path.points, points)
        np.testing.assert_array_equal(target.points, points)
        assert not path.submobjects
        assert not target.submobjects
        if len(points):
            np.testing.assert_array_equal(path.get_end(), points[-1])


@pytest.mark.parametrize("group_type", [VGroup, VDict])
def test_empty_vectorized_group_becomes_path_in_its_child(
    group_type: type[VGroup] | type[VDict],
) -> None:
    group = group_type().become(Line([0, 0, 0], [2, 1, 0]))
    assert group.has_no_points()
    assert len(group.submobjects) == 1
    np.testing.assert_array_equal(group.submobjects[0].get_end(), [2, 1, 0])


def test_vmobject_same_points_become() -> None:
    a = Square()
    b = Circle()
    a.become(b)
    np.testing.assert_array_equal(a.points, b.points)
    assert len(a.submobjects) == len(b.submobjects)


def test_vmobject_same_num_submobjects_become() -> None:
    a = Square()
    b = RegularPolygon(n=6)
    a.become(b)
    np.testing.assert_array_equal(a.points, b.points)
    assert len(a.submobjects) == len(b.submobjects)


def test_vmobject_different_num_points_and_submobjects_become() -> None:
    a = Square()
    b = VGroup(Circle(), Square())
    a.become(b)
    np.testing.assert_array_equal(a.points, b.points)
    assert len(a.submobjects) == len(b.submobjects)


def test_vmobject_point_at_angle() -> None:
    a = Circle()
    p = a.point_at_angle(4 * PI)
    np.testing.assert_array_equal(a.points[0], p)


def test_proportion_from_point() -> None:
    A = np.sqrt(3) * np.array([0, 1, 0])
    B = np.array([-1, 0, 0])
    C = np.array([1, 0, 0])
    abc = Polygon(A, B, C)
    abc.shift(np.array([-1, 0, 0]))
    abc.scale(0.8)
    props = [abc.proportion_from_point(p) for p in abc.get_vertices()]
    np.testing.assert_allclose(props, [0, 1 / 3, 2 / 3])


def test_align_points_handles_vmobject_with_no_complete_cubic_curves() -> None:
    """Regression test for #3569 / #4629 (fix 21cf9998 / PR #4630).

    When ``align_points`` encounters a VMobject whose points array is
    non-empty but holds fewer than ``n_points_per_cubic_curve`` points,
    ``get_subpaths()`` returns ``[]`` while ``has_no_points()`` returns
    ``False`` — so the pre-loop sanitization that would normally add a
    null curve is skipped. The buggy ``get_nth_subpath`` closure then
    indexed ``path_list[-1]`` on the empty list and raised
    ``IndexError: list index out of range``.

    The fix returns a zero-valued null path in that case and ensures the
    closure always returns a NumPy array (the previous list return type
    broke downstream ``reshape`` calls).
    """
    target = VMobject()
    target.set_points(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    )

    sub_cubic = VMobject()
    sub_cubic.set_points(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
    assert sub_cubic.get_subpaths() == []
    assert not sub_cubic.has_no_points()

    # Pre-fix: raises IndexError. Post-fix: completes; points are ndarray.
    target.align_points(sub_cubic)
    assert isinstance(target.points, np.ndarray)
    assert isinstance(sub_cubic.points, np.ndarray)


def test_pointwise_become_partial_preserves_target_when_source_has_no_curves() -> None:
    """Regression test for #4255 / fix 3d029c12 (PR #4320).

    When ``pointwise_become_partial`` is called with a source ``VMobject`` that
    has zero cubic curves (e.g. an empty ``VMobject`` or a ``VectorizedPoint``
    holding a single point), the buggy version called ``self.clear_points()``
    on the *target*, zeroing out its data. The fix removes that call.

    This bug surfaced as ``Arrow3D.get_start()`` / ``get_end()`` returning
    ``[0, 0, 0]`` after a ``Create`` animation, because the arrow's
    ``end_point`` sub-mobject has 1 point but no cubic curves.
    """
    target = VMobject()
    original_points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    target.set_points(original_points)

    empty_source = VMobject()
    assert empty_source.get_num_curves() == 0

    # Choose a, b so the `(a <= 0 and b >= 1)` early-return is skipped
    # and the `num_curves == 0` branch is exercised.
    target.pointwise_become_partial(empty_source, 0.0, 0.5)

    np.testing.assert_array_equal(target.points, original_points)


def test_pointwise_become_partial_where_vmobject_is_self() -> None:
    sq = Square()
    sq.pointwise_become_partial(vmobject=sq, a=0.2, b=0.7)
    expected_points = np.array(
        [
            [-0.6, 1.0, 0.0],
            [-0.73333333, 1.0, 0.0],
            [-0.86666667, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, 0.33333333, 0.0],
            [-1.0, -0.33333333, 0.0],
            [-1.0, -1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [-0.46666667, -1.0, 0.0],
            [0.06666667, -1.0, 0.0],
            [0.6, -1.0, 0.0],
        ]
    )
    np.testing.assert_allclose(sq.points, expected_points)


def test_a_vmobject_has_four_points_per_cubic_curve() -> None:
    # Paths are groups of four points (anchor, handle, handle, anchor): renderers
    # read their snapshots that way. Other counts never worked (main fails in
    # set_anchors_and_handles); they are refused when the mobject is made.
    from manim.constants import POINTS_PER_CUBIC_CURVE

    assert VMobject().n_points_per_cubic_curve == POINTS_PER_CUBIC_CURVE == 4
    with pytest.raises(ValueError, match="n_points_per_cubic_curve must be 4"):
        VMobject(n_points_per_cubic_curve=3)


def test_init_colors_keeps_the_opacities_after_a_failed_constructor() -> None:
    # Review of #5178: the constructor kept its opacities in temporary attributes
    # for init_colors and removed them at its end. When it raised after
    # Mobject.__init__ (here: an invalid fill color), they stayed, and every later
    # init_colors (as text recolors glyphs) reset the opacities to them.
    from manim import ManimColor

    mob = VMobject.__new__(VMobject)
    with pytest.raises(ValueError):
        mob.__init__(fill_opacity=0.25, stroke_opacity=0.5, fill_color="no color")
    assert not [name for name in mob.__dict__ if name.startswith("_initial")]
    mob.set_fill(opacity=0.75).set_stroke(opacity=0.125)
    mob.color = ManimColor("#FC6255")
    mob.init_colors()
    assert mob.get_fill_opacity() == 0.75
    assert mob.get_stroke_opacity() == 0.125
    assert mob.get_fill_color().to_hex() == "#FC6255"
    fresh = VMobject(fill_opacity=0.25, stroke_opacity=0.5)
    assert fresh.get_fill_opacity() == 0.25
    assert fresh.get_stroke_opacity() == 0.5
