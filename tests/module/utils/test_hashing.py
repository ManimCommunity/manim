from __future__ import annotations

import functools
import gc
import json
import weakref
from zlib import crc32

import numpy as np

import manim.utils.hashing as hashing
from manim import ImageMobject, Square, tempconfig

_CACHE_IDENTITY = {
    "backend": "cairo",
    "encoder_fingerprint": "encoder-token",
    "renderer_state": (),
}


def _play_hash(*args):
    return hashing.get_hash_from_play_call(*args, **_CACHE_IDENTITY)


def test_JSON_basic():
    o = {"test": 1, 2: 4, 3: 2.0}
    o_serialized = hashing.get_json(o)
    assert isinstance(o_serialized, str)
    assert o_serialized == str({"test": 1, "2": 4, "3": 2.0}).replace("'", '"')


def test_JSON_with_object():
    class Obj:
        def __init__(self, a):
            self.a = a
            self.b = 3.0
            self.c = [1, 2, "test", ["nested list"]]
            self.d = {2: 3, "2": "salut"}

    o = Obj(2)
    o_serialized = hashing.get_json(o)
    assert (
        str(o_serialized)
        == '{"a": 2, "b": 3.0, "c": [1, 2, "test", ["nested list"]], "d": {"2": 3, "2": "salut"}}'
    )


def test_JSON_with_function():
    def test(uhu):
        uhu += 2
        return uhu

    o_serialized = hashing.get_json(test)
    dict_o = json.loads(o_serialized)
    assert "code" in dict_o
    assert "nonlocals" in dict_o
    assert (
        str(o_serialized)
        == r'{"code": "    def test(uhu):\n        uhu += 2\n        return uhu\n", "nonlocals": {}}'
    )


def test_JSON_with_function_and_external_val():
    external = 2

    def test(uhu):
        uhu += external
        return uhu

    o_ser = hashing.get_json(test)
    external = 3
    o_ser2 = hashing.get_json(test)
    assert json.loads(o_ser2)["nonlocals"] == {"external": 3}
    assert o_ser != o_ser2


def test_JSON_with_method():
    class A:
        def __init__(self):
            self.a = self.method
            self.b = 3

        def method(self, b):
            b += 3
            return b

    o_ser = hashing.get_json(A())
    dict_o = json.loads(o_ser)
    assert dict_o["a"]["nonlocals"] == {}


def test_JSON_with_wrong_keys():
    def test():
        return 3

    class Test:
        def __init__(self):
            self.a = 2

    a = {(1, 2): 3}
    b = {Test(): 3}
    c = {test: 3}
    for el in [a, b, c]:
        o_ser = hashing.get_json(el)
        dict_o = json.loads(o_ser)
        # check if this is an int (it meant that the lkey has been hashed)
        assert int(list(dict_o.keys())[0])


def test_JSON_with_circular_references():
    B = {1: 2}

    class A:
        def __init__(self):
            self.b = B

    B["circular_ref"] = A()
    o_ser = hashing.get_json(B)
    dict_o = json.loads(o_ser)
    assert dict_o["circular_ref"]["b"] == {"$ref": 0}


def test_JSON_with_big_np_array():
    a = np.zeros((1000, 1000))
    serialized = hashing.get_json(a)
    assert hashing.get_json(a.copy()) == serialized

    a[500, 500] = 1
    assert hashing.get_json(a) != serialized


def test_JSON_with_equivalent_np_array_layouts():
    logical = np.arange(24, dtype=np.float64).reshape(4, 6) / 3
    serialized = hashing.get_json(np.array(logical, order="C"))

    for equivalent in [
        np.array(logical, order="F"),
        logical.astype(logical.dtype.newbyteorder(">")),
    ]:
        assert hashing.get_json(equivalent) == serialized

    backing = np.empty((4, 12), dtype=np.float64)
    backing[:, ::2] = logical
    backing[:, 1::2] = -1
    assert hashing.get_json(backing[:, ::2]) == serialized


def test_JSON_with_out_of_order_and_overlapping_structured_arrays():
    for dtype in [
        np.dtype(
            {
                "names": ["late", "early"],
                "formats": ["<i4", "<i2"],
                "offsets": [8, 0],
                "itemsize": 12,
            }
        ),
        np.dtype(
            {
                "names": ["wide", "narrow"],
                "formats": ["<u4", "<u2"],
                "offsets": [0, 2],
                "itemsize": 4,
            }
        ),
    ]:
        array = np.zeros(8, dtype=dtype)
        first_field = dtype.names[0]
        array[first_field] = np.arange(8) + 100
        serialized = hashing.get_json(array)

        changed = array.copy()
        changed[first_field][4] += 1
        assert hashing.get_json(changed) != serialized


def test_JSON_preserves_structured_dtype_identity_without_hashing_padding():
    compact_dtype = np.dtype([("value", "<i4")])
    padded_dtype = np.dtype(
        {
            "names": ["value"],
            "formats": ["<i4"],
            "offsets": [0],
            "itemsize": 12,
        }
    )
    compact = np.zeros(4, dtype=compact_dtype)
    padded = np.zeros(4, dtype=padded_dtype)
    compact["value"] = padded["value"] = np.arange(4)

    compact_json = hashing.get_json(compact)
    assert hashing.get_json(padded) != compact_json

    shifted_dtype = np.dtype(
        {
            "names": ["value"],
            "formats": ["<i4"],
            "offsets": [4],
            "itemsize": 12,
        }
    )
    shifted = np.zeros(4, dtype=shifted_dtype)
    shifted["value"] = np.arange(4)
    shifted_json = hashing.get_json(shifted)
    assert shifted_json != hashing.get_json(padded)

    alternate_padding = padded.copy()
    alternate_padding.view(np.uint8).reshape(4, 12)[:, 4:] = 0xFF
    padded_json = hashing.get_json(padded)
    assert hashing.get_json(alternate_padding) == padded_json

    titled = np.zeros(4, dtype=np.dtype([(("title", "value"), "<i4")]))
    titled["value"] = np.arange(4)
    assert hashing.get_json(titled) != compact_json

    aligned_dtype = np.dtype([("flag", "u1"), ("value", "<u4")], align=True)
    unaligned_dtype = np.dtype(
        {
            "names": ["flag", "value"],
            "formats": ["u1", "<u4"],
            "offsets": [0, 4],
            "itemsize": 8,
        },
        align=False,
    )
    aligned = np.zeros(4, dtype=aligned_dtype)
    unaligned = np.zeros(4, dtype=unaligned_dtype)
    aligned["value"] = unaligned["value"] = np.arange(4)
    aligned_json = hashing.get_json(aligned)
    assert aligned_json != hashing.get_json(unaligned)

    empty_struct_json = hashing.get_json(np.empty(4, dtype=np.dtype([])))
    assert hashing.get_json(np.empty(4, dtype=np.dtype("V0"))) != empty_struct_json

    empty_padded_dtype = np.dtype({"names": [], "formats": [], "itemsize": 8})
    empty_padded = np.zeros(4, dtype=empty_padded_dtype)
    alternate_empty_padding = empty_padded.copy()
    alternate_empty_padding.view(np.uint8)[:] = 0xFF
    empty_padded_json = hashing.get_json(empty_padded)
    assert hashing.get_json(alternate_empty_padding) == empty_padded_json
    assert hashing.get_json(np.zeros(4, dtype="V8")) != empty_padded_json

    bytes_title = np.zeros(4, dtype=np.dtype([((b"title", "value"), "<i4")]))
    scalar_title = np.zeros(
        4,
        dtype=np.dtype([((np.int64(7), "value"), "<i4")]),
    )
    bytes_title["value"] = scalar_title["value"] = np.arange(4)
    bytes_title_json = hashing.get_json(bytes_title)
    assert bytes_title_json != hashing.get_json(scalar_title)


def test_play_hash_includes_mobject_pixels_but_not_camera_pixels():
    class HashableObject:
        def __init__(self, name: str, pixels: np.ndarray) -> None:
            self.name = name
            self.pixel_array = pixels

        def __str__(self) -> str:
            return self.name

    scene = HashableObject("scene", np.arange(8, dtype=np.uint8))
    camera = HashableObject("camera", np.arange(8, dtype=np.uint8))
    mobject = ImageMobject(np.zeros((8, 8, 4), dtype=np.uint8))

    original = _play_hash(scene, camera, [], [mobject])
    pixels = mobject.pixel_array.copy()
    pixels[4, 4, 0] ^= 1
    mobject.pixel_array = pixels
    assert _play_hash(scene, camera, [], [mobject]) != original

    mobject.pixel_array = np.zeros((8, 8, 4), dtype=np.uint8)
    camera.pixel_array[0] ^= 1
    assert _play_hash(scene, camera, [], [mobject]) == original


def test_reading_a_cached_property_does_not_change_the_key():
    """A key must describe what is drawn, not whether anything has been drawn yet.

    ``cached_property`` values only enter ``__dict__`` once something reads them, so
    a run that skipped earlier plays would otherwise compute a different key than a
    full render for the very same play.
    """

    class Derived:
        def __init__(self, base: int) -> None:
            self.base = base

        @functools.cached_property
        def doubled(self) -> int:
            return self.base * 2

    untouched = Derived(3)
    read = Derived(3)
    assert read.doubled == 6

    assert hashing.get_json(untouched) == hashing.get_json(read)
    # The state the value is derived from still participates in the key.
    assert hashing.get_json(Derived(4)) != hashing.get_json(untouched)


def test_opengl_camera_key_ignores_its_derived_view_matrices():
    from manim.renderer.opengl.camera import OpenGLCamera

    with tempconfig({"renderer": "opengl", "pixel_width": 64, "pixel_height": 32}):
        untouched = OpenGLCamera()
        drawn = OpenGLCamera()
        # Rendering reads these; they are just inv(model_matrix) and its shader layout.
        assert drawn.formatted_view_matrix is not None
        assert drawn.unformatted_view_matrix is not None

        assert hashing.get_json(untouched) == hashing.get_json(drawn)

        moved = OpenGLCamera()
        moved.model_matrix = moved.model_matrix * 2
        assert hashing.get_json(moved) != hashing.get_json(untouched)


def test_play_hash_keeps_distinct_mobjects_with_equal_python_hashes():
    class CollidingObject:
        def __init__(self, name: str) -> None:
            self.name = name

        def __str__(self) -> str:
            return self.name

        def __hash__(self) -> int:
            return 1

    scene = CollidingObject("scene")
    camera = CollidingObject("camera")
    mobjects = [CollidingObject("first"), CollidingObject("second")]

    original = _play_hash(scene, camera, [], mobjects)
    mobjects[1].name = "changed"
    assert _play_hash(scene, camera, [], mobjects) != original


def test_play_hash_includes_backend_encoder_and_renderer_state():
    class HashableObject:
        def __init__(self, value):
            self.value = value

    scene = HashableObject("scene")
    camera = HashableObject("camera")

    def cache_key(*, backend="cairo", encoder="encoder", **renderer_state):
        return hashing.get_hash_from_play_call(
            scene,
            camera,
            [],
            [],
            backend=backend,
            encoder_fingerprint=encoder,
            renderer_state=renderer_state,
        )

    renderer_state = {
        "meshes": [HashableObject("mesh")],
        "background_color": np.array([0.0, 0.0, 0.0, 1.0]),
        "anti_alias_width": 1.5,
    }
    original = cache_key(**renderer_state)
    changed_inputs = [
        cache_key(backend="opengl", **renderer_state),
        cache_key(encoder="other", **renderer_state),
        cache_key(**{**renderer_state, "meshes": [HashableObject("changed")]}),
        cache_key(
            **{
                **renderer_state,
                "background_color": np.array([1.0, 0.0, 0.0, 1.0]),
            },
        ),
        cache_key(**{**renderer_state, "anti_alias_width": 2.0}),
    ]

    assert len(original) == 64
    assert all(changed != original for changed in changed_inputs)


def test_JSON_with_tuple():
    o = [(1, [1])]
    o_ser = hashing.get_json(o)
    assert o_ser == "[[1, [1]]]"


def test_JSON_with_object_that_is_itself_circular_reference():
    class T:
        def __init__(self) -> None:
            self.a = None

    o = T()
    o.a = o
    hashing.get_json(o)


def test_hash_consistency():
    def assert_two_objects_produce_same_hash(obj1, obj2, debug=False):
        """
        When debug is True, if the hashes differ an assertion comparing (element-wise) the two objects will be raised,
        and pytest will display a nice difference summary making it easier to debug.
        """
        json1 = hashing.get_json(obj1)
        json2 = hashing.get_json(obj2)
        hash1 = crc32(repr(json1).encode())
        hash2 = crc32(repr(json2).encode())
        if hash1 != hash2 and debug:
            dict1 = json.loads(json1)
            dict2 = json.loads(json2)
            assert dict1 == dict2
        assert hash1 == hash2, f"{obj1} and {obj2} have different hashes."

    assert_two_objects_produce_same_hash(Square(), Square())
    s = Square()
    assert_two_objects_produce_same_hash(s, s.copy())


def test_repeated_values_refer_to_the_right_object() -> None:
    first, second = [1], [2]
    assert hashing.get_json([first, second, first]) != hashing.get_json(
        [first, second, second]
    )


def test_nested_objects_with_equal_hashes_keep_their_own_values() -> None:
    class Item:
        def __init__(self, value: int) -> None:
            self.value = value

        def __hash__(self) -> int:
            return 1

    assert hashing.get_json([Item(1), Item(2)]) != hashing.get_json([Item(1), Item(3)])


def test_memoizer_does_not_confuse_hash_and_id_signatures():
    """
    hash() values and id() addresses are recorded in the same set, so a numeric coincidence between the two kinds
    must not mark a never-processed object as already processed. Whether such a coincidence occurs varies from
    process to process (str hashes are randomized), so an untagged set makes play hashes unstable across runs.
    """
    memoizer = hashing._Memoizer()
    id_signed = {"a": 1}  # dicts are unhashable, so this is recorded under its id.
    memoizer.check_already_processed(id_signed)

    class HashCollidingWithRecordedId:
        def __hash__(self):
            return id(id_signed)

    collider = HashCollidingWithRecordedId()
    assert memoizer.check_already_processed(collider) is collider

    # The other direction: an id() address colliding with a recorded hash() value.
    unhashable = {"b": 2}

    class HashCollidingWithLiveId:
        def __hash__(self):
            return id(unhashable)

    memoizer.check_already_processed(HashCollidingWithLiveId())
    assert memoizer.check_already_processed(unhashable) is unhashable


def test_memoizer_does_not_confuse_fresh_objects_with_dead_ones():
    """
    A fresh object must never be reported as already processed just because it was allocated at the address of a
    dead object recorded earlier in the same pass (membership signs are id-derived, and ids are only unique among
    simultaneously live objects).
    """
    memoizer = hashing._Memoizer()
    transient = {"value": 1}
    memoizer.check_already_processed(transient)
    del transient
    for i in range(10):
        fresh = {"value": i + 2}
        assert memoizer.check_already_processed(fresh) is fresh
        del fresh


def test_memoizer_retains_each_distinct_tracked_object_once():
    memoizer = hashing._Memoizer()
    hash_tracked = object()
    memoizer.check_already_processed(hash_tracked)
    memoizer.check_already_processed(hash_tracked)

    id_tracked = {}
    memoizer.check_already_processed(id_tracked)
    memoizer.check_already_processed(id_tracked)

    assert memoizer._keep_alive == {
        id(hash_tracked): hash_tracked,
        id(id_tracked): id_tracked,
    }


def test_get_json_does_not_retain_tracked_objects_after_returning():
    class HashTracked:
        pass

    class IdTracked:
        __hash__ = None

    references = []
    for tracked_type in (HashTracked, IdTracked):
        obj = tracked_type()
        references.append(weakref.ref(obj))
        hashing.get_json(obj)
        del obj

    gc.collect()
    assert all(reference() is None for reference in references)


def test_get_json_calls_have_independent_memoizers():
    shared = {}
    assert hashing.get_json([shared]) == "[{}]"
    assert hashing.get_json([shared]) == "[{}]"


def test_shared_memoizer_spans_component_serializations():
    shared = {}
    memoizer = hashing._Memoizer()
    assert hashing._get_json([shared], memoizer) == "[{}]"
    assert hashing._get_json([shared], memoizer) == '[{"$ref": 1}]'


def test_sibling_closures_are_not_collapsed_to_placeholder():
    """
    Serializing many closures in one pass builds a transient closure-vars dict per closure (via inspect.getclosurevars).
    These share nothing, so none of them may collapse to the already-processed placeholder — yet without the
    keep-alive fix, dead dicts' reused addresses collapse most of them.
    """

    def make_closure(k):
        def closure(x):
            return x + k

        return closure

    closures = [make_closure(k) for k in range(20)]
    entries = json.loads(hashing.get_json(closures))
    assert len(entries) == 20
    for k, entry in enumerate(entries):
        assert "$ref" not in entry
        assert entry["nonlocals"] == {"k": k}, (
            f"closure {k} collapsed: {entry['nonlocals']!r}"
        )


def test_switching_renderers_recollects_derived_attributes():
    """``ConvertToOpenGL`` rebases classes, changing what their keys must ignore.

    ``Indirect`` is not itself rebased, since its base is not one of the swapped
    classes, but rebasing that base still changes its MRO.
    """
    with tempconfig({"renderer": "cairo"}):

        class Indirect(Square):
            pass

        assert "triangulation" not in hashing._derived_attribute_names(Indirect)

        with tempconfig({"renderer": "opengl"}):
            assert "triangulation" in hashing._derived_attribute_names(Indirect)

        assert "triangulation" not in hashing._derived_attribute_names(Indirect)


def test_a_function_is_serialized_the_same_in_every_process() -> None:
    # getclosurevars collects a function's globals in a set, whose order changes
    # with the hash seed; the serialization must not.
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        from manim.utils.hashing import get_json
        A = 1
        B = 2
        C = 3
        def f():
            return A + B + C
        print(get_json(f))
        """
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)},
        ).stdout
        for seed in range(6)
    }
    assert len(outputs) == 1


def test_the_key_of_a_fixed_orientation_follows_its_center() -> None:
    # Review of #5173 (GniLudio): the placement has no __dict__, so every fixed
    # orientation was keyed alike and a changed center reused the old play.
    from manim import ORIGIN, UP, Square

    def key(mobject):
        return hashing.get_json(mobject)

    def at_origin():
        return ORIGIN

    def above():
        return UP

    assert key(Square().fix_orientation(center_func=at_origin)) != key(
        Square().fix_orientation(center_func=above)
    )
    assert key(Square().fix_orientation(use_static_center_func=True)) != key(
        Square().shift(UP).fix_orientation(use_static_center_func=True)
    )
    assert key(Square().fix_orientation()) != key(
        Square().fix_orientation(use_static_center_func=True)
    )
    assert key(Square().fix_orientation(center_func=at_origin)) == key(
        Square().fix_orientation(center_func=at_origin)
    )
