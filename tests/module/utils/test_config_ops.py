"""Tests for ``manim.utils.config_ops``.

These helpers implement the cascading-priority behaviour used for axis
configuration (a general config is merged with a more specific one, and
the specific values win), but they had no direct unit tests.
"""

from manim.utils.config_ops import (
    DictAsObject,
    merge_dicts_recursively,
    update_dict_recursively,
)


def test_merge_later_dicts_have_higher_priority():
    merged = merge_dicts_recursively(
        {"color": "white", "stroke_width": 2},
        {"color": "red"},
    )
    assert merged == {"color": "red", "stroke_width": 2}


def test_merge_is_recursive_for_nested_dicts():
    merged = merge_dicts_recursively(
        {"numbers": {"font_size": 24, "color": "white"}, "include_ticks": True},
        {"numbers": {"color": "yellow"}},
    )
    assert merged == {
        "numbers": {"font_size": 24, "color": "yellow"},
        "include_ticks": True,
    }


def test_merge_non_dict_value_replaces_dict_and_vice_versa():
    assert merge_dicts_recursively({"a": {"b": 1}}, {"a": None}) == {"a": None}
    assert merge_dicts_recursively({"a": None}, {"a": {"b": 1}}) == {"a": {"b": 1}}


def test_merge_with_no_or_empty_dicts():
    assert merge_dicts_recursively() == {}
    assert merge_dicts_recursively({}, {"a": 1}, {}) == {"a": 1}


def test_merge_does_not_mutate_inputs():
    general = {"numbers": {"font_size": 24, "color": "white"}}
    specific = {"numbers": {"color": "yellow"}}
    merge_dicts_recursively(general, specific)
    assert general == {"numbers": {"font_size": 24, "color": "white"}}
    assert specific == {"numbers": {"color": "yellow"}}


def test_update_dict_recursively_updates_in_place():
    config = {"color": "white", "numbers": {"font_size": 24, "color": "white"}}
    result = update_dict_recursively(config, {"numbers": {"color": "yellow"}})
    assert result is None
    assert config == {"color": "white", "numbers": {"font_size": 24, "color": "yellow"}}


def test_dict_as_object_allows_attribute_access():
    values = {"color": "red", "stroke_width": 2}
    obj = DictAsObject(values)
    assert obj.color == "red"
    assert obj.stroke_width == 2
    obj.color = "blue"
    assert values["color"] == "blue"
