"""Name-based selection of installed renderer factories."""

from __future__ import annotations

from importlib.metadata import EntryPoint
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from manim.cli.render.commands import render
from manim.renderer import backends
from manim.renderer.backends import Cairo, backend
from tests.helpers.plain_renderer import Plain


@pytest.fixture
def providers(monkeypatch):
    entries = []

    def discover(*, group):
        assert group == "manim.renderers"
        return entries

    monkeypatch.setattr(backends, "entry_points", discover)
    yield entries
    backends._renderer_entry_point.cache_clear()


def test_only_the_selected_provider_is_loaded(config, providers):
    broken = Mock()
    broken.name = "broken"
    broken.load.side_effect = ImportError("missing dependency")
    plain = Mock()
    plain.name = "plain"
    plain.load.return_value = lambda options: Plain()
    providers.extend([broken, plain])
    config.renderer = "Plain"
    assert config.renderer == "plain"
    plain.load.assert_not_called()
    assert backend(None, config) == Plain()
    broken.load.assert_not_called()
    with pytest.raises(ImportError, match="broken.*missing dependency"):
        backend("broken", config)


def test_builtin_and_explicit_factories_need_no_discovery(config, monkeypatch):
    monkeypatch.setattr(backends, "entry_points", Mock(side_effect=AssertionError))
    config.renderer = "unavailable"
    assert backend("Cairo", config) == Cairo()
    chosen = Plain()
    assert backend(chosen, config) is chosen


def test_missing_or_ambiguous_names_do_not_load_providers(config, providers):
    providers.extend(
        [
            EntryPoint(name="plain", value="a:configure", group="manim.renderers"),
            EntryPoint(name="PLAIN", value="b:configure", group="manim.renderers"),
        ]
    )
    with pytest.raises(ValueError, match="plain.*a:configure.*b:configure"):
        backend("plain", config)
    result = CliRunner().invoke(render, ["--renderer=missing", "scene.py"])
    assert result.exit_code == 2
    assert "cairo, opengl, plain" in result.output


@pytest.mark.parametrize("result", [None, Plain().create(), Cairo()])
def test_provider_must_return_a_factory_with_the_registered_name(
    config, providers, result
):
    entry = Mock()
    entry.name = "plain"
    entry.load.return_value = lambda options: result
    providers.append(entry)
    with pytest.raises(TypeError, match="RendererFactory named 'plain'"):
        backend("plain", config)
