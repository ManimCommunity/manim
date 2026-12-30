"""Name-based selection of installed renderer factories."""

from __future__ import annotations

import shutil
import subprocess
import sys
from importlib.metadata import EntryPoint
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner
from PIL import Image

from manim import Scene, Square, tempconfig
from manim.cli.render.commands import render
from manim.renderer import backends
from manim.renderer.backends import Cairo, backend
from tests.helpers import plain_renderer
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


@pytest.fixture
def plain(providers):
    providers.append(
        EntryPoint(
            name="plain",
            value="tests.helpers.plain_renderer:configure",
            group="manim.renderers",
        )
    )


def test_named_scenes_and_images_use_only_their_own_options(plain, config):
    with tempconfig(
        {
            "pixel_width": 64,
            "pixel_height": 36,
            "renderer_options": {"plain": {"shade": "123"}},
        }
    ):
        assert backend(None, config) == Cairo()
        assert Scene(renderer="Plain").backend == Plain(shade=123)
        config.renderer = "plain"
        assert Scene().backend == Plain(shade=123)
        assert Scene(renderer=Plain()).backend == Plain()
        image = Square().get_image()
        assert image.getpixel((32, 18)) == (123, 123, 123, 255)


def test_invalid_options_are_reported_for_the_selected_renderer(plain, config):
    config.renderer_options = {"plain": {"shade": "280"}, "cairo": {"shade": "1"}}
    with pytest.raises(ValueError, match="plain.*shade"):
        backend("plain", config)
    with pytest.raises(ValueError, match="cairo.*shade"):
        backend(None, config)
    config.renderer_options = {"plain": {"oops": "1"}}
    with pytest.raises(ValueError, match="plain.*oops"):
        backend("plain", config)


def test_cli_discovers_installed_renderer_and_renders_two_scenes(tmp_path):
    # Put real distribution metadata on the subprocess's import path, without
    # installing anything into the test environment.
    dist = tmp_path / "plain-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: plain\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[manim.renderers]\nplain = plain_renderer:configure\n"
    )
    shutil.copy(Path(plain_renderer.__file__), tmp_path)
    (tmp_path / "manim.cfg").write_text(
        "[CLI]\nrenderer = missing\nnotify_outdated_version = False\n"
        "[renderer.plain]\nshade = 24\n"
    )
    (tmp_path / "scene.py").write_text(
        "from manim import Scene, Square\n"
        "class First(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Square())\n"
        "class Second(First): pass\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "manim",
            "-s",
            "-r",
            "64,32",
            "--renderer-option",
            "shade=127",
            "--renderer=Plain",
            "scene.py",
            "First",
            "Second",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    images = list((tmp_path / "media").rglob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as image:
            assert image.getpixel((32, 16)) == (127, 127, 127, 255)
