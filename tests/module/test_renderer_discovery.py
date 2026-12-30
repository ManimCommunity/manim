"""Select a renderer by installed name or by a reference to its provider."""

from __future__ import annotations

import shutil
import subprocess
import sys
from importlib.metadata import EntryPoint

import pytest
from click.testing import CliRunner
from PIL import Image

from manim import Scene, Square
from manim.cli.render.commands import render
from manim.renderer import backends
from manim.renderer.backends import Cairo, backend
from tests.helpers import plain_renderer
from tests.helpers.plain_renderer import Plain

PLAIN = "tests.helpers.plain_renderer:Plain.from_options"


@pytest.fixture
def register(monkeypatch):
    """Use real entry points, independent of the packages in the test environment."""
    entries = [EntryPoint(name="plain", value=PLAIN, group="manim.renderers")]

    def discover(*, group):
        return [entry for entry in entries if entry.group == group]

    def add(name, value):
        entries.append(EntryPoint(name=name, value=value, group="manim.renderers"))

    monkeypatch.setattr(backends, "entry_points", discover)
    yield add
    backends._renderer_entry_point.cache_clear()


def test_scene_and_image_use_options_for_the_selected_renderer(config, register):
    config.renderer_options = {"Plain": {"shade": "123"}, PLAIN: {"shade": "45"}}
    config.renderer = "Plain"
    assert config.renderer == "plain"
    assert Scene().backend == Plain(shade=123)
    assert Scene(renderer=PLAIN).backend == Plain(shade=45)
    assert Scene(renderer=Plain()).backend == Plain()
    config.pixel_width, config.pixel_height = 64, 36
    assert Square().get_image().getpixel((32, 18)) == (123, 123, 123, 255)


def test_only_the_selected_provider_is_loaded(config, register):
    register("broken", "missing_renderer:configure")
    register("cairo", "missing_renderer:configure")
    assert backend("Cairo", config) == Cairo()
    assert backend("plain", config) == Plain()
    with pytest.raises(ImportError, match="broken.*missing_renderer"):
        backend("broken", config)


def test_missing_or_ambiguous_names(config, register):
    register("PLAIN", "second:configure")
    with pytest.raises(ValueError, match="plain.*second:configure"):
        backend("plain", config)
    result = CliRunner().invoke(render, ["--renderer=missing", "scene.py"])
    assert result.exit_code == 2
    assert "Unknown renderer" in result.output
    assert "plain" in result.output


def test_provider_must_return_a_factory_with_the_registered_name(config, register):
    register("other", PLAIN)
    with pytest.raises(ValueError, match="other.*plain"):
        backend("other", config)
    with pytest.raises(TypeError, match="RendererFactory"):
        backend("builtins:dict", config)


def test_invalid_options_are_reported_for_the_selected_renderer(register, config):
    config.renderer_options = {"plain": {"shade": "280"}, "cairo": {"shade": "1"}}
    with pytest.raises(ValueError, match="plain.*shade"):
        backend("plain", config)
    with pytest.raises(ValueError, match="cairo.*shade"):
        backend(None, config)


@pytest.mark.parametrize("name", ["local:", "local.py:configure()", "local::configure"])
def test_cli_rejects_malformed_references(name):
    result = CliRunner().invoke(render, [f"--renderer={name}", "scene.py"])
    assert result.exit_code == 2
    assert "module:callable" in result.output


def test_cli_imports_a_local_provider_next_to_the_scene(tmp_path):
    # Run outside the scene's directory: only the scene loader adds it to sys.path.
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(plain_renderer.__file__, project / "Local.py")
    reference = "Local:Plain.from_options"
    (tmp_path / "manim.cfg").write_text(
        f"[CLI]\nnotify_outdated_version = False\n[renderer.{reference}]\nshade = 24\n"
    )
    scene = project / "scene.py"
    scene.write_text(
        "from manim import Scene, Square\n"
        "class Example(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Square())\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "manim",
            "-s",
            "-r",
            "64,32",
            f"--renderer={reference}",
            str(scene),
            "Example",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (path,) = (tmp_path / "media").rglob("*.png")
    with Image.open(path) as image:
        assert image.getpixel((32, 16)) == (24, 24, 24, 255)
