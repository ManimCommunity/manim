from __future__ import annotations

import configparser
import shutil
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

from click.testing import CliRunner

from manim import __version__, capture
from manim.__main__ import main
from manim.cli.cfg.group import replace_keys
from manim.cli.checkhealth.checks import HEALTH_CHECKS
from manim.cli.init.commands import update_cfg


def test_manim_version():
    command = [
        sys.executable,
        "-m",
        "manim",
        "--version",
    ]
    out, err, exit_code = capture(command)
    assert exit_code == 0, err
    assert __version__ in out


def test_manim_cfg_subcommand():
    command = ["cfg"]
    runner = CliRunner()
    result = runner.invoke(main, command, prog_name="manim")
    expected_output = f"""\
Manim Community v{__version__}

Usage: manim cfg [OPTIONS] COMMAND [ARGS]...

  Manages Manim configuration files.

Options:
  --help  Show this message and exit.

Commands:
  export
  show
  write

Made with <3 by Manim Community developers.
"""
    assert dedent(expected_output) == result.output


def test_manim_plugins_subcommand():
    command = ["plugins"]
    runner = CliRunner()
    result = runner.invoke(main, command, prog_name="manim")
    expected_output = f"""\
Manim Community v{__version__}

Usage: manim plugins [OPTIONS]

  Manages Manim plugins.

Options:
  -l, --list  List available plugins.
  --help      Show this message and exit.

Made with <3 by Manim Community developers.
"""
    assert dedent(expected_output) == result.output


def test_manim_checkhealth_subcommand():
    command = ["checkhealth"]
    runner = CliRunner()
    result = runner.invoke(main, command)
    output_lines = result.output.split("\n")
    num_passed = len([line for line in output_lines if "PASSED" in line])
    assert num_passed == len(HEALTH_CHECKS), (
        f"Some checks failed! Full output:\n{result.output}"
    )
    assert "No problems detected, your installation seems healthy!" in output_lines


def test_manim_checkhealth_failing_subcommand():
    command = ["checkhealth"]
    runner = CliRunner()
    true_f = shutil.which

    def mock_f(s):
        if s == "latex":
            return None

        return true_f(s)

    with patch.object(shutil, "which", new=mock_f):
        result = runner.invoke(main, command)

    output_lines = result.output.split("\n")
    assert "- Checking whether latex is available ... FAILED" in output_lines
    assert "- Checking whether dvisvgm is available ... SKIPPED" in output_lines


def test_manim_init_subcommand():
    command = ["init"]
    runner = CliRunner()
    result = runner.invoke(main, command, prog_name="manim")
    expected_output = f"""\
Manim Community v{__version__}

Usage: manim init [OPTIONS] COMMAND [ARGS]...

  Create a new project or insert a new scene.

Options:
  --help  Show this message and exit.

Commands:
  project  Creates a new project.
  scene    Inserts a SCENE to an existing FILE or creates a new FILE.

Made with <3 by Manim Community developers.
"""
    assert dedent(expected_output) == result.output


def test_manim_cfg_write_keeps_utf8_values(tmp_path):
    command = ["cfg", "write", "--level", "cwd", "--open"]
    runner = CliRunner()
    with (
        runner.isolated_filesystem(temp_dir=tmp_path) as tmp_dir,
        patch("manim.cli.cfg.group.open_file"),
    ):
        cfg_file = Path(tmp_dir) / "manim.cfg"
        cfg_file.write_text(
            "[CLI]\n# 解像度と出力先の設定\nmedia_dir = ./動画\n", encoding="utf-8"
        )
        result = runner.invoke(main, command, prog_name="manim")
        assert not result.exception
        assert "media_dir = ./動画" in cfg_file.read_text(encoding="utf-8")


def test_manim_init_project(tmp_path):
    command = ["init", "project", "--default", "testproject"]
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path) as tmp_dir:
        result = runner.invoke(main, command, prog_name="manim", input="Default\n")
        assert not result.exception
        assert (Path(tmp_dir) / "testproject/main.py").exists()
        assert (Path(tmp_dir) / "testproject/manim.cfg").exists()


def test_update_cfg_writes_utf8(tmp_path):
    cfg_file = tmp_path / "manim.cfg"
    cfg_file.write_text("[CLI]\nframe_rate = 30\n", encoding="utf-8")

    update_cfg({"scene_names": "動画Scene"}, cfg_file)

    assert "scene_names = 動画Scene" in cfg_file.read_text(encoding="utf-8")


def test_manim_init_scene(tmp_path):
    command_named = ["init", "scene", "NamedFileTestScene", "my_awesome_file.py"]
    command_unnamed = ["init", "scene", "DefaultFileTestScene"]
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path) as tmp_dir:
        result = runner.invoke(
            main, command_named, prog_name="manim", input="Default\n"
        )
        assert not result.exception
        assert (Path(tmp_dir) / "my_awesome_file.py").exists()
        file_content = (Path(tmp_dir) / "my_awesome_file.py").read_text()
        assert "NamedFileTestScene(Scene):" in file_content
        result = runner.invoke(
            main, command_unnamed, prog_name="manim", input="Default\n"
        )
        assert (Path(tmp_dir) / "main.py").exists()
        file_content = (Path(tmp_dir) / "main.py").read_text()
        assert "DefaultFileTestScene(Scene):" in file_content


def test_replace_keys_mutates_dict_safely():
    single = {"log_width": "-1"}
    result = replace_keys(single)
    assert result is single
    assert single == {"log.width": "-1"}

    many = {f"log_key_{i}": str(i) for i in range(15)}
    expected_dots = {f"log.key.{i}": str(i) for i in range(15)}
    assert replace_keys(many) is many
    assert many == expected_dots
    assert list(many) == list(expected_dots)
    assert replace_keys(many) == {f"log_key_{i}": str(i) for i in range(15)}

    swapped = {"plain": 3, "a_b": 1, "a.b": 2}
    assert replace_keys(swapped) is swapped
    assert swapped == {"plain": 3, "a.b": 1, "a_b": 2}
    assert list(swapped) == ["plain", "a.b", "a_b"]

    empty: dict[str, str] = {}
    assert replace_keys(empty) is empty
    assert empty == {}


def test_replace_keys_section_proxy_roundtrip():
    parser = configparser.ConfigParser()
    parser.read_string(
        "[logger]\n"
        "base = red\n"
        "base_color = green\n"
        "logging_keyword = bold yellow\n"
        "log_level = %(base)s\n"
        "log_message = %(base_color)s\n"
        "log_width = -1\n"
    )
    section = parser["logger"]
    original = dict(section)

    dotted = replace_keys(section)
    assert dotted is section
    assert list(dotted) == [
        "base",
        "base.color",
        "logging.keyword",
        "log.level",
        "log.message",
        "log.width",
    ]
    assert dict(dotted) == {
        "base": "red",
        "base.color": "green",
        "logging.keyword": "bold yellow",
        "log.level": "red",
        "log.message": "green",
        "log.width": "-1",
    }

    restored = replace_keys(dotted)
    assert restored is section
    assert dict(restored) == original
    assert list(restored) == list(original)
