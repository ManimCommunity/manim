"""Regression test: an unexpected PyPI reply must not fail a finished render.

If PyPI (or a proxy in front of it) returns valid JSON without ``info.version``,
the outdated-version check used to raise ``KeyError`` outside its ``try`` block,
so ``manim render`` exited with code 1 after the scenes had rendered fine.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from manim.__main__ import main
from manim.cli.render import commands as render_commands


@pytest.mark.parametrize(
    "body",
    [b'{"unexpected": "shape"}', b'{"info": {}}', b"[]"],
    ids=["no-info", "no-version", "not-an-object"],
)
def test_unexpected_pypi_json_does_not_fail_the_render(tmp_path, body):
    response = MagicMock()
    response.read.return_value = body
    response.__enter__.return_value = response
    scene_file = tmp_path / "scenes.py"
    scene_file.write_text("")

    with (
        patch.object(render_commands, "scene_classes_from_file", return_value=[]),
        patch.object(
            render_commands.urllib.request, "urlopen", return_value=response
        ) as urlopen,
        patch.object(render_commands, "console") as console,
    ):
        result = CliRunner().invoke(main, ["render", str(scene_file)])

    assert result.exit_code == 0, result.output
    urlopen.assert_called_once()
    console.print.assert_not_called()
