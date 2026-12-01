"""Tests for the "you are using an outdated manim" notice printed after ``manim render``.

The network call to PyPI and the installed ``__version__`` are both mocked, so
these tests never touch the network and do not depend on the published release.
Scene loading is stubbed to return no scenes, so nothing is actually rendered.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner, Result

from manim.__main__ import main
from manim.cli.render import commands as render_commands

INSTALLED_VERSION = "0.18.0"


def pypi_response(body: bytes) -> MagicMock:
    """Return a stand-in for ``urlopen(...)`` that yields ``body`` when read."""
    response = MagicMock()
    response.read.return_value = body
    response.__enter__.return_value = response
    return response


def pypi_release(version: str) -> MagicMock:
    """Return a stand-in PyPI JSON response announcing ``version`` as the latest release."""
    return pypi_response(json.dumps({"info": {"version": version}}).encode())


def run_render(
    tmp_path: Path, urlopen: MagicMock, *extra_args: str
) -> tuple[Result, MagicMock]:
    """Invoke ``manim render`` on an empty scene file with PyPI and the console mocked.

    Returns the click result and the mocked console, so tests can check what
    was printed.
    """
    scene_file = tmp_path / "scenes.py"
    scene_file.write_text("")
    with (
        patch.object(render_commands, "scene_classes_from_file", return_value=[]),
        patch.object(render_commands, "__version__", INSTALLED_VERSION),
        patch.object(render_commands.urllib.request, "urlopen", urlopen),
        patch.object(render_commands, "console") as console,
    ):
        result = CliRunner().invoke(main, ["render", str(scene_file), *extra_args])
    return result, console


def printed_text(console: MagicMock) -> str:
    """Join everything the mocked console printed into one string."""
    return "\n".join(str(call.args[0]) for call in console.print.call_args_list)


def test_newer_release_prints_upgrade_hint(tmp_path):
    urlopen = MagicMock(return_value=pypi_release("0.19.0"))

    result, console = run_render(tmp_path, urlopen)

    assert result.exit_code == 0, result.output
    urlopen.assert_called_once()
    assert urlopen.call_args.args[0].full_url == "https://pypi.org/pypi/manim/json"
    text = printed_text(console)
    assert f"v{INSTALLED_VERSION}" in text
    assert "v0.19.0" in text
    assert "pip install -U manim" in text


def test_up_to_date_release_prints_nothing(tmp_path):
    urlopen = MagicMock(return_value=pypi_release(INSTALLED_VERSION))

    result, console = run_render(tmp_path, urlopen)

    assert result.exit_code == 0, result.output
    urlopen.assert_called_once()
    console.print.assert_not_called()


def test_silent_flag_skips_the_check(tmp_path):
    urlopen = MagicMock(return_value=pypi_release("0.19.0"))

    result, console = run_render(tmp_path, urlopen, "--silent")

    assert result.exit_code == 0, result.output
    urlopen.assert_not_called()
    console.print.assert_not_called()


# Each case is one way the PyPI check can fail. The contract under test: a
# failed check is logged at debug level only, prints nothing, and never turns
# a finished render into a non-zero exit code.
FAILED_CHECKS = [
    pytest.param(
        MagicMock(
            side_effect=urllib.error.HTTPError(
                "https://pypi.org/pypi/manim/json", 503, "Unavailable", {}, None
            )
        ),
        id="http-error",
    ),
    pytest.param(
        MagicMock(side_effect=urllib.error.URLError("no network")), id="offline"
    ),
    pytest.param(
        MagicMock(return_value=pypi_response(b"<html>not json</html>")),
        id="invalid-json",
    ),
    pytest.param(MagicMock(side_effect=TimeoutError("timed out")), id="timeout"),
]


@pytest.mark.parametrize("urlopen", FAILED_CHECKS)
def test_failed_check_is_silent_and_does_not_fail_the_render(tmp_path, urlopen):
    result, console = run_render(tmp_path, urlopen)

    assert result.exit_code == 0, result.output
    console.print.assert_not_called()
