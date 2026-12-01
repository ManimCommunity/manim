from __future__ import annotations

from manim.utils.commands import capture

# Characters that the Windows ANSI code page cp1252 cannot encode.
NON_ASCII = "三角函数"


def test_capture_runs_subprocesses_with_utf8_streams(monkeypatch, python_version):
    """capture() must give its subprocesses UTF-8 streams, whatever the
    encoding of the environment it inherits.

    When stdout is a pipe, as it is under capture(), Python on Windows
    encodes it with the ANSI code page instead of UTF-8, so a subprocess
    printing non-ASCII output dies with a UnicodeEncodeError. Forcing cp1252
    on the parent reproduces that on every platform without touching the
    network or any released version of manim. See #5109.
    """
    # UTF-8 mode would win over the code page and hide the failure.
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

    script = f"import sys; print(sys.stdout.encoding); print({NON_ASCII!r})"
    out, err, exit_code = capture([python_version, "-c", script])

    assert exit_code == 0, err
    assert out.splitlines() == ["utf-8", NON_ASCII]


def test_capture_uses_custom_encoding_for_subprocess_streams(
    monkeypatch, python_version
):
    """The requested encoding must match for the child streams and capture()."""
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")

    script = (
        "import sys; "
        "print(sys.stdout.encoding); print('café'); "
        "print(sys.stderr.encoding, file=sys.stderr); "
        "print('café', file=sys.stderr)"
    )
    out, err, exit_code = capture([python_version, "-c", script], encoding="cp1252")

    assert exit_code == 0, err
    assert out.splitlines() == ["cp1252", "café"]
    assert err.splitlines() == ["cp1252", "café"]
