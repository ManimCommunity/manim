from __future__ import annotations

from manim.utils.commands import capture

# Characters that the Windows ANSI code page cp1252 cannot encode.
NON_ASCII = "三角函数"


def test_capture_runs_subprocesses_with_utf8_streams(monkeypatch, python_version):
    """capture() gives its subprocesses UTF-8 streams, whatever encoding the
    environment it inherits asks for. See #5109.
    """
    # UTF-8 mode would win over the code page and hide the failure.
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

    script = f"import sys; print(sys.stdout.encoding); print({NON_ASCII!r})"
    out, err, exit_code = capture([python_version, "-c", script])

    assert exit_code == 0, err
    assert out.splitlines() == ["utf-8", NON_ASCII]


def test_capture_encoding_overrides_inherited_environment(monkeypatch, python_version):
    """The requested encoding is used for the child streams and for decoding."""
    # The inherited environment asks for utf-8 while the test asserts cp1252:
    # the explicit encoding argument must win over the environment.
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


def test_capture_roundtrips_undecodable_bytes(monkeypatch, python_version):
    """Lone surrogates (e.g. from undecodable POSIX path bytes) survive the
    round trip through the child streams instead of raising. See #5109.
    """
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    script = "print('\\udcff')"
    out, err, exit_code = capture([python_version, "-c", script])

    assert exit_code == 0, err
    assert out == "\udcff\n"


def test_capture_accepts_a_custom_environment(python_version):
    """An explicit env replaces the inherited one, with PYTHONIOENCODING merged in."""
    script = (
        "import os, sys; print(os.environ.get('MARKER')); print(sys.stdout.encoding)"
    )
    out, err, exit_code = capture([python_version, "-c", script], env={"MARKER": "set"})

    assert exit_code == 0, err
    assert out.splitlines() == ["set", "utf-8"]
