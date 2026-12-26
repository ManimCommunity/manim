from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from pathlib import Path
from subprocess import run
from typing import TypedDict

import av

from manim.typing import StrOrBytesPath

__all__ = [
    "capture",
    "get_video_metadata",
    "get_dir_layout",
]


def capture(
    command: str | list[str],
    cwd: StrOrBytesPath | None = None,
    command_input: str | None = None,
    *,
    encoding: str = "utf-8",
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, int]:
    # When stdout is a pipe, Python on Windows encodes it with the ANSI code
    # page (e.g. cp1252) instead of UTF-8, so a subprocess printing a path
    # with non-ASCII characters can fail with a UnicodeEncodeError. Force the
    # same encoding on the subprocess streams that is used to decode them.
    # surrogateescape keeps undecodable bytes (e.g. POSIX paths held as lone
    # surrogates) lossless on the round trip instead of raising.
    # Python 3.15+ defaults to UTF-8, so this workaround can be removed once
    # manim requires Python 3.15 or newer.
    # See https://github.com/ManimCommunity/manim/issues/5109.
    env = {
        **(os.environ if env is None else env),
        "PYTHONIOENCODING": f"{encoding}:surrogateescape",
    }
    p = run(
        command,
        cwd=cwd,
        input=command_input,
        capture_output=True,
        text=True,
        encoding=encoding,
        errors="surrogateescape",
        env=env,
    )
    out, err = p.stdout, p.stderr
    return out, err, p.returncode


class VideoMetadata(TypedDict):
    width: int
    height: int
    nb_frames: str
    duration: str
    avg_frame_rate: str
    codec_name: str
    pix_fmt: str


def get_video_metadata(path_to_video: str | os.PathLike) -> VideoMetadata:
    with av.open(str(path_to_video)) as container:
        stream = container.streams.video[0]
        ctxt = stream.codec_context
        rate = stream.average_rate
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
            num_frames = stream.frames
        else:
            num_frames = sum(1 for _ in container.decode(video=0))
            duration = float(num_frames / stream.base_rate)

        return {
            "width": ctxt.width,
            "height": ctxt.height,
            "nb_frames": str(num_frames),
            "duration": f"{duration:.6f}",
            "avg_frame_rate": f"{rate.numerator}/{rate.denominator}",  # Can be a Fraction
            "codec_name": stream.codec_context.name,
            "pix_fmt": stream.codec_context.pix_fmt,
        }


def get_dir_layout(dirpath: Path) -> Generator[str, None, None]:
    """Get list of paths relative to dirpath of all files in dir and subdirs recursively."""
    for p in dirpath.iterdir():
        if p.is_dir():
            yield from get_dir_layout(p)
            continue
        yield str(p.relative_to(dirpath))
