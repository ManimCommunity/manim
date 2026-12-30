from __future__ import annotations

import logging
import re
import sys
from functools import partial
from typing import TYPE_CHECKING

from click import BadParameter
from cloup import Choice, IntRange, option, option_group

from manim._config.utils import _BUILTIN_RENDERERS, _renderer_name
from manim.constants import QUALITIES
from manim.renderer.backends import _renderer_entry_point

if TYPE_CHECKING:
    from click import Context, Option

__all__ = ["render_options"]

logger = logging.getLogger("manim")


def validate_scene_range(
    ctx: Context, param: Option, value: str | None
) -> tuple[int] | tuple[int, int] | None:
    """If the ``value`` string is given, extract from it the scene range, which
    should be in any of these formats: 'start', 'start;end', 'start,end' or
    'start-end'. Otherwise, return ``None``.

    Parameters
    ----------
    ctx
        The Click context.
    param
        A Click option.
    value
        The optional string which will be parsed.

    Returns
    -------
    tuple[int] | tuple[int, int] | None
        If ``value`` is ``None``, the return value is ``None``. Otherwise, it's
        the scene range, given by a tuple which may contain a single value
        ``start`` or two values ``start`` and ``end``.

    Raises
    ------
    ValueError
        If ``value`` has an invalid format.
    """
    if value is None:
        return None

    try:
        start = int(value)
        return (start,)
    except Exception:
        pass

    try:
        start, end = map(int, re.split(r"[;,\-]", value))
    except Exception:
        logger.error("Couldn't determine a range for -n option.")
        sys.exit()

    return start, end


def validate_renderer(ctx: Context, param: Option, value: str | None) -> str | None:
    """Check names and reference syntax without importing renderer code."""
    if value is None:
        return None
    try:
        name = _renderer_name(value)
        if ":" not in name and name not in _BUILTIN_RENDERERS:
            _renderer_entry_point(name)
    except ValueError as exc:
        raise BadParameter(str(exc), ctx=ctx, param=param) from exc
    return name


def validate_options(
    kind: str,
    ctx: Context,
    param: Option,
    value: tuple[str, ...],
) -> dict[str, str] | None:
    """Parse repeatable ``KEY=VALUE`` encoder or renderer options."""
    if not value:
        return None

    options: dict[str, str] = {}
    for entry in value:
        key, separator, option_value = entry.partition("=")
        key = key.strip()
        if kind == "renderer":
            key = key.lower()  # Match ConfigParser option names.
        if not separator or not key or not option_value:
            raise BadParameter(
                f"{kind} options must use KEY=VALUE with nonempty key and value",
                ctx=ctx,
                param=param,
            )
        if key in options:
            raise BadParameter(
                f"{kind} option {key!r} was supplied more than once",
                ctx=ctx,
                param=param,
            )
        options[key] = option_value
    return options


def validate_resolution(
    ctx: Context, param: Option, value: str | None
) -> tuple[int, int] | None:
    """If the ``value`` string is given, extract from it the resolution, which
    should be in any of these formats: 'W;H', 'W,H' or 'W-H'. Otherwise, return
    ``None``.

    Parameters
    ----------
    ctx
        The Click context.
    param
        A Click option.
    value
        The optional string which will be parsed.

    Returns
    -------
    tuple[int, int] | None
        If ``value`` is ``None``, the return value is ``None``. Otherwise, it's
        the resolution as a ``(W, H)`` tuple.

    Raises
    ------
    ValueError
        If ``value`` has an invalid format.
    """
    if value is None:
        return None

    try:
        width, height = map(int, re.split(r"[;,\-]", value))
    except Exception:
        logger.error("Resolution option is invalid.")
        sys.exit()

    return width, height


render_options = option_group(
    "Render Options",
    option(
        "-n",
        "--from_animation_number",
        callback=validate_scene_range,
        help="Start rendering from n_0 until n_1. If n_1 is left unspecified, "
        "renders all scenes after n_0.",
        default=None,
    ),
    option(
        "-a",
        "--write_all",
        is_flag=True,
        help="Render all scenes in the input file.",
        default=None,
    ),
    option(
        "--format",
        type=Choice(
            [
                "auto",
                "none",
                "png",
                "png-sequence",
                "gif",
                "mp4",
                "webm",
                "mov",
            ],
            case_sensitive=False,
        ),
        default=None,
        help="Primary output format. PNG renders only the last frame; "
        "png-sequence writes every rendered frame.",
    ),
    option(
        "-s",
        "--save_last_frame",
        default=None,
        is_flag=True,
        help="Fast-forward animations and save the last frame as PNG "
        "(equivalent to --format=png).",
    ),
    option(
        "-q",
        "--quality",
        default=None,
        type=Choice(
            list(reversed([q["flag"] for q in QUALITIES.values() if q["flag"]])),
            case_sensitive=False,
        ),
        help="Render quality at the follow resolution framerates, respectively: "
        + ", ".join(
            reversed(
                [
                    f"{q['pixel_width']}x{q['pixel_height']} {q['frame_rate']}FPS"
                    for q in QUALITIES.values()
                    if q["flag"]
                ]
            )
        ),
    ),
    option(
        "-r",
        "--resolution",
        callback=validate_resolution,
        default=None,
        help='Resolution in "W,H" for when 16:9 aspect ratio isn\'t possible.',
    ),
    option(
        "--fps",
        "--frame_rate",
        "frame_rate",
        type=float,
        default=None,
        help="Render at this frame rate.",
    ),
    option(
        "--video-codec",
        "video_codec",
        default=None,
        help="Video encoder used for cached segments (default: auto).",
    ),
    option(
        "--pixel-format",
        "pixel_format",
        default=None,
        help="Pixel format used for cached segments (default: auto).",
    ),
    option(
        "--encoder-option",
        "video_encoder_options",
        multiple=True,
        default=None,
        callback=partial(validate_options, "encoder"),
        metavar="KEY=VALUE",
        help="Set a codec option; repeat to set multiple options.",
    ),
    option(
        "--max-inflight-encoders",
        type=IntRange(min=1),
        default=None,
        help="Maximum number of partial movie files being encoded concurrently "
        "while the scene continues rendering. 1 (the default) encodes each "
        "animation's file before the next animation starts; values > 1 overlap "
        "encoding with rendering (4 is a good value on typical hardware).",
    ),
    option(
        "--encoder-queue-size",
        type=IntRange(min=1),
        default=None,
        help="Maximum number of pending frame buffers held by each encoder "
        "(bounds the memory used by frames waiting to be encoded). Defaults to 8.",
    ),
    option(
        "--renderer",
        metavar="NAME|MODULE:CALLABLE",
        callback=validate_renderer,
        help="Select cairo, opengl, an installed renderer or a callable such as boxes:configure.",
        default=None,
    ),
    option(
        "--renderer-option",
        "renderer_options",
        multiple=True,
        callback=partial(validate_options, "renderer"),
        metavar="KEY=VALUE",
        help="Set an option for the selected renderer; repeat to set multiple options.",
    ),
    option(
        "--save_sections",
        default=None,
        is_flag=True,
        help="Save section videos in addition to movie file.",
    ),
    option(
        "-t",
        "--transparent",
        is_flag=True,
        default=None,
        help="Render scenes with alpha channel.",
    ),
)
