r"""dvips Colors

This module contains the colors defined in the dvips driver, which are commonly accessed
as named colors in LaTeX via the ``\usepackage[dvipsnames]{xcolor}`` package.

To use the colors from this list, access them directly from the module (which
is exposed to Manim's global name space):

.. code:: pycon

    >>> from manim import DVIPSNAMES
    >>> DVIPSNAMES.DARKORCHID
    ManimColor('#A4538A')

List of Color Constants
-----------------------

These hex values are derived from those specified in the ``xcolor`` package
documentation (see https://ctan.org/pkg/xcolor):

.. automanimcolormodule:: manim.utils.color.DVIPSNAMES

"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .core import ManimColor

if TYPE_CHECKING:
    AQUAMARINE: ManimColor
    BITTERSWEET: ManimColor
    APRICOT: ManimColor
    BLACK: ManimColor
    BLUE: ManimColor
    BLUEGREEN: ManimColor
    BLUEVIOLET: ManimColor
    BRICKRED: ManimColor
    BROWN: ManimColor
    BURNTORANGE: ManimColor
    CADETBLUE: ManimColor
    CARNATIONPINK: ManimColor
    CERULEAN: ManimColor
    CORNFLOWERBLUE: ManimColor
    CYAN: ManimColor
    DANDELION: ManimColor
    DARKORCHID: ManimColor
    EMERALD: ManimColor
    FORESTGREEN: ManimColor
    FUCHSIA: ManimColor
    GOLDENROD: ManimColor
    GRAY: ManimColor
    GREEN: ManimColor
    GREENYELLOW: ManimColor
    JUNGLEGREEN: ManimColor
    LAVENDER: ManimColor
    LIMEGREEN: ManimColor
    MAGENTA: ManimColor
    MAHOGANY: ManimColor
    MAROON: ManimColor
    MELON: ManimColor
    MIDNIGHTBLUE: ManimColor
    MULBERRY: ManimColor
    NAVYBLUE: ManimColor
    OLIVEGREEN: ManimColor
    ORANGE: ManimColor
    ORANGERED: ManimColor
    ORCHID: ManimColor
    PEACH: ManimColor
    PERIWINKLE: ManimColor
    PINEGREEN: ManimColor
    PLUM: ManimColor
    PROCESSBLUE: ManimColor
    PURPLE: ManimColor
    RAWSIENNA: ManimColor
    RED: ManimColor
    REDORANGE: ManimColor
    REDVIOLET: ManimColor
    RHODAMINE: ManimColor
    ROYALBLUE: ManimColor
    ROYALPURPLE: ManimColor
    RUBINERED: ManimColor
    SALMON: ManimColor
    SEAGREEN: ManimColor
    SEPIA: ManimColor
    SKYBLUE: ManimColor
    SPRINGGREEN: ManimColor
    TAN: ManimColor
    TEALBLUE: ManimColor
    THISTLE: ManimColor
    TURQUOISE: ManimColor
    VIOLET: ManimColor
    VIOLETRED: ManimColor
    WHITE: ManimColor
    WILDSTRAWBERRY: ManimColor
    YELLOW: ManimColor
    YELLOWGREEN: ManimColor
    YELLOWORANGE: ManimColor

_COLORS: dict[str, str] = {
    "AQUAMARINE": "#00B5BE",
    "BITTERSWEET": "#C04F17",
    "APRICOT": "#FBB982",
    "BLACK": "#221E1F",
    "BLUE": "#2D2F92",
    "BLUEGREEN": "#00B3B8",
    "BLUEVIOLET": "#473992",
    "BRICKRED": "#B6321C",
    "BROWN": "#792500",
    "BURNTORANGE": "#F7921D",
    "CADETBLUE": "#74729A",
    "CARNATIONPINK": "#F282B4",
    "CERULEAN": "#00A2E3",
    "CORNFLOWERBLUE": "#41B0E4",
    "CYAN": "#00AEEF",
    "DANDELION": "#FDBC42",
    "DARKORCHID": "#A4538A",
    "EMERALD": "#00A99D",
    "FORESTGREEN": "#009B55",
    "FUCHSIA": "#8C368C",
    "GOLDENROD": "#FFDF42",
    "GRAY": "#949698",
    "GREEN": "#00A64F",
    "GREENYELLOW": "#DFE674",
    "JUNGLEGREEN": "#00A99A",
    "LAVENDER": "#F49EC4",
    "LIMEGREEN": "#8DC73E",
    "MAGENTA": "#EC008C",
    "MAHOGANY": "#A9341F",
    "MAROON": "#AF3235",
    "MELON": "#F89E7B",
    "MIDNIGHTBLUE": "#006795",
    "MULBERRY": "#A93C93",
    "NAVYBLUE": "#006EB8",
    "OLIVEGREEN": "#3C8031",
    "ORANGE": "#F58137",
    "ORANGERED": "#ED135A",
    "ORCHID": "#AF72B0",
    "PEACH": "#F7965A",
    "PERIWINKLE": "#7977B8",
    "PINEGREEN": "#008B72",
    "PLUM": "#92268F",
    "PROCESSBLUE": "#00B0F0",
    "PURPLE": "#99479B",
    "RAWSIENNA": "#974006",
    "RED": "#ED1B23",
    "REDORANGE": "#F26035",
    "REDVIOLET": "#A1246B",
    "RHODAMINE": "#EF559F",
    "ROYALBLUE": "#0071BC",
    "ROYALPURPLE": "#613F99",
    "RUBINERED": "#ED017D",
    "SALMON": "#F69289",
    "SEAGREEN": "#3FBC9D",
    "SEPIA": "#671800",
    "SKYBLUE": "#46C5DD",
    "SPRINGGREEN": "#C6DC67",
    "TAN": "#DA9D76",
    "TEALBLUE": "#00AEB3",
    "THISTLE": "#D883B7",
    "TURQUOISE": "#00B4CE",
    "VIOLET": "#58429B",
    "VIOLETRED": "#EF58A0",
    "WHITE": "#FFFFFF",
    "WILDSTRAWBERRY": "#EE2967",
    "YELLOW": "#FFF200",
    "YELLOWGREEN": "#98CC70",
    "YELLOWORANGE": "#FAA21A",
}


def __getattr__(name: str) -> ManimColor:
    if name in _COLORS:
        color = ManimColor(_COLORS[name])
        globals()[name] = color
        return color
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_COLORS.keys()])
