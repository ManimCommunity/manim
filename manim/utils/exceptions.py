from __future__ import annotations

__all__ = [
    "EndSceneEarlyException",
    "RerunSceneException",
    "MultiAnimateOverrideException",
    "MultiAnimationOverrideException",
]


class EndSceneEarlyException(Exception):
    pass


class RerunSceneException(Exception):
    pass


class MultiAnimateOverrideException(Exception):
    pass


class MultiAnimationOverrideException(Exception):
    pass
