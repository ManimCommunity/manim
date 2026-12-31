from __future__ import annotations

__all__ = [
    "EndSceneEarlyException",
    "RerunSceneException",
]


class EndSceneEarlyException(Exception):
    pass


class RerunSceneException(Exception):
    pass
