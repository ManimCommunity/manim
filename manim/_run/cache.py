"""Find out whether a play's partial movie file was rendered before."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from .._config import config, logger
from .._config.video_encoder import video_encoder_fingerprint
from ..utils.hashing import get_hash_from_play_call

if TYPE_CHECKING:
    from ..manager import Manager
    from ..scene.scene import Scene
    from .loop import _Play

__all__: list[str] = []

_CLOCK_VERSION = "sample-v3"
"""Part of every cache key. Change it when a play could give different frames
from the same scene state, so that older cached movies are not reused."""

_DRAWING_VERSION = 3
"""Part of every cache key. Increase it when unchanged scenes are drawn differently,
so that the cache from before does not get reused."""


_SceneT = TypeVar("_SceneT", bound="Scene")


class _SegmentCache(Generic[_SceneT]):
    """The partial movie files of a render, keyed by what each play shows.

    The run loop asks it about each play before the listeners hear of the play,
    so whether a play is drawn is decided once (:attr:`._Play.drawn`).
    """

    def __init__(self, manager: Manager[_SceneT]) -> None:
        self._manager = manager

    def look_up(self, play: _Play) -> _Play:
        """Return ``play`` with its cache key, and whether its file is cached."""
        manager = self._manager
        if not play.in_output:
            logger.debug(f"Skipping animation {play.index}")
            return play
        # Both stop conditions and scene updaters can read arbitrary state
        # on the scene itself, deliberately excluded from the play key.
        scene = manager.scene
        if config.disable_caching or scene.updaters or scene.stop_condition is not None:
            logger.debug(f"Not caching animation {play.index}")
            return replace(play, cache_key=f"uncached_{play.index:05}")

        key = self._key(play)
        cached = manager.file_writer.is_already_cached(key)
        if cached:
            logger.info(
                f"Animation {play.index} : Using cached data (hash : %(key)s)",
                {"key": key},
            )
        return replace(play, cache_key=key, cached=cached)

    def _key(self, play: _Play) -> str:
        manager = self._manager
        scene = manager.scene
        factory = scene.backend
        return get_hash_from_play_call(
            scene,
            manager.camera,
            list(play.animations),
            scene.mobjects,
            backend=factory.name,
            encoder_fingerprint=video_encoder_fingerprint(
                manager.session_spec.video_encoder
            ),
            renderer_state={
                "drawing": dict(factory.cache_identity),
                # Scene settings that change the pixels: the hash leaves the
                # scene object itself out.
                "scene": _scene_drawing_state(scene),
                "execution": {
                    "clock": _CLOCK_VERSION,
                    "drawing": _DRAWING_VERSION,
                    # Plays can read the scene time, so the same inputs at another
                    # time can give other frames.
                    "time": manager.time,
                    "frame_rate": manager.session_spec.frame_rate,
                },
            },
        )


def _scene_drawing_state(scene: Scene) -> dict[str, Any]:
    """What of the scene itself (not its mobjects) changes the drawing: the ambient
    light and the scene's light, which is not one of its mobjects.
    """
    light = scene.light
    return {
        "ambient_light": scene.ambient_light,
        "light": None
        if light is None or light in scene.mobjects
        else {
            "position": light.position.tolist(),
            "color": light.light_color.to_hex(),
            "intensity": light.intensity,
        },
    }
