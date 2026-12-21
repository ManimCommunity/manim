from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import numpy as np
import pytest

import manim._run.cache as cache_module
from manim import Manager, tempconfig
from manim._run.loop import _RunLoop
from manim.renderer._execution import _RendererExecutionView
from manim.utils import caching
from manim.utils.caching import (
    clear_segment_cache,
    prune_segment_cache,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_prune_segment_cache_ignores_non_segments_and_hidden_files(
    tmp_path: Path,
) -> None:
    segment = tmp_path / "00001.mp4"
    segment.touch()
    ignored = [
        tmp_path / ".DS_Store",
        tmp_path / "._00001.mp4",
        tmp_path / "partial_movie_file_list.txt",
        tmp_path / "notes.txt",
    ]
    for path in ignored:
        path.touch()

    prune_segment_cache(tmp_path, 1)
    assert segment.exists()

    prune_segment_cache(tmp_path, 0)
    assert not segment.exists()
    assert all(path.exists() for path in ignored)


def test_prune_segment_cache_removes_least_recently_accessed(tmp_path: Path) -> None:
    oldest = tmp_path / "oldest.mp4"
    newest = tmp_path / "newest.mp4"
    oldest.touch()
    newest.touch()
    os.utime(oldest, (1, 1))
    os.utime(newest, (2, 2))

    prune_segment_cache(tmp_path, 1)

    assert not oldest.exists()
    assert newest.exists()


def test_prune_segment_cache_treats_minus_one_as_unlimited(tmp_path: Path) -> None:
    segments = [tmp_path / f"{index}.mp4" for index in range(3)]
    for segment in segments:
        segment.touch()

    prune_segment_cache(tmp_path, -1)

    assert all(segment.exists() for segment in segments)


def test_prune_segment_cache_tolerates_vanishing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    survivor = tmp_path / "00001.mp4"
    survivor.touch()
    ghost = tmp_path / "00002.mp4"
    monkeypatch.setattr(
        caching,
        "_segment_cache_files",
        lambda directory: [survivor, ghost],
    )

    prune_segment_cache(tmp_path, 0)

    assert not survivor.exists()


def test_prune_segment_cache_does_not_over_evict_for_vanished_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    survivors = [tmp_path / f"{index:05}.mp4" for index in range(2)]
    for survivor in survivors:
        survivor.touch()
    ghost = tmp_path / "00002.mp4"
    monkeypatch.setattr(
        caching,
        "_segment_cache_files",
        lambda directory: [*survivors, ghost],
    )

    prune_segment_cache(tmp_path, len(survivors))

    assert all(survivor.exists() for survivor in survivors)


def test_clear_segment_cache_removes_only_recognized_segments(tmp_path: Path) -> None:
    segments = [tmp_path / name for name in ("one.mp4", "two.mov", "three.webm")]
    ignored = [
        tmp_path / ".hidden.mp4",
        tmp_path / "partial_movie_file_list.txt",
        tmp_path / "unrelated.mkv",
    ]
    for path in [*segments, *ignored]:
        path.touch()

    assert clear_segment_cache(tmp_path) == 3
    assert all(not segment.exists() for segment in segments)
    assert all(path.exists() for path in ignored)


def test_clear_segment_cache_accepts_missing_directory(tmp_path: Path) -> None:
    assert clear_segment_cache(tmp_path / "missing") == 0


def test_opengl_cache_inputs_and_per_play_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = object()
    fingerprint = Mock(return_value="encoder-token")
    hash_play = Mock(return_value="cache-key")
    monkeypatch.setattr(cache_module, "video_encoder_fingerprint", fingerprint)
    monkeypatch.setattr(cache_module, "get_hash_from_play_call", hash_play)

    class FakeScene:
        def __init__(self):
            self.mobjects = [object()]
            self.meshes = [object()]
            self.session_spec = Mock(
                video_encoder=encoder, output=Mock(is_still=False), frame_rate=60.0
            )
            self.stop_condition = None
            self.updaters = []
            self.animations = []
            self.manager = None
            # Scene.__init__ sets it; the Manager takes it over.
            self._log_buffer = None
            self.duration = 1
            self.compile_animation_data = Mock()
            self.begin_animations = Mock()
            self.is_current_animation_frozen_frame = Mock(return_value=False)

        def compile_animations(self, *args, **kwargs):
            return []

        def add_mobjects_from_animations(self, animations):
            pass

    class FakeRenderer(_RendererExecutionView):
        def __init__(self):
            self._initialize_execution(False)

        camera = object()
        background_color = np.array([0.1, 0.2, 0.3, 1.0])
        anti_alias_width = 1.5
        file_writer = Mock(
            sections=[Mock(skip_animations=False)], output_spec=Mock(is_still=False)
        )
        _closed = False
        _start_animation = Mock()
        _prepare_animation = Mock()

        def _animation_cache_identity(self, scene):
            return "opengl", {
                "meshes": scene.meshes,
                "background_color": self.background_color,
                "anti_alias_width": self.anti_alias_width,
            }

    scene = FakeScene()
    renderer = FakeRenderer()
    renderer.animations_hashes = []
    renderer.file_writer.is_already_cached.side_effect = [False, True]
    scene.renderer = renderer
    manager = Manager(scene)
    manager._file_writer = renderer.file_writer
    # Only the cache decisions at the start of each play are under test.
    monkeypatch.setattr(_RunLoop, "_step", lambda loop, play: None)

    with tempconfig({"disable_caching": False, "frame_rate": 60}):
        manager._play()
        with tempconfig({"disable_caching": True}):
            manager._play()
        manager._play()

    assert fingerprint.call_args_list == [call(encoder), call(encoder)]
    assert hash_play.call_count == 2
    assert hash_play.call_args.kwargs == {
        "backend": "opengl",
        "encoder_fingerprint": "encoder-token",
        "renderer_state": {
            "drawing": {
                "meshes": scene.meshes,
                "background_color": renderer.background_color,
                "anti_alias_width": renderer.anti_alias_width,
            },
            "execution": {
                "clock": "sample-v3",
                "drawing": cache_module._DRAWING_VERSION,
                "time": 0,
                "frame_rate": 60.0,
            },
        },
    }
    assert renderer.animations_hashes == [
        "cache-key",
        "uncached_00001",
        "cache-key",
    ]
    assert renderer.file_writer.add_partial_movie_file.call_args_list == [
        call("cache-key"),
        call("uncached_00001"),
        call("cache-key"),
    ]
