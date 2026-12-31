from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from unittest.mock import ANY, Mock

import av
import numpy as np
import pytest
from click.testing import CliRunner

from manim import FadeIn, Scene, Square, capture, tempconfig
from manim._config import config
from manim._config.output import OutputFormat, OutputSpec
from manim._config.output_plan import (
    resolve_media_layout,
    resolve_module_name,
    resolve_output_plan,
    resolve_requested_output_name,
)
from manim._config.video_encoder import resolve_video_encoder
from manim.cli.render.commands import render
from manim.renderer.protocol import RendererState
from manim.scene.scene_file_writer import SceneFileWriter, _SceneFileWriterSettings
from manim.utils.exceptions import RerunSceneException
from tests.helpers.plain_renderer import Given

_ENCODER_THREAD_PREFIX = "partial-movie-encoder-"
_VIDEO_OUTPUT = OutputSpec(
    OutputFormat.MP4,
    transparent=False,
    save_sections=False,
    fallback_to_still=False,
)
_NO_OUTPUT = OutputSpec(
    OutputFormat.NONE,
    transparent=False,
    save_sections=False,
    fallback_to_still=False,
)
_UNIQUE_PLAYS = 6
_TOTAL_PLAYS = _UNIQUE_PLAYS + 2


def _make_writer(
    scene_name: str,
    output: OutputSpec = _VIDEO_OUTPUT,
) -> SceneFileWriter:
    module_name = resolve_module_name(config)
    layout = resolve_media_layout(
        config,
        output,
        module_name=module_name,
        scene_name=scene_name,
        working_directory=Path.cwd(),
    )
    plan = resolve_output_plan(
        layout,
        output,
        scene_name=scene_name,
        requested_output_name=resolve_requested_output_name(config),
    )
    settings = _SceneFileWriterSettings(
        plan=plan,
        video_encoder=resolve_video_encoder(
            output,
            width=config.pixel_width,
            height=config.pixel_height,
            frame_rate=config.frame_rate,
        ),
        max_inflight_encoders=config.max_inflight_encoders,
        encoder_queue_size=config.encoder_queue_size,
        max_files_cached=config.max_files_cached,
        assets_dir=Path.cwd(),
    )
    return SceneFileWriter(settings)


_SCENE_NAME = "ParallelEncodingCacheScene"
_SCENE_SOURCE = textwrap.dedent(
    f"""\
    from manim import FadeIn, Scene, Square


    class {_SCENE_NAME}(Scene):
        def construct(self):
            for index in range({_UNIQUE_PLAYS}):
                square = Square(side_length=0.2 + index / 100)
                self.play(FadeIn(square), run_time=0.1)
                self.clear()

            self.play(FadeIn(Square(side_length=0.75)), run_time=0.1)
            self.clear()
            self.play(FadeIn(Square(side_length=0.75)), run_time=0.1)
    """
)


def _alive_encoder_threads():
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith(_ENCODER_THREAD_PREFIX) and thread.is_alive()
    ]


def _render_scene(media_dir, scene_file):
    command = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--max-inflight-encoders",
        "3",
        "--media_dir",
        str(media_dir),
        str(scene_file),
        _SCENE_NAME,
    ]
    _, err, exit_code = capture(command)
    assert exit_code == 0, err
    quality_directory = media_dir / "videos" / scene_file.stem / "480p15"
    return quality_directory, quality_directory / "partial_movie_files" / _SCENE_NAME


@pytest.mark.slow
def test_parallel_encoding_cache_behavior(tmp_path):
    scene_file = tmp_path / "parallel_encoding_scenes.py"
    scene_file.write_text(_SCENE_SOURCE)

    # Identical geometry can produce different pixels at different scene times.
    # Check cache reuse by rendering the same scene again below. Separate writer
    # tests cover cache lookups while a matching segment is still being encoded.
    media_dir = tmp_path / "media"
    quality_directory, partial_directory = _render_scene(media_dir, scene_file)
    partial_movies = sorted(partial_directory.glob("*.mp4"))
    assert len(partial_movies) == _TOTAL_PLAYS
    assert (quality_directory / f"{_SCENE_NAME}.mp4").exists()
    for partial_movie in partial_movies:
        with av.open(partial_movie) as container:
            next(container.decode(video=0))

    partial_snapshot = {
        partial_movie.name: partial_movie.stat().st_mtime_ns
        for partial_movie in partial_movies
    }

    _render_scene(media_dir, scene_file)

    second_snapshot = {
        partial_movie.name: partial_movie.stat().st_mtime_ns
        for partial_movie in sorted(partial_directory.glob("*.mp4"))
    }
    assert second_snapshot == partial_snapshot


@pytest.mark.slow
def test_disable_caching_is_evaluated_per_play(config, tmp_path):
    class DynamicCachePolicyScene(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.play(FadeIn(square), run_time=0.1)
            self.clear()
            with tempconfig({"disable_caching": True}):
                square = Square()
                self.add(square)
                self.play(FadeIn(square), run_time=0.1)
            self.clear()
            square = Square()
            self.add(square)
            self.play(FadeIn(square), run_time=0.1)
            self.clear()
            square = Square()
            self.add(square)
            self.play(FadeIn(square), run_time=0.1)

    with tempconfig(
        {
            "format": "mp4",
            "media_dir": tmp_path,
            "quality": "low_quality",
            "disable_caching": False,
        },
    ):
        scene = DynamicCachePolicyScene()
        scene.render()

    initial_hash, uncached_hash, restored_hash, cached_hash = (
        scene._get_manager().animations_hashes
    )
    assert initial_hash is not None
    assert uncached_hash == "uncached_00001"
    assert restored_hash is not None
    assert cached_hash is not None
    assert not cached_hash.startswith("uncached_")
    assert cached_hash != restored_hash  # Different play index; caching is enabled.


@pytest.mark.slow
def test_no_encoder_threads_survive_render(config, tmp_path):
    class ThreadSweepScene(Scene):
        def construct(self):
            for index in range(3):
                square = Square(side_length=0.3 + index / 10)
                self.add(square)
                self.play(FadeIn(square), run_time=0.1)
                self.clear()

    with tempconfig(
        {
            "media_dir": tmp_path,
            "quality": "low_quality",
            "max_inflight_encoders": 3,
            "encoder_queue_size": 2,
        },
    ):
        scene = ThreadSweepScene()
        scene.render()

    assert not _alive_encoder_threads()


def _frame():
    return np.zeros((4, 4, 4), dtype=np.uint8)


def _fake_segment_encoder(tmp_path, name):
    target = tmp_path / f"{name}.mp4"
    encoder = Mock(target=target)
    encoder.abort.side_effect = lambda: target.unlink(missing_ok=True)
    return encoder


def _new_encode_job(tmp_path, name, encoder=None, frame_queue_size=8):
    from manim.scene.scene_file_writer import _PartialMovieEncodeJob

    if encoder is None:
        encoder = _fake_segment_encoder(tmp_path, name)
    return _PartialMovieEncodeJob(
        animation_index=0,
        encoder=encoder,
        frame_queue_size=frame_queue_size,
    )


def _assert_failed_join(job, expected_exception):
    job.thread.join(timeout=5)
    assert not job.thread.is_alive(), "Partial movie encoder did not finish"

    with pytest.raises(type(expected_exception)) as exc_info:
        job.join()

    assert exc_info.value is expected_exception
    assert not _alive_encoder_threads()


def test_encode_failure_propagates_and_drains_bounded_queue(
    tmp_path,
    manim_caplog,
):
    expected_exception = RuntimeError("encode failed")
    encode_failed = threading.Event()
    encoder = _fake_segment_encoder(tmp_path, "encode_failure")

    def fail_write(*args, **kwargs):
        encode_failed.set()
        raise expected_exception

    encoder.write_frame.side_effect = fail_write
    job = _new_encode_job(tmp_path, "encode_failure", encoder)
    job.put(1, _frame())
    assert encode_failed.wait(timeout=2), "Encode failure was not triggered"

    def fill_queue_and_seal():
        for _ in range(job.queue.maxsize + 1):
            job.put(1, _frame())
        job.seal()

    producer = threading.Thread(target=fill_queue_and_seal, daemon=True)
    producer.start()
    producer.join(timeout=5)
    assert not producer.is_alive(), "Producer deadlocked on the bounded queue"

    _assert_failed_join(job, expected_exception)
    encoder.abort.assert_called_once_with()
    assert "Partial movie file written" not in manim_caplog.text


def test_finish_failure_aborts_segment(tmp_path, manim_caplog):
    expected_exception = RuntimeError("finish failed")
    encoder = _fake_segment_encoder(tmp_path, "finish_failure")
    encoder.finish.side_effect = expected_exception
    job = _new_encode_job(tmp_path, "finish_failure", encoder)
    job.put(1, _frame())
    job.seal()

    _assert_failed_join(job, expected_exception)
    encoder.abort.assert_called_once_with()
    assert "Partial movie file written" not in manim_caplog.text


def test_encode_failure_precedes_abort_failure(tmp_path, manim_caplog):
    expected_exception = RuntimeError("encode failed")
    abort_exception = RuntimeError("abort failed")
    encoder = _fake_segment_encoder(tmp_path, "encode_and_abort_failure")
    encoder.write_frame.side_effect = expected_exception
    encoder.abort.side_effect = abort_exception
    job = _new_encode_job(tmp_path, "encode_and_abort_failure", encoder)
    job.put(1, _frame())
    job.seal()

    _assert_failed_join(job, expected_exception)
    assert "Failed to clean up incomplete segment" in manim_caplog.text
    assert "abort failed" in manim_caplog.text
    assert "Partial movie file written" not in manim_caplog.text


def test_successful_encode_job_logs_partial_movie_written(tmp_path, manim_caplog):
    encoder = _fake_segment_encoder(tmp_path, "encode_success")
    job = _new_encode_job(tmp_path, "encode_success", encoder)
    job.put(1, _frame())
    job.seal()

    job.join()

    encoder.write_frame.assert_called_once_with(ANY, repeat=1)
    encoder.finish.assert_called_once_with()
    encoder.abort.assert_not_called()
    assert "Partial movie file written" in manim_caplog.text
    assert not _alive_encoder_threads()


def test_write_frame_fails_fast_after_encoder_failure(config, tmp_path):
    expected_exception = RuntimeError("encode failed")
    encoder = _fake_segment_encoder(tmp_path, "fail_fast")
    encoder.write_frame.side_effect = expected_exception
    config.media_dir = str(tmp_path)
    writer = _make_writer("FailFastScene")
    job = _new_encode_job(tmp_path, "fail_fast", encoder)
    job.path.write_bytes(b"stale")
    writer._current_encode_job = job

    try:
        writer.write_frame(_frame())
        for _ in range(500):
            if job.failed:
                break
            time.sleep(0.01)
        assert job.failed, "Encoder failure was not captured in time"

        with pytest.raises(RuntimeError) as exc_info:
            writer.write_frame(_frame())

        assert exc_info.value is expected_exception
        assert writer._current_encode_job is None
        assert not job.path.exists()
        assert not _alive_encoder_threads()
    finally:
        if writer._current_encode_job is not None:
            job.abort()
            writer._current_encode_job = None
        job.thread.join(timeout=5)


@pytest.mark.parametrize(
    ("max_inflight_encoders", "encoder_queue_size", "expected_queue_size"),
    [(1, 8, 8), (1, 3, 3), (2, 8, 8), (2, 3, 3)],
)
def test_frame_queue_configuration(
    config,
    tmp_path,
    max_inflight_encoders,
    encoder_queue_size,
    expected_queue_size,
):
    config.max_inflight_encoders = max_inflight_encoders
    config.encoder_queue_size = encoder_queue_size
    writer = _make_writer("FrameQueueSizeScene")

    writer.open_partial_movie_stream(
        animation_index=0,
        file_path=tmp_path / "partial.mp4",
    )
    job = writer._current_encode_job
    assert job is not None
    assert job.queue.maxsize == expected_queue_size

    writer.close_partial_movie_stream()
    writer.join_all_encode_jobs()
    assert not _alive_encoder_threads()


def test_serial_encoding_blocks_when_frame_queue_is_full(config, tmp_path):
    config.max_inflight_encoders = 1
    config.encoder_queue_size = 2
    writer = _make_writer("SerialBackpressureScene")
    encoder = _fake_segment_encoder(tmp_path, "serial_backpressure")
    release_encoder = threading.Event()
    encoder.write_frame.side_effect = lambda *args, **kwargs: release_encoder.wait()
    writer._create_segment_encoder = lambda target: encoder
    writer.open_partial_movie_stream(
        animation_index=0,
        file_path=tmp_path / "partial.mp4",
    )
    job = writer._current_encode_job

    def write_frames():
        for _ in range(10):
            writer.write_frame(_frame())

    producer = threading.Thread(target=write_frames, daemon=True)
    producer.start()
    try:
        for _ in range(500):
            if job.queue.full():
                break
            time.sleep(0.01)
        assert job.queue.full(), "Frame queue never reached its bound"
        assert producer.is_alive(), "Producer did not block on the full queue"
    finally:
        release_encoder.set()
        producer.join(timeout=5)

    writer.close_partial_movie_stream()
    writer.join_all_encode_jobs()
    assert encoder.write_frame.call_count == 10
    assert not _alive_encoder_threads()


def test_pool_settings_are_not_read_from_mutated_config(config, tmp_path):
    config.max_inflight_encoders = 2
    config.encoder_queue_size = 3
    writer = _make_writer("CapturedPoolSettingsScene")
    config.max_inflight_encoders = 1
    config.encoder_queue_size = 9

    writer.open_partial_movie_stream(
        animation_index=0,
        file_path=tmp_path / "partial.mp4",
    )
    job = writer._current_encode_job
    assert job is not None
    assert job.queue.maxsize == 3

    writer.close_partial_movie_stream()
    assert writer._inflight_encode_jobs == [job]
    writer.join_all_encode_jobs()
    assert not _alive_encoder_threads()


def test_cache_limit_is_not_read_from_mutated_config(config, monkeypatch):
    config.max_files_cached = -1
    writer = _make_writer("CapturedCacheLimitScene")
    config.max_files_cached = 0
    writer.combine_to_movie = Mock()
    prune = Mock()
    monkeypatch.setattr(
        "manim.scene.scene_file_writer.prune_segment_cache",
        prune,
    )

    writer.finish()

    prune.assert_called_once_with(writer.partial_movie_directory, -1)


@pytest.mark.parametrize("max_inflight_encoders", [1, 2, 3])
def test_close_partial_movie_stream_respects_cap_and_joins_fifo(
    config,
    tmp_path,
    max_inflight_encoders,
):
    config.max_inflight_encoders = max_inflight_encoders
    writer = _make_writer("EncoderCapScene")
    jobs = [Mock(path=tmp_path / f"partial_{index}.mp4") for index in range(3)]

    for index, job in enumerate(jobs):
        writer._current_encode_job = job
        writer.close_partial_movie_stream()

        closed_jobs = jobs[: index + 1]
        expected_joined = max(
            0,
            len(closed_jobs) - max_inflight_encoders + 1,
        )
        expected_inflight = closed_jobs[expected_joined:]
        assert writer._inflight_encode_jobs == expected_inflight
        assert writer._inflight_by_path == {
            str(inflight_job.path): inflight_job for inflight_job in expected_inflight
        }
        assert len(writer._inflight_encode_jobs) < max_inflight_encoders

        for joined_job in closed_jobs[:expected_joined]:
            joined_job.join.assert_called_once_with()
            assert str(joined_job.path) not in writer._inflight_by_path
        for inflight_job in expected_inflight:
            inflight_job.join.assert_not_called()
            assert writer._inflight_by_path[str(inflight_job.path)] is inflight_job

    for job in jobs:
        job.seal.assert_called_once_with()


def test_cap_join_failure_drains_all_inflight_jobs(config, tmp_path):
    primary_exception = RuntimeError("first join failed")
    secondary_exception = RuntimeError("second join failed")
    config.max_inflight_encoders = 3
    writer = _make_writer("EncoderCapFailureScene")
    jobs = [Mock(path=tmp_path / f"partial_{index}.mp4") for index in range(3)]
    jobs[0].join.side_effect = primary_exception
    jobs[1].join.side_effect = secondary_exception

    for job in jobs[:2]:
        writer._current_encode_job = job
        writer.close_partial_movie_stream()

    writer._current_encode_job = jobs[2]
    with pytest.raises(RuntimeError) as exc_info:
        writer.close_partial_movie_stream()

    assert exc_info.value is primary_exception
    for job in jobs:
        job.seal.assert_called_once_with()
        job.join.assert_called_once_with()
    assert writer._current_encode_job is None
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}


def test_is_already_cached_joins_same_path_inflight_job(config, tmp_path):
    writer = _make_writer("CachedInflightScene")
    hash_invocation = "same_path_hash"
    path = (
        writer.partial_movie_directory
        / f"{hash_invocation}{writer.output_spec.segment_extension}"
    )
    job = Mock(path=path)
    writer._inflight_encode_jobs.append(job)
    writer._inflight_by_path[str(path)] = job

    writer.is_already_cached(hash_invocation)

    job.join.assert_called_once_with()
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}


def test_same_path_join_failure_drains_unrelated_jobs(config, tmp_path):
    expected_exception = RuntimeError("same-path join failed")
    writer = _make_writer("CachedInflightFailureScene")
    hash_invocation = "failing_same_path_hash"
    path = (
        writer.partial_movie_directory
        / f"{hash_invocation}{writer.output_spec.segment_extension}"
    )
    unrelated_job = Mock(path=tmp_path / "unrelated.mp4")
    same_path_job = Mock(path=path)
    same_path_job.join.side_effect = expected_exception
    writer._inflight_encode_jobs.extend([unrelated_job, same_path_job])
    writer._inflight_by_path[str(unrelated_job.path)] = unrelated_job
    writer._inflight_by_path[str(path)] = same_path_job

    with pytest.raises(RuntimeError) as exc_info:
        writer.is_already_cached(hash_invocation)

    assert exc_info.value is expected_exception
    same_path_job.join.assert_called_once_with()
    unrelated_job.join.assert_called_once_with()
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}


def test_open_partial_movie_stream_joins_same_path_inflight_job(config, tmp_path):
    writer = _make_writer("OpenInflightScene")
    path = tmp_path / "same_path.mp4"
    inflight_job = Mock(path=path)
    writer._inflight_encode_jobs.append(inflight_job)
    writer._inflight_by_path[str(path)] = inflight_job

    writer.open_partial_movie_stream(animation_index=0, file_path=path)
    current_job = writer._current_encode_job
    assert current_job is not None
    try:
        inflight_job.join.assert_called_once_with()
        assert writer._inflight_encode_jobs == []
        assert writer._inflight_by_path == {}
    finally:
        current_job.seal()
        current_job.join()
        writer._current_encode_job = None

    assert not _alive_encoder_threads()


def test_finish_propagates_join_failure_and_clears_inflight_state(
    config,
    tmp_path,
    monkeypatch,
):
    expected_exception = RuntimeError("join failed")
    writer = _make_writer("JoinFailureScene")
    failing_job = Mock(path=tmp_path / "failing.mp4")
    failing_job.join.side_effect = expected_exception
    succeeding_job = Mock(path=tmp_path / "succeeding.mp4")
    writer._inflight_encode_jobs.extend([failing_job, succeeding_job])
    writer._inflight_by_path[str(failing_job.path)] = failing_job
    writer._inflight_by_path[str(succeeding_job.path)] = succeeding_job
    combine_to_movie = Mock()
    monkeypatch.setattr(writer, "combine_to_movie", combine_to_movie)

    with pytest.raises(RuntimeError) as exc_info:
        writer.finish()

    assert exc_info.value is expected_exception
    failing_job.join.assert_called_once_with()
    succeeding_job.join.assert_called_once_with()
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}
    combine_to_movie.assert_not_called()


def _new_writer(config, tmp_path, scene_name):
    config.media_dir = str(tmp_path)
    return _make_writer(scene_name)


def _healthy_current_job(tmp_path, name):
    job = _new_encode_job(tmp_path, name)
    job.path.write_bytes(b"stale")
    return job


def _add_inflight_job(writer, job):
    writer._inflight_encode_jobs.append(job)
    writer._inflight_by_path[str(job.path)] = job


def test_abort_encode_jobs_unlinks_current_and_drains_inflight(
    config,
    tmp_path,
    manim_caplog,
):
    writer = _new_writer(config, tmp_path, "AbortScene")
    job = _healthy_current_job(tmp_path, "abort_current")
    writer._current_encode_job = job
    failing_inflight = Mock(path=tmp_path / "inflight.mp4")
    failing_inflight.join.side_effect = RuntimeError("in-flight join failed")
    _add_inflight_job(writer, failing_inflight)

    writer.abort_encode_jobs()

    assert writer._current_encode_job is None
    assert not job.path.exists()
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}
    assert not _alive_encoder_threads()
    assert "Discarded partial movie file" in manim_caplog.text
    assert "Encoder failure while aborting render" in manim_caplog.text

    # A second call must be a no-op.
    writer.abort_encode_jobs()
    assert writer._current_encode_job is None


def test_abort_current_encode_job_leaves_earlier_jobs_running(
    config,
    tmp_path,
    manim_caplog,
):
    writer = _new_writer(config, tmp_path, "AbortCurrentScene")
    job = _healthy_current_job(tmp_path, "abort_only_current")
    writer._current_encode_job = job
    earlier = Mock(path=tmp_path / "earlier.mp4")
    _add_inflight_job(writer, earlier)

    assert writer.abort_current_encode_job() is None

    assert writer._current_encode_job is None
    assert not job.path.exists()
    assert writer._inflight_encode_jobs == [earlier]
    earlier.join.assert_not_called()
    assert "Discarded partial movie file" in manim_caplog.text
    assert writer.abort_current_encode_job() is None


def test_abort_encode_jobs_reraise_propagates_inflight_failure(
    config,
    tmp_path,
):
    expected_exception = RuntimeError("in-flight join failed")
    writer = _new_writer(config, tmp_path, "AbortReraiseScene")
    failing_inflight = Mock(path=tmp_path / "inflight.mp4")
    failing_inflight.join.side_effect = expected_exception
    _add_inflight_job(writer, failing_inflight)

    with pytest.raises(RuntimeError) as exc_info:
        writer.abort_encode_jobs(reraise_encoder_failures=True)

    assert exc_info.value is expected_exception
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}


def test_abort_encode_jobs_cleanup_failure_logs_warning(
    config,
    tmp_path,
    monkeypatch,
    manim_caplog,
):
    writer = _new_writer(config, tmp_path, "AbortCleanupFailureScene")
    job = _healthy_current_job(tmp_path, "abort_cleanup_failure")
    writer._current_encode_job = job
    unlink = Mock(side_effect=PermissionError("cannot remove partial"))
    monkeypatch.setattr(Path, "unlink", unlink)

    writer.abort_encode_jobs()

    assert writer._current_encode_job is None
    unlink.assert_called_once_with(missing_ok=True)
    assert "Failed to clean up incomplete segment" in manim_caplog.text
    assert "cannot remove partial" in manim_caplog.text
    assert "Discarded partial movie file" not in manim_caplog.text
    assert not _alive_encoder_threads()


def test_abort_encode_jobs_noop_on_dry_run_writer(config):
    with tempconfig({"dry_run": True}):
        writer = _make_writer("DryRunAbortScene", _NO_OUTPUT)

        writer.abort_encode_jobs()
        writer.abort_encode_jobs(reraise_encoder_failures=True)

    assert not _alive_encoder_threads()


def test_keyboard_interrupt_aborts_encode_jobs_and_reraises(config):
    scene = Scene(renderer=Given(Mock(state=RendererState.OPEN)))
    writer = scene._get_manager()._file_writer = Mock()

    def construct():
        raise KeyboardInterrupt

    scene.construct = construct

    with pytest.raises(KeyboardInterrupt):
        scene.render()

    writer.abort_encode_jobs.assert_called_once_with()


def test_rerun_propagates_encoder_failure(config, tmp_path):
    expected_exception = RuntimeError("in-flight encoder failed")
    writer = _new_writer(config, tmp_path, "RerunFailureScene")
    failing_inflight = Mock(path=tmp_path / "inflight.mp4")
    failing_inflight.join.side_effect = expected_exception
    _add_inflight_job(writer, failing_inflight)
    scene = Scene(renderer=Given(Mock(state=RendererState.OPEN)))
    scene._get_manager()._file_writer = writer

    def construct():
        raise RerunSceneException

    scene.construct = construct

    with pytest.raises(RuntimeError) as exc_info:
        scene.render()

    assert exc_info.value is expected_exception
    assert writer._inflight_encode_jobs == []
    assert writer._inflight_by_path == {}


def test_rerun_propagates_failed_current_job(config, tmp_path):
    expected_exception = RuntimeError("encode failed")
    encoder = _fake_segment_encoder(tmp_path, "rerun_current")
    encoder.write_frame.side_effect = expected_exception
    writer = _new_writer(config, tmp_path, "RerunCurrentFailureScene")
    job = _new_encode_job(tmp_path, "rerun_current", encoder)
    job.path.write_bytes(b"stale")
    writer._current_encode_job = job
    job.put(1, _frame())
    for _ in range(500):
        if job.failed:
            break
        time.sleep(0.01)

    scene = Scene(renderer=Given(Mock(state=RendererState.OPEN)))
    scene._get_manager()._file_writer = writer

    def construct():
        raise RerunSceneException

    scene.construct = construct

    try:
        assert job.failed, "Encoder failure was not captured in time"

        with pytest.raises(RuntimeError) as exc_info:
            scene.render()

        assert exc_info.value is expected_exception
        assert writer._current_encode_job is None
        assert not job.path.exists()
        assert not _alive_encoder_threads()
    finally:
        # An assertion failure above must not leave an unsealed non-daemon
        # worker behind: it would hang pytest at exit.
        if writer._current_encode_job is not None:
            job.abort()
            writer._current_encode_job = None
        job.thread.join(timeout=5)


@pytest.mark.slow
def test_end_scene_early_keeps_completed_partials(config, tmp_path):
    class EarlyEndScene(Scene):
        def construct(self):
            for index in range(3):
                square = Square(side_length=0.3 + index / 10)
                self.add(square)
                self.play(FadeIn(square), run_time=0.1)
                self.clear()

    with tempconfig(
        {
            "media_dir": tmp_path,
            "quality": "low_quality",
            "max_inflight_encoders": 3,
            "disable_caching": True,
            "upto_animation_number": 1,
        },
    ):
        scene = EarlyEndScene()
        scene.render()
        partial_directory = Path(
            scene._get_manager().file_writer.partial_movie_directory
        )

    partial_movies = sorted(path.name for path in partial_directory.glob("*.mp4"))
    assert partial_movies == ["uncached_00000.mp4", "uncached_00001.mp4"]
    assert not _alive_encoder_threads()


_MID_PLAY_FAILURE_SCENE_NAME = "MidPlayFailureScene"
_MID_PLAY_FAILURE_SCENE_SOURCE = textwrap.dedent(
    f"""\
    from manim import FadeIn, Scene, Square


    class {_MID_PLAY_FAILURE_SCENE_NAME}(Scene):
        def construct(self):
            self.play(FadeIn(Square(side_length=0.5)), run_time=0.1)

            square = Square()

            def fail(mobject, dt):
                # compile_animation_data pre-runs updaters with dt=0 before
                # the partial movie stream opens; only raise during playback.
                if dt > 0:
                    raise RuntimeError("updater failure mid-play")

            square.add_updater(fail)
            self.add(square)
            self.wait(0.1)
    """
)


@pytest.mark.slow
def test_mid_play_exception_does_not_hang_process(tmp_path):
    scene_file = tmp_path / "mid_play_failure_scene.py"
    scene_file.write_text(_MID_PLAY_FAILURE_SCENE_SOURCE)
    media_dir = tmp_path / "media"
    command = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--disable_caching",
        "--max-inflight-encoders",
        "3",
        "--media_dir",
        str(media_dir),
        str(scene_file),
        _MID_PLAY_FAILURE_SCENE_NAME,
    ]

    # Without the abort path in Scene.render, the mid-play exception leaves
    # an unsealed encode job whose non-daemon worker hangs the interpreter
    # at exit; this run then dies with subprocess.TimeoutExpired.
    #
    # The decoding is pinned: with the locale default (cp1252 on Windows),
    # the UTF-8 box-drawing bytes in the traceback kill the pipe reader
    # thread with a UnicodeDecodeError, which communicate() swallows,
    # returning None instead of the captured stderr.
    completed = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )

    assert completed.returncode != 0
    output = (completed.stdout or "") + (completed.stderr or "")
    assert "updater failure mid-play" in output
    partial_directory = (
        media_dir
        / "videos"
        / scene_file.stem
        / "480p15"
        / "partial_movie_files"
        / _MID_PLAY_FAILURE_SCENE_NAME
    )
    assert (partial_directory / "uncached_00000.mp4").exists()
    assert not (partial_directory / "uncached_00001.mp4").exists()


_BURST_SCENE_NAME = "ParallelEncodingBurstScene"
_BURST_PLAYS = 6
# Distinct side lengths so every play gets its own cache key and partial file.
_BURST_SCENE_SOURCE = textwrap.dedent(
    f"""\
    from manim import FadeIn, Scene, Square


    class {_BURST_SCENE_NAME}(Scene):
        def construct(self):
            for index in range({_BURST_PLAYS}):
                square = Square(side_length=0.2 + index / 50)
                self.play(FadeIn(square), run_time=0.1)
                self.clear()
    """
)


def _render_scene_with_args(media_dir, scene_file, scene_name, extra_args=()):
    command = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--media_dir",
        str(media_dir),
        *extra_args,
        str(scene_file),
        scene_name,
    ]
    _, err, exit_code = capture(command)
    assert exit_code == 0, err
    quality_directory = media_dir / "videos" / scene_file.stem / "480p15"
    return quality_directory, quality_directory / "partial_movie_files" / scene_name


def _decode_frame_count(path):
    with av.open(path) as container:
        return sum(1 for _ in container.decode(video=0))


@pytest.mark.slow
def test_render_with_multiple_inflight_encoders(tmp_path):
    """Render with the cap raised so several encoders are genuinely in flight.

    This is the only end-to-end exercise of a raised cap with real encoders;
    it also covers the CLI flag reaching a real render (elsewhere only
    ``digest_args`` is tested).
    """
    scene_file = tmp_path / "parallel_burst_scenes.py"
    scene_file.write_text(_BURST_SCENE_SOURCE)

    quality_directory, partial_directory = _render_scene_with_args(
        tmp_path / "media",
        scene_file,
        _BURST_SCENE_NAME,
        extra_args=["--max-inflight-encoders", "4"],
    )

    partial_movies = sorted(partial_directory.glob("*.mp4"))
    assert len(partial_movies) == _BURST_PLAYS
    assert (quality_directory / f"{_BURST_SCENE_NAME}.mp4").exists()
    # Every partial must decode completely, not just produce a first frame.
    for partial_movie in partial_movies:
        assert _decode_frame_count(partial_movie) > 0


@pytest.mark.slow
def test_parallel_encoding_output_matches_serial(tmp_path):
    """The cap must not change what gets encoded: byte-identical partials.

    Per-job encoding is single-streamed and deterministic, so cap=1 and cap=4
    runs of the same scene must produce identical files. Partial file names
    come from animation hashes, which can rarely flip between processes, so
    mismatched *name sets* get one retry in fresh directories; mismatched
    *bytes* for a shared name is an immediate failure — that would mean
    parallelism changed the output.
    """
    scene_file = tmp_path / "parallel_identity_scenes.py"
    scene_file.write_text(_BURST_SCENE_SOURCE)

    for attempt in range(2):
        serial_dir = tmp_path / f"serial{attempt}"
        parallel_dir = tmp_path / f"parallel{attempt}"
        _, serial_partials = _render_scene_with_args(
            serial_dir,
            scene_file,
            _BURST_SCENE_NAME,
            extra_args=["--max-inflight-encoders", "1"],
        )
        _, parallel_partials = _render_scene_with_args(
            parallel_dir,
            scene_file,
            _BURST_SCENE_NAME,
            extra_args=["--max-inflight-encoders", "4"],
        )
        serial_files = {p.name: p for p in serial_partials.glob("*.mp4")}
        parallel_files = {p.name: p for p in parallel_partials.glob("*.mp4")}
        if serial_files.keys() == parallel_files.keys():
            break
    assert serial_files.keys() == parallel_files.keys()

    for name, serial_file in serial_files.items():
        assert serial_file.read_bytes() == parallel_files[name].read_bytes(), (
            f"partial movie {name} differs between cap=1 and cap=4 runs"
        )


def test_encode_job_forwards_frame_repeat(tmp_path):
    encoder = _fake_segment_encoder(tmp_path, "freeze_frame")
    job = _new_encode_job(tmp_path, "freeze_frame", encoder)

    frame = _frame()
    job.put(3, frame)
    job.seal()
    job.join()

    encoder.write_frame.assert_called_once_with(frame, repeat=3)
    encoder.finish.assert_called_once_with()


def test_is_already_cached_false_after_joining_failed_path(config, tmp_path):
    """After joining the in-flight job, a missing file means "not cached".

    The existing same-path test asserts the join happens but never checks the
    return value.
    """
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("CachedReturnScene")
        hash_invocation = "missing_partial_hash"
        path = (
            writer.partial_movie_directory
            / f"{hash_invocation}{writer.output_spec.segment_extension}"
        )
        job = Mock(path=path)
        writer._inflight_encode_jobs.append(job)
        writer._inflight_by_path[str(path)] = job

        assert writer.is_already_cached(hash_invocation) is False
        job.join.assert_called_once_with()


def test_is_already_cached_true_when_partial_exists(config, tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("CachedReturnScene")
        hash_invocation = "present_partial_hash"
        path = (
            writer.partial_movie_directory
            / f"{hash_invocation}{writer.output_spec.segment_extension}"
        )
        path.parent.mkdir(parents=True)
        path.write_bytes(b"cached partial")

        assert writer.is_already_cached(hash_invocation) is True


def test_close_partial_movie_stream_without_open_stream_raises(config, tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("GuardScene")

        with pytest.raises(RuntimeError, match="without an open partial"):
            writer.close_partial_movie_stream()


def test_open_partial_movie_stream_without_path_raises(config, tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("GuardScene")
        writer.partial_movie_files = [None]

        with pytest.raises(RuntimeError, match="partial movie file path"):
            writer.open_partial_movie_stream(animation_index=0)


def test_open_partial_movie_stream_rejects_nested_current_segment(config, tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("GuardScene")
        writer._current_encode_job = Mock()

        with pytest.raises(RuntimeError, match="another segment is still open"):
            writer.open_partial_movie_stream(
                animation_index=1,
                file_path=tmp_path / "nested.mp4",
            )


def test_write_frame_without_open_stream_drops_frame(config, tmp_path):
    """Frames outside an open segment are ignored by the transitional scheduler."""
    with tempconfig({"media_dir": str(tmp_path)}):
        writer = _make_writer("DropFrameScene")
        assert writer._current_encode_job is None

        # Must not raise and must not create a job.
        writer.write_frame(_frame())
        assert writer._current_encode_job is None


def test_parallel_encoder_flags_digest_into_config(tmp_path):
    scene_file = tmp_path / "trivial_scene.py"
    scene_file.write_text("# never executed: --jupyter returns before rendering\n")
    cfg_file = tmp_path / "custom.cfg"
    cfg_file.write_text(
        "[CLI]\nmax_inflight_encoders = 2\nencoder_queue_size = 5\n",
    )
    runner = CliRunner()

    common_args = [str(scene_file), "--jupyter", "--config_file", str(cfg_file)]
    result = runner.invoke(
        render,
        [
            *common_args,
            "--max-inflight-encoders",
            "4",
            "--encoder-queue-size",
            "7",
        ],
        standalone_mode=False,
    )
    assert result.exit_code == 0
    with tempconfig({}):
        config.digest_args(result.return_value)
        assert config.max_inflight_encoders == 4
        assert config.encoder_queue_size == 7

    result = runner.invoke(render, common_args, standalone_mode=False)
    assert result.exit_code == 0
    with tempconfig({}):
        config.digest_args(result.return_value)
        assert config.max_inflight_encoders == 2
        assert config.encoder_queue_size == 5

    with tempconfig({}):
        assert config.max_inflight_encoders == 1
        assert config.encoder_queue_size == 8


@pytest.mark.parametrize(
    "flag",
    ["--max-inflight-encoders", "--encoder-queue-size"],
)
def test_parallel_encoder_flags_reject_non_positive(tmp_path, flag):
    scene_file = tmp_path / "trivial_scene.py"
    scene_file.write_text("# never executed: parsing fails before any render\n")
    runner = CliRunner()

    for bad_value in ["0", "-1"]:
        result = runner.invoke(render, [str(scene_file), flag, bad_value])
        assert result.exit_code == 2
        assert "Invalid value" in result.output


def test_encoder_queue_size_rejects_non_positive_programmatic_values():
    for bad_value in [0, -1]:
        with pytest.raises(ValueError, match="positive integer"):
            config.encoder_queue_size = bad_value
