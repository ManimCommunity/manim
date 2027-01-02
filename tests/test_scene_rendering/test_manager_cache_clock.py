"""Real segment reuse must preserve the engine time visible to user code."""

from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pytest

from manim import RIGHT, UP, MobjectAnimation, Scene, Square, tempconfig


class TimeDriven(MobjectAnimation):
    def __init__(self, mobject, scene):
        self.scene = scene
        super().__init__(mobject, run_time=0.3)

    def interpolate_mobject(self, alpha):
        self.mobject.set_x(self.scene.time)


class TimeDrivenScene(Scene):
    def construct(self):
        for _ in range(4):
            square = Square(side_length=0.5)
            self.add(square)
            self.play(TimeDriven(square, self))
            self.remove(square)


def decoded_frames(path):
    with av.open(str(path)) as video:
        return [frame.to_ndarray(format="rgba") for frame in video.decode(video=0)]


@pytest.mark.parametrize("backend", ["cairo", "opengl"])
def test_time_dependent_cache_and_fractional_downstream_epochs(tmp_path, backend):
    with tempconfig(
        {
            "renderer": backend,
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "live_preview": False,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        cold = TimeDrivenScene()
        cold.render()
        reference = decoded_frames(cold.manager.file_writer.final_file_path)
        assert cold.time == 2
        assert len(set(cold._get_manager().animations_hashes)) == 4
        assert len(reference) == 8
        assert not np.array_equal(reference[4], reference[6])

        warm = TimeDrivenScene()
        writer = warm._get_manager().file_writer
        hits = []
        lookup = writer.is_already_cached

        def cached(key):
            result = lookup(key)
            hits.append(result)
            return result

        writer.is_already_cached = cached
        warm.render()
        assert any(hits)
        assert warm.time == cold.time
        actual = decoded_frames(writer.final_file_path)
        np.testing.assert_array_equal(actual, reference)

        with tempconfig({"disable_caching": True}):
            uncached = TimeDrivenScene()
            uncached.render()
        assert uncached.time == cold.time
        np.testing.assert_array_equal(
            decoded_frames(uncached.manager.file_writer.final_file_path), reference
        )


def test_excluded_plays_leave_later_plays_on_a_full_render_timeline(tmp_path):
    """Frames rendered under -n must equal the same frames of a full render.

    TimeDriven positions its square from scene.time, so a clock that drifted over the
    excluded plays would move every later frame.
    """
    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "live_preview": False,
            "disable_caching": True,
            "progress_bar": "none",
        }
    ):
        full = TimeDrivenScene()
        full.render()
        reference = decoded_frames(full.manager.file_writer.final_file_path)
        assert len(reference) == 8

        with tempconfig({"from_animation_number": 2, "upto_animation_number": 3}):
            partial = TimeDrivenScene()
            partial.render()
            actual = decoded_frames(partial.manager.file_writer.final_file_path)

        # Plays 0 and 1 are excluded; plays 2 and 3 supply reference frames 4 through 7.
        assert partial.time == full.time
        np.testing.assert_array_equal(actual, reference[4:])


def test_segments_rendered_under_exclusion_are_reused_by_a_full_render(
    tmp_path,
):
    """The point of the whole-frame clock: -n output is cache-compatible."""
    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "live_preview": False,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        with tempconfig({"from_animation_number": 2, "upto_animation_number": 3}):
            TimeDrivenScene().render()

        full = TimeDrivenScene()
        writer = full._get_manager().file_writer
        hits = {}
        lookup = writer.is_already_cached

        def cached(key):
            result = lookup(key)
            hits[len(hits)] = result
            return result

        writer.is_already_cached = cached
        full.render()
        # Plays 2 and 3 were rendered by the excluded run and must now be reused.
        assert hits[2]
        assert hits[3]


def test_still_output_ends_on_the_full_render_clock(tmp_path):
    """-s excludes every play, so its clock is pure shortcut arithmetic."""
    with tempconfig(
        {
            "renderer": "cairo",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "live_preview": False,
            "disable_caching": True,
            "progress_bar": "none",
        }
    ):
        with tempconfig({"format": "mp4"}):
            full = TimeDrivenScene()
            full.render()
        with tempconfig({"save_last_frame": True}):
            still = TimeDrivenScene()
            still.render()
            assert still.manager.file_writer.output_spec.is_still

    # Every play is excluded here, so this is the pure shortcut clock: four run_time=0.3
    # plays at 4 fps consume two frames each. Before the fix it accumulated 4 * 0.3.
    assert still.time == full.time == 2


def test_stopped_events_do_not_reuse_an_unknown_cached_span(monkeypatch):
    with tempconfig(
        {
            "renderer": "cairo",
            "format": "none",
            "frame_rate": 4,
            "pixel_width": 32,
            "pixel_height": 16,
            "live_preview": False,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        scene = Scene()
        with scene._get_manager() as manager:
            lookup = Mock(
                side_effect=AssertionError("stop span is not in cache metadata")
            )
            monkeypatch.setattr(manager.file_writer, "is_already_cached", lookup)
            scene.wait(1, stop_condition=lambda: scene.time >= 0.5)
            assert scene.time == 0.5
            lookup.assert_not_called()


class _SplitPlay(Scene):
    split = False

    def construct(self):
        square = Square()
        if self.split:
            self.add(square)
            self.play(square.animate.shift(0.5 * RIGHT), run_time=0.25)
            self.play(square.animate.shift(0.5 * RIGHT), run_time=0.25)
        else:
            self.add(square)
            self.play(square.animate.shift(RIGHT), run_time=0.5)
        self.play(square.animate.shift(UP), run_time=0.5)


def test_fixed_orientation_cache_tracks_the_group_being_followed(
    tmp_path: Path,
) -> None:
    from manim import DEGREES, LEFT, Dot, Group, ThreeDScene

    class Label(ThreeDScene):
        follow_left = True

        def construct(self) -> None:
            self.set_camera_orientation(phi=55 * DEGREES, theta=20 * DEGREES)
            label = Square(fill_opacity=1)
            left, right = Dot(4 * LEFT), Dot(4 * RIGHT)
            self.add(label, left, right)
            # Same three scene roots, but the label follows a different center.
            other = left if self.follow_left else right
            Group(label, other).fix_orientation()
            other.unfix_orientation()
            self.wait(1)

    def render(left: bool) -> np.ndarray:
        scene = Label()
        scene.follow_left = left
        scene.render()
        return decoded_frames(scene._get_manager().file_writer.final_file_path)[0]

    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 128,
            "pixel_height": 72,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        left = render(True)
        right = render(False)
        with tempconfig({"disable_caching": True}):
            reference = render(False)
    assert not np.array_equal(left, reference)
    np.testing.assert_array_equal(right, reference)


def test_plays_at_the_same_time_reuse_segments_whatever_came_before(tmp_path):
    with tempconfig(
        {
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        first = _SplitPlay()
        first.render()
        second = _SplitPlay()
        second.split = True
        second.render()
    # The last play starts at the same time, after one play or after two.
    assert (
        first._get_manager().animations_hashes[-1]
        == second._get_manager().animations_hashes[-1]
    )


def test_repeating_a_different_paint_changes_the_cached_movie(tmp_path: Path) -> None:
    from manim import BLUE, RED

    class Palette(Scene):
        last = RED

        def construct(self) -> None:
            for i, color in enumerate((RED, BLUE, self.last)):
                self.add(
                    Square(fill_opacity=1).set_fill(color).shift((i - 1) * 3 * RIGHT)
                )
            self.wait(1)

    def render(blue: bool) -> np.ndarray:
        scene = Palette()
        scene.last = BLUE if blue else RED
        scene.render()
        return decoded_frames(scene._get_manager().file_writer.final_file_path)[0]

    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        red = render(False)
        blue = render(True)
        with tempconfig({"disable_caching": True}):
            reference = render(True)
    assert not np.array_equal(red, reference)
    np.testing.assert_array_equal(blue, reference)


def test_a_scene_updater_can_change_the_movie(tmp_path: Path) -> None:
    class MovingSquare(Scene):
        direction = 1

        def construct(self) -> None:
            square = Square(fill_opacity=1)
            self.add(square)
            self.add_updater(lambda dt: square.shift(self.direction * 3 * dt * RIGHT))
            self.wait(1)

    def render(direction: int) -> np.ndarray:
        scene = MovingSquare()
        scene.direction = direction
        scene.render()
        return decoded_frames(scene._get_manager().file_writer.final_file_path)[-1]

    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        right = render(1)
        left = render(-1)
        with tempconfig({"disable_caching": True}):
            reference = render(-1)
    assert not np.array_equal(right, reference)
    np.testing.assert_array_equal(left, reference)


def test_plays_cached_under_another_drawing_version_are_not_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raising the drawing version makes earlier movies stale."""
    import manim._run.cache as cache_module

    def run():
        scene = TimeDrivenScene()
        writer = scene._get_manager().file_writer
        hits = []
        lookup = writer.is_already_cached

        def cached(key):
            result = lookup(key)
            hits.append(result)
            return result

        writer.is_already_cached = cached
        scene.render()
        return hits

    with tempconfig(
        {
            "renderer": "cairo",
            "format": "mp4",
            "media_dir": str(tmp_path),
            "frame_rate": 4,
            "pixel_width": 64,
            "pixel_height": 32,
            "live_preview": False,
            "disable_caching": False,
            "progress_bar": "none",
        }
    ):
        assert not any(run())
        assert all(run())
        monkeypatch.setattr(
            cache_module, "_DRAWING_VERSION", cache_module._DRAWING_VERSION + 1
        )
        assert not any(run())
