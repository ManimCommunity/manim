"""Every play steps through all of its frames; listeners decide what is drawn."""

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from manim import LEFT, RIGHT, Dot, Manager, Scene, Square, tempconfig
from manim._run import listeners
from manim.renderer.cairo.renderer import CairoRenderer

SETTINGS = {
    "renderer": "cairo",
    "format": "none",
    "frame_rate": 4,
    "pixel_width": 32,
    "pixel_height": 16,
    "disable_caching": True,
    "progress_bar": "none",
}


class Stateful(Scene):
    """An updater whose result depends on how often it runs."""

    def construct(self):
        self.calls = 0

        def count(mobject, dt):
            self.calls += 1
            mobject.shift(dt * RIGHT)

        self.dot = Dot().add_updater(count)
        self.add(self.dot)
        self.next_section("intro", skip_animations=self.skip_intro)
        square = Square()
        self.add(square)
        self.play(square.animate.shift([0, 1, 0]), run_time=1)
        self.wait(0.5, frozen_frame=False)
        self.next_section("main")
        square = Square()
        self.add(square)
        self.play(square.animate.shift([0, -1, 0]), run_time=1)


@pytest.mark.parametrize(
    "skip",
    [
        {"section": True},
        {"config": {"from_animation_number": 2}},
        {"config": {"save_last_frame": True}},
    ],
    ids=["skipped section", "-n", "-s"],
)
def test_skipped_plays_reach_the_state_of_a_full_render(skip, tmp_path):
    settings = {**SETTINGS, "media_dir": str(tmp_path)}
    with tempconfig(settings):
        full = Stateful()
        full.skip_intro = False
        Manager(full).render()
    with tempconfig({**settings, **skip.get("config", {})}):
        skipped = Stateful()
        skipped.skip_intro = skip.get("section", False)
        Manager(skipped).render()
    assert skipped.calls == full.calls
    assert skipped.dot.get_center() == pytest.approx(full.dot.get_center())
    assert skipped.time == full.time


def test_a_frozen_wait_shows_no_progress_bar(tmp_path):
    class Frozen(Scene):
        def construct(self):
            self.wait(1, frozen_frame=True)

    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        scene = Frozen()
        with patch.object(listeners, "tqdm") as bar:
            Manager(scene).render()
    bar.assert_not_called()


def test_the_final_state_is_drawn_after_a_skipped_render(tmp_path):
    class Moves(Scene):
        def construct(self):
            self.add(Square(fill_opacity=1).shift(3 * RIGHT))
            square = Square(fill_opacity=1)
            self.add(square)
            self.play(square.animate.shift(3 * LEFT), run_time=0.5)

    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        drawn = Moves(skip_animations=True)
        with drawn._get_manager():
            drawn.render()
            image = np.asarray(drawn.get_image())
        expected = Moves()
        with expected._get_manager():
            expected.render()
            final = np.asarray(expected.get_image())
    np.testing.assert_array_equal(image, final)


def test_each_frame_is_drawn_once_for_all_listeners(tmp_path):
    with tempconfig({**SETTINGS, "format": "png_sequence", "media_dir": str(tmp_path)}):
        scene = Stateful()
        scene.skip_intro = False
        with patch.object(
            CairoRenderer, "render", autospec=True, side_effect=CairoRenderer.render
        ) as render:
            Manager(scene).render()
    # 1 s + 0.5 s + 1 s at 4 fps; the encoder and the preview share each drawing.
    assert render.call_count == 4 + 2 + 4


def test_frames_are_not_drawn_when_nothing_takes_them(tmp_path: Path) -> None:
    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        scene = Stateful()
        scene.skip_intro = False
        with patch.object(
            CairoRenderer, "render", autospec=True, side_effect=CairoRenderer.render
        ) as render:
            Manager(scene).render()
    render.assert_not_called()


def test_a_failed_play_closes_its_progress_bar(tmp_path):
    from manim import MobjectAnimation

    class FailsHalfway(MobjectAnimation):
        def interpolate_mobject(self, alpha):
            if alpha > 0.5:
                raise RuntimeError("failed halfway")

    class Fails(Scene):
        def construct(self):
            with pytest.raises(RuntimeError, match="failed halfway"):
                self.play(FailsHalfway(Square()), run_time=1)

    bars = []
    original = listeners.tqdm

    def progression(*args, **kwargs):
        bar = original(*args, **kwargs)
        bar.close = Mock(wraps=bar.close)
        bars.append(bar)
        return bar

    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        scene = Fails()
        with patch.object(listeners, "tqdm", progression):
            Manager(scene).render()
    [bar] = bars
    bar.close.assert_called_once_with()


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize(("duration", "frames"), [(0.3, 8), (0.28, 7), (0.01, 1)])
def test_a_wait_lasts_the_same_number_of_frames_frozen_or_not(
    tmp_path, frozen, duration, frames
):
    class Waits(Scene):
        def construct(self):
            self.add(Dot())
            self.wait(duration, frozen_frame=frozen)

    with tempconfig({**SETTINGS, "frame_rate": 25, "media_dir": str(tmp_path)}):
        scene = Waits()
        scene.render()
    assert scene.time == pytest.approx(frames / 25)


@pytest.mark.parametrize("with_updater", [False, True])
def test_skipped_plays_step_only_when_something_runs_per_frame(
    tmp_path, monkeypatch, with_updater
):
    class Moves(Scene):
        def construct(self):
            square = Square()
            if with_updater:
                square.add_updater(lambda mobject, dt: None)
            self.add(square)
            self.play(square.animate.shift(RIGHT).rotate(1), run_time=1)
            self.square = square

    steps = []
    update = Scene.update_to_time
    monkeypatch.setattr(
        Scene, "update_to_time", lambda scene, t: steps.append(t) or update(scene, t)
    )
    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        full = Moves()
        Manager(full).render()
        steps.clear()
        with tempconfig({"save_last_frame": True}):
            skipped = Moves()
            Manager(skipped).render()
    assert len(steps) == (4 if with_updater else 1)
    np.testing.assert_allclose(skipped.square.points, full.square.points)
    assert skipped.time == full.time


@pytest.mark.parametrize("skip", [False, True])
def test_a_progress_bar_counts_the_frames_of_its_play(tmp_path, skip):
    # 0.3 s at 10 fps: 3 frames, whether stepped through or skipped to the end.
    bars = []
    original = listeners.tqdm

    def progression(*args, **kwargs):
        bars.append(original(*args, **kwargs))
        return bars[-1]

    class Plays(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.play(square.animate.shift(RIGHT), run_time=0.3)

    # A disabled bar does not count, so show it.
    settings = {**SETTINGS, "frame_rate": 10, "progress_bar": "display"}
    with (
        tempconfig({**settings, "media_dir": str(tmp_path)}),
        patch.object(listeners, "tqdm", progression),
    ):
        Manager(Plays(skip_animations=skip)).render()
    [bar] = bars
    assert (bar.total, bar.n) == (3, 3)


def test_a_cached_play_is_known_as_not_drawn_before_any_listener(tmp_path):
    # Whether a play is drawn used to be decided by the encoder, which marked a
    # cached play by setting manager.skip_animations; listeners before it saw the
    # play as drawn. Now the play says so itself, before the listeners hear of it.
    from manim._run.loop import _RunListener

    seen = []

    class First(_RunListener):
        def __init__(self, manager):
            self.manager = manager

        def play_started(self, play):
            seen.append(self.manager.skip_animations)

    class Once(Scene):
        def construct(self):
            square = Square()
            self.add(square)
            self.play(square.animate.shift(RIGHT), run_time=0.5)

    settings = {**SETTINGS, "format": "mp4", "disable_caching": False}
    with tempconfig({**settings, "media_dir": str(tmp_path)}):
        Manager(Once()).render()  # fills the cache
        manager = Manager(Once())
        loop = manager._loop
        loop.listeners = (First(manager), *loop.listeners)
        manager.render()
    assert seen == [True]


def test_get_time_progression_is_deprecated(manim_caplog):
    with tempconfig(SETTINGS):
        bar = Scene().get_time_progression(1, "x")
    assert "get_time_progression has been deprecated" in manim_caplog.text
    assert bar.total == 4  # 1 s at 4 fps, as before


def test_a_play_during_another_play_is_rejected(tmp_path):
    class Nested(Scene):
        def construct(self):
            self.add(Dot().add_updater(lambda mobject: self.wait(0.25)))
            self.wait(0.5, frozen_frame=False)

    with tempconfig({**SETTINGS, "media_dir": str(tmp_path)}):
        scene = Nested()
        with pytest.raises(RuntimeError, match="during another play or wait call"):
            Manager(scene).render()
        # The guard resets, so the scene's state stays usable for inspection.
        assert scene.manager._run_loop._playing is False
