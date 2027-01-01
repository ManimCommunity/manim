import numpy as np
import pytest

from manim import DEGREES, RIGHT, Camera, Circle, Square, ThreeDScene, tempconfig


def test_fixed_mobjects() -> None:
    scene = ThreeDScene()
    s = Square()
    c = Circle()
    scene.add_fixed_in_frame_mobjects(s, c)
    assert set(scene.mobjects) == {scene.light, s, c}
    assert s.is_fixed_in_frame
    assert c.is_fixed_in_frame
    scene.remove_fixed_in_frame_mobjects(s)
    assert set(scene.mobjects) == {scene.light, s, c}
    assert not s.is_fixed_in_frame
    assert c.is_fixed_in_frame
    s.shift(RIGHT)
    scene.add_fixed_orientation_mobjects(s, use_static_center_func=True)
    s.shift(RIGHT)
    assert s.has_fixed_orientation
    assert np.allclose(s._fixed_orientation.anchor(), RIGHT)
    scene.remove_fixed_orientation_mobjects(s)
    assert not s.has_fixed_orientation


def test_set_to_default_angled_camera_orientation() -> None:
    scene = ThreeDScene()

    scene.set_to_default_angled_camera_orientation(phi=45 * DEGREES)

    assert scene.camera.get_phi() == 45 * DEGREES
    assert scene.camera.get_theta() == -135 * DEGREES


def test_3d_scenes_need_a_camera_with_an_orientation() -> None:
    with pytest.raises(TypeError, match="Expected a ThreeDCamera"):
        ThreeDScene(camera_class=Camera)


@pytest.mark.parametrize("shown", [False, True])
def test_move_camera_keeps_the_frame_only_if_it_was_shown(shown: bool) -> None:
    with tempconfig({"dry_run": True}):
        scene = ThreeDScene()
        if shown:
            scene.add(scene.camera.frame)
        scene.move_camera(frame_center=(1, 0, 0), run_time=0.1)
        assert (scene.camera.frame in scene.mobjects) == shown


def test_set_camera_orientation_sets_each_setting() -> None:
    # The settings the OpenGL-only test checked, on the camera both renderers use.
    scene = ThreeDScene()
    scene.set_camera_orientation(
        phi=70 * DEGREES,
        theta=-35 * DEGREES,
        gamma=10 * DEGREES,
        zoom=0.72,
        focal_distance=12,
        frame_center=[1, 2, 0],
    )
    camera = scene.camera
    assert camera.get_phi() == pytest.approx(70 * DEGREES)
    assert camera.get_theta() == pytest.approx(-35 * DEGREES)
    assert camera.get_gamma() == pytest.approx(10 * DEGREES)
    assert camera.get_zoom() == pytest.approx(0.72)
    assert camera.get_focal_distance() == pytest.approx(12)
    np.testing.assert_allclose(camera.frame_center, [1, 2, 0])


def test_set_camera_orientation_zoom_is_absolute() -> None:
    scene = ThreeDScene()
    scene.set_camera_orientation(zoom=2)
    scene.set_camera_orientation(zoom=2)
    assert scene.camera.get_zoom() == pytest.approx(2)


def test_move_camera_interpolates_and_keeps_omitted_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from manim import AnimationGroup, linear
    from manim.animation.animation import prepare_animation

    def played():
        (*animations,), _ = play.call_args
        prepared = [prepare_animation(a) for a in animations]
        for animation in prepared:
            animation.rate_func = linear
        return AnimationGroup(*prepared, rate_func=linear)

    scene = ThreeDScene()
    start = {"phi": 40 * DEGREES, "theta": 20 * DEGREES, "gamma": -10 * DEGREES}
    target = {"phi": 65 * DEGREES, "theta": -35 * DEGREES, "gamma": 15 * DEGREES}
    scene.set_camera_orientation(**start, zoom=0.72, frame_center=[-1, 0, 0.3])
    play = Mock()
    monkeypatch.setattr(scene, "play", play)
    scene.move_camera(**target, zoom=1.5, frame_center=[1, 0.5, 0.2])
    group = played()
    group.begin()
    camera = scene.camera
    for alpha in (0, 0.25, 0.5, 1):
        group.interpolate(alpha)
        for name in ("phi", "theta", "gamma"):
            expected = (1 - alpha) * start[name] + alpha * target[name]
            assert getattr(camera, f"get_{name}")() == pytest.approx(expected)
        assert camera.get_zoom() == pytest.approx((1 - alpha) * 0.72 + alpha * 1.5)
        np.testing.assert_allclose(
            camera.frame_center,
            (1 - alpha) * np.array([-1, 0, 0.3]) + alpha * np.array([1, 0.5, 0.2]),
            atol=1e-12,
        )
    group.finish()

    # Settings not given keep their values.
    play.reset_mock()
    scene.move_camera(phi=80 * DEGREES)
    group = played()
    group.begin()
    group.interpolate(1)
    group.finish()
    assert camera.get_phi() == pytest.approx(80 * DEGREES)
    assert camera.get_theta() == pytest.approx(target["theta"])
    assert camera.get_gamma() == pytest.approx(target["gamma"])
    assert camera.get_zoom() == pytest.approx(1.5)
    np.testing.assert_allclose(camera.frame_center, [1, 0.5, 0.2])
