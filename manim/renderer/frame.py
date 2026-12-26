"""What a renderer is given for one frame of a scene, made from the scene's mobjects
and camera.

The :class:`FrameBuilder` is the only place that reads mobjects and cameras for
drawing: renderers get the render snapshots and :class:`.RenderConfig` it makes, and
nothing else (see :class:`.Renderer`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from manim.camera import MultiCamera
from manim.constants import DEFAULT_AMBIENT_LIGHT
from manim.mobject.light import PointLight
from manim.mobject.types.image_mobject import ImageMobjectFromCamera
from manim.renderer._lighting import srgb_to_linear
from manim.renderer.extract import Extractor
from manim.renderer.protocol import CameraView, LightState, RenderConfig
from manim.renderer.snapshot import RCameraView
from manim.utils.family import extract_mobject_family_members

if TYPE_CHECKING:
    from manim.camera import Camera
    from manim.mobject.mobject import Mobject
    from manim.renderer.snapshot import MobjectUid, RNode

__all__ = ["FrameBuilder"]


class FrameBuilder:
    """Makes the render snapshots and :class:`.RenderConfig` of frames.

    It keeps an :class:`.Extractor`, so that mobjects that did not change since the
    previous frame cost little; one builder serves all frames of a scene.

    Parameters
    ----------
    pixel_width, pixel_height
        The size of the frames in pixels.
    """

    def __init__(self, pixel_width: int, pixel_height: int) -> None:
        self.pixel_width = int(pixel_width)
        self.pixel_height = int(pixel_height)
        self._extractor = Extractor()

    def build(
        self,
        camera: Camera,
        mobjects: Iterable[Mobject],
        ambient_light: float = DEFAULT_AMBIENT_LIGHT,
    ) -> tuple[list[RNode], RenderConfig]:
        """The snapshots of ``mobjects`` (with their families) in drawing order, and
        the configuration of a frame that ``camera`` shows.

        The frame's lights are the :class:`.PointLight` instances in the families
        of ``mobjects``, in family order; ``ambient_light`` is the intensity of the
        white light that reaches every surface (by default a scene's,
        :data:`~.DEFAULT_AMBIENT_LIGHT`). Camera views get the same lights.
        """
        mobjects = list(mobjects)
        light_states = self._light_states(mobjects)
        ambient = (max(0.0, float(ambient_light)),) * 3
        views: tuple[CameraView, ...] = ()
        # The view each camera's pictures come from: copies of a view show it.
        sources: dict[int, MobjectUid] = {}
        if isinstance(camera, MultiCamera):
            for view in camera.image_mobjects_from_cameras:
                sources.setdefault(id(view.camera), view.uid)
            views = tuple(
                self._view(camera, view, mobjects, sources, light_states, ambient)
                for view in camera.image_mobjects_from_cameras
            )
        nodes = _shown_views(self.nodes(camera, mobjects), sources, mobjects)
        return nodes, self.config(
            camera,
            (self.pixel_width, self.pixel_height),
            camera_views=views,
            lights=light_states,
            ambient=ambient,
        )

    @staticmethod
    def _light_states(mobjects: Sequence[Mobject]) -> tuple[LightState, ...]:
        found: list[PointLight] = []
        for light in extract_mobject_family_members(mobjects):
            if isinstance(light, PointLight) and light not in found:
                found.append(light)
        states = []
        for light in found:
            r, g, b = srgb_to_linear(light.light_color.to_rgb())
            states.append(
                LightState(
                    position=np.array(light.position, dtype=float),
                    rgb=(float(r), float(g), float(b)),
                    intensity=float(light.intensity),
                )
            )
        return tuple(states)

    def nodes(
        self,
        camera: Camera,
        mobjects: Iterable[Mobject],
        excluded_mobjects: Iterable[Mobject] = (),
    ) -> list[RNode]:
        """The snapshots ``camera`` shows, in drawing order: family order, stably
        sorted by z-index unless the camera says otherwise, and mobjects fixed in
        the frame after all others (they have no place in the scene's depth).
        Renderers that paint far to near sort the others by depth themselves.
        """
        nodes = self._extractor.extract(
            mobjects,
            use_z_index=camera.use_z_index,
            excluded_mobjects=excluded_mobjects,
        )
        return [node for node in nodes if not node.is_fixed_in_frame] + [
            node for node in nodes if node.is_fixed_in_frame
        ]

    def config(
        self,
        camera: Camera,
        pixel_size: tuple[int, int],
        camera_views: tuple[CameraView, ...] = (),
        lights: tuple[LightState, ...] = (),
        ambient: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> RenderConfig:
        """The configuration of a picture of ``pixel_size`` that ``camera`` shows,
        lit by ``lights`` and ``ambient`` (see :attr:`.RenderConfig.lights`); its
        reference size is that of the builder's frames.
        """
        pixel_width, pixel_height = pixel_size
        return RenderConfig(
            pixel_width=pixel_width,
            pixel_height=pixel_height,
            background_color=camera.background_color,
            background_opacity=camera.background_opacity,
            camera=camera.state(),
            reference_pixel_size=(self.pixel_width, self.pixel_height),
            background_image=camera.background_image,
            camera_views=camera_views,
            lights=lights,
            ambient=ambient,
        )

    def _view(
        self,
        camera: Camera,
        view: ImageMobjectFromCamera,
        mobjects: Sequence[Mobject],
        sources: dict[int, MobjectUid],
        lights: tuple[LightState, ...],
        ambient: tuple[float, float, float],
    ) -> CameraView:
        # The picture has the resolution the view has in the frame.
        pixel_width = max(1, int(self.pixel_width * view.width / camera.frame_width))
        pixel_height = max(
            1, int(self.pixel_height * view.height / camera.frame_height)
        )
        view_camera = view.camera
        nodes = self.nodes(view_camera, mobjects, excluded_mobjects=[view])
        return CameraView(
            uid=view.uid,
            config=self.config(
                view_camera,
                (pixel_width, pixel_height),
                lights=lights,
                ambient=ambient,
            ),
            # A view does not show itself.
            nodes=_shown_views(nodes, sources, mobjects),
        )


def _shown_views(
    nodes: list[RNode], sources: dict[int, MobjectUid], mobjects: Sequence[Mobject]
) -> list[RNode]:
    """``nodes``, with each camera view node showing the picture of the view of its
    camera in ``sources`` (camera id to view uid): a copy of a view shows the view's
    picture.
    """
    if not any(isinstance(node.payload, RCameraView) for node in nodes):
        return nodes
    cameras = {
        member.uid: id(member.camera)
        for mobject in mobjects
        for member in mobject.get_family()
        if isinstance(member, ImageMobjectFromCamera)
    }
    shown: list[RNode] = []
    for node in nodes:
        payload = node.payload
        if isinstance(payload, RCameraView):
            source = sources.get(cameras.get(node.uid, -1), payload.view_uid)
            if source != payload.view_uid:
                node = node._replace(payload=payload._replace(view_uid=source))
        shown.append(node)
    return shown
