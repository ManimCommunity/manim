"""Mobjects representing raster images."""

from __future__ import annotations

__all__ = ["AbstractImageMobject", "ImageMobject", "ImageMobjectFromCamera"]

import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from PIL.Image import Resampling

from manim.mobject.geometry.shape_matchers import SurroundingRectangle

from ..._config import config
from ...constants import *
from ...mobject.mobject import Mobject
from ...utils.bezier import interpolate
from ...utils.color import (
    WHITE,
    YELLOW_C,
    ManimColor,
    ParsableManimColor,
    color_to_int_rgb,
)
from ...utils.images import change_to_rgba_array, get_full_raster_image_path
from ...utils.versioned_fields import ArrayField, Field

__all__ = ["ImageMobject", "ImageMobjectFromCamera"]

if TYPE_CHECKING:
    from typing import Self

    import numpy.typing as npt

    from manim.renderer.cairo.camera import Camera
    from manim.typing import PixelArray, StrPath


def _validate_resampling_algorithm(resampling_algorithm: int) -> None:
    if resampling_algorithm not in RESAMPLING_ALGORITHMS.values():
        raise ValueError(
            "resampling_algorithm has to be an int, one of the values defined in "
            "RESAMPLING_ALGORITHMS or a Pillow resampling filter constant. "
            "Available algorithms: 'bicubic' (or 'cubic'), 'nearest' (or 'none'), "
            "'bilinear' (or 'linear').",
        )


class AbstractImageMobject(Mobject):
    """
    Automatically filters out black pixels

    Parameters
    ----------
    scale_to_resolution
        At this resolution the image is placed pixel by pixel onto the screen, so it
        will look the sharpest and best.
        This is a custom parameter of ImageMobject so that rendering a scene with
        e.g. the ``--quality low`` or ``--quality medium`` flag for faster rendering
        won't effect the position of the image on the screen.
    """

    resampling_algorithm: Field[Resampling] = Field()
    # Subclasses compute their pixels in get_pixel_array().
    _drawn_from_fields = False
    _snapshot_methods = ("get_pixel_array",)

    def __init__(
        self,
        scale_to_resolution: int,
        pixel_array_dtype: str = "uint8",
        resampling_algorithm: Resampling = Resampling.BICUBIC,
        **kwargs: Any,
    ) -> None:
        self.pixel_array_dtype = pixel_array_dtype
        self.scale_to_resolution = scale_to_resolution
        self.set_resampling_algorithm(resampling_algorithm)
        super().__init__(**kwargs)

    def get_pixel_array(self) -> PixelArray:
        raise NotImplementedError()

    def set_color(
        self,
        color: ParsableManimColor = YELLOW_C,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        # Likely to be implemented in subclasses, but no obligation
        raise NotImplementedError()

    def set_resampling_algorithm(self, resampling_algorithm: Resampling | int) -> Self:
        """
        Sets the interpolation method for upscaling the image. By default the image is
        interpolated using bicubic algorithm. This method lets you change it.
        Interpolation is done internally using Pillow, and the function besides the
        string constants describing the algorithm accepts the Pillow integer constants.

        Parameters
        ----------
        resampling_algorithm
            An integer constant described in the Pillow library,
            or one from the RESAMPLING_ALGORITHMS global dictionary,
            under the following keys:

            * 'bicubic' or 'cubic'
            * 'nearest' or 'none'
            * 'box'
            * 'bilinear' or 'linear'
            * 'hamming'
            * 'lanczos' or 'antialias'
        """
        _validate_resampling_algorithm(resampling_algorithm)
        # Stored as the enum, which renderers expect (``0`` and
        # ``Resampling.NEAREST`` are equal).
        self.resampling_algorithm = Resampling(resampling_algorithm)
        return self

    def reset_points(self) -> Self:
        """Sets :attr:`points` to be the four image corners."""
        self.points = np.array(
            [
                UP + LEFT,
                UP + RIGHT,
                DOWN + LEFT,
                DOWN + RIGHT,
            ],
        )
        self.center()
        h, w = self.get_pixel_array().shape[:2]
        if self.scale_to_resolution:
            height = h / self.scale_to_resolution * config["frame_height"]
        else:
            height = 3
        self.stretch_to_fit_height(height)
        self.stretch_to_fit_width(height * w / h)
        return self


class ImageMobject(AbstractImageMobject):
    """Displays an Image from a numpy array or a file.

    Parameters
    ----------
    scale_to_resolution
        At this resolution the image is placed pixel by pixel onto the screen, so it
        will look the sharpest and best.
        This is a custom parameter of ImageMobject so that rendering a scene with
        e.g. the ``--quality low`` or ``--quality medium`` flag for faster rendering
        won't effect the position of the image on the screen.


    Example
    -------
    .. manim:: ImageFromArray
        :save_last_frame:

        class ImageFromArray(Scene):
            def construct(self):
                image = ImageMobject(np.uint8([[0, 100, 30, 200],
                                               [255, 0, 5, 33]]))
                image.height = 7
                self.add(image)


    Changing interpolation style:

    .. manim:: ImageInterpolationEx
        :save_last_frame:

        class ImageInterpolationEx(Scene):
            def construct(self):
                img = ImageMobject(np.uint8([[63, 0, 0, 0],
                                                [0, 127, 0, 0],
                                                [0, 0, 191, 0],
                                                [0, 0, 0, 255]
                                                ]))

                img.height = 3

                group = Group()
                algorithm_texts = ["nearest", "linear", "cubic"]
                for algorithm_text in algorithm_texts:
                    algorithm = RESAMPLING_ALGORITHMS[algorithm_text]
                    img_copy = img.copy().set_resampling_algorithm(algorithm)
                    img_copy.add(Text(algorithm_text).scale(0.5).next_to(img_copy, UP))
                    group.add(img_copy)

                group.arrange()
                self.add(group)
    """

    pixel_array: ArrayField[PixelArray] = ArrayField()
    _drawn_from_fields = True

    def __init__(
        self,
        filename_or_array: StrPath | npt.NDArray,
        scale_to_resolution: int = QUALITIES[DEFAULT_QUALITY]["pixel_height"],
        invert: bool = False,
        image_mode: str = "RGBA",
        **kwargs: Any,
    ) -> None:
        self.fill_opacity: float = 1
        self.stroke_opacity: float = 1
        self.invert_image = invert
        self.image_mode = image_mode
        if isinstance(filename_or_array, (str, pathlib.PurePath)):
            path = get_full_raster_image_path(filename_or_array)
            image = Image.open(path).convert(self.image_mode)
            self.pixel_array = np.array(image)
            self.path = path
        else:
            self.pixel_array = np.array(filename_or_array)
        self.pixel_array_dtype = kwargs.get("pixel_array_dtype", "uint8")
        self.pixel_array = change_to_rgba_array(
            self.pixel_array, self.pixel_array_dtype
        )
        if self.invert_image:
            pixels = self.pixel_array.copy()
            pixels[:, :, :3] = np.iinfo(self.pixel_array_dtype).max - pixels[:, :, :3]
            self.pixel_array = pixels
        self.orig_alpha_pixel_array = self.pixel_array[:, :, 3].copy()
        super().__init__(scale_to_resolution, **kwargs)

    def get_pixel_array(self) -> PixelArray:
        """A simple getter method."""
        return self.pixel_array

    def set_color(
        self,
        color: ParsableManimColor = YELLOW_C,
        alpha: Any = None,
        family: bool = True,
    ) -> Self:
        rgb = color_to_int_rgb(color)
        pixels = self.pixel_array.copy()
        pixels[:, :, :3] = rgb
        if alpha is not None:
            pixels[:, :, 3] = int(255 * alpha)
        self.pixel_array = pixels
        for submob in self.submobjects:
            submob.set_color(color, alpha, family)
        self.color = ManimColor(color)
        return self

    def set_opacity(self, alpha: float, family: bool = True) -> Self:
        """Sets the image's opacity.

        Parameters
        ----------
        alpha
            The alpha value of the object, 1 being opaque and 0 being
            transparent.
        family
            Whether images among the submobjects take it too.
        """
        pixels = self.pixel_array.copy()
        pixels[:, :, 3] = self.orig_alpha_pixel_array * alpha
        self.pixel_array = pixels
        self.stroke_opacity = alpha
        if family:
            for mob in self.get_family()[1:]:
                if hasattr(type(mob), "set_opacity"):
                    mob.set_opacity(alpha, family=False)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        """Sets the image's opacity using a 1 - alpha relationship.

        Parameters
        ----------
        darkness
            The alpha value of the object, 1 being transparent and 0 being
            opaque.
        family
            Whether the submobjects of the ImageMobject should be affected.
        """
        self.set_opacity(1 - darkness, family=False)
        super().fade(darkness, family)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        """Interpolates the array of pixel color values from one ImageMobject
        into an array of equal size in the target ImageMobject.

        Parameters
        ----------
        mobject1
            The ImageMobject to transform from.

        mobject2
            The ImageMobject to transform into.

        alpha
            Used to track the lerp relationship. Not opacity related.
        """
        assert isinstance(mobject1, ImageMobject)
        assert isinstance(mobject2, ImageMobject)
        assert mobject1.pixel_array.shape == mobject2.pixel_array.shape, (
            f"Mobject pixel array shapes incompatible for interpolation.\n"
            f"Mobject 1 ({mobject1}) : {mobject1.pixel_array.shape}\n"
            f"Mobject 2 ({mobject2}) : {mobject2.pixel_array.shape}"
        )
        self.fill_opacity = interpolate(
            mobject1.fill_opacity,
            mobject2.fill_opacity,
            alpha,
        )
        self.stroke_opacity = interpolate(
            mobject1.stroke_opacity,
            mobject2.stroke_opacity,
            alpha,
        )
        self.pixel_array = interpolate(
            mobject1.pixel_array,
            mobject2.pixel_array,
            alpha,
        ).astype(self.pixel_array_dtype)
        return self

    def get_style(self) -> dict[str, Any]:
        return {
            "fill_color": ManimColor(self.color.to_rgb()).to_hex(),
            "fill_opacity": self.fill_opacity,
        }


class ImageMobjectFromCamera(Mobject):
    """Where the view of another camera is shown in the scene.

    The mobject is a rectangle with sampling settings; when a frame is drawn, the
    renderer draws the view of :attr:`camera` and shows it in this rectangle. It
    holds no pixels of its own, which is why it is not an
    :class:`AbstractImageMobject`: those are images with a pixel array, which
    every frame shows as it is.
    """

    def __init__(
        self,
        camera: Camera,
        default_display_frame_config: dict[str, Any] | None = None,
        resampling_algorithm: Resampling = Resampling.BICUBIC,
        **kwargs: Any,
    ) -> None:
        self.camera = camera
        if default_display_frame_config is None:
            default_display_frame_config = {
                "stroke_width": 3,
                "stroke_color": WHITE,
                "buff": 0,
            }
        self.default_display_frame_config = default_display_frame_config
        self.set_resampling_algorithm(resampling_algorithm)
        super().__init__(**kwargs)

    def __deepcopy__(self, clone_from_id: dict[int, Any]) -> Self:
        # A copy shows the same camera's view: it must share the camera instead
        # of holding an unregistered clone that the renderer never draws.
        clone_from_id.setdefault(id(self.camera), self.camera)
        return super().__deepcopy__(clone_from_id)

    def reset_points(self) -> Self:
        """Set the view geometry from the source camera's logical aspect ratio."""
        self.points = np.array(
            [
                UP + LEFT,
                UP + RIGHT,
                DOWN + LEFT,
                DOWN + RIGHT,
            ],
        )
        self.center()
        self.stretch_to_fit_height(3)
        self.stretch_to_fit_width(
            self.height * self.camera.frame_width / self.camera.frame_height,
        )
        return self

    def set_resampling_algorithm(self, resampling_algorithm: Resampling | int) -> Self:
        """Set the Pillow sampling algorithm used when compositing the view."""
        _validate_resampling_algorithm(resampling_algorithm)
        # Stored as the enum, which renderers expect (``0`` and
        # ``Resampling.NEAREST`` are equal).
        self.resampling_algorithm = Resampling(resampling_algorithm)
        return self

    def add_display_frame(self, **kwargs: Any) -> Self:
        config = dict(self.default_display_frame_config)
        config.update(kwargs)
        self.display_frame = SurroundingRectangle(self, **config)
        self.add(self.display_frame)
        return self

    def interpolate_color(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
    ) -> Self:
        """Keep renderer-supplied camera pixels independent of mobject styling."""
        return self
