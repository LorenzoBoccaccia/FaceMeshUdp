"""Image regions around a face, and the model inputs cut from them.

Follows the region conventions of MediaPipe's face landmarker (Apache-2.0), and shows the landmark
model every face as if the camera were aimed at it, so that where a face stands in the image does
not alter what is measured of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

ImageSize = Tuple[int, int]

VERTICAL_FOV_DEG = 63.0


def focal_length_px(image_size: ImageSize) -> float:
    """Focal length of the camera the images are taken to come from, in pixels."""
    return 0.5 * image_size[1] / math.tan(0.5 * math.radians(VERTICAL_FOV_DEG))


def _normalize_radians(angle: float) -> float:
    return angle - 2.0 * math.pi * math.floor((angle + math.pi) / (2.0 * math.pi))


@dataclass(frozen=True)
class FaceCrop:
    """Model input cut from an image region, with the map from its normalized coordinates back to the image.

    z_scale is the width of the crop in image-normalized units, the scale of landmark depth.
    """

    blob: np.ndarray
    matrix: np.ndarray
    z_scale: float

    def to_image(self, points: np.ndarray) -> np.ndarray:
        """Image-normalized positions of points given in crop-normalized coordinates."""
        projected = points @ self.matrix[:, :2].T + self.matrix[:, 2]
        return projected[:, :2] / projected[:, 2:]


@dataclass(frozen=True)
class FaceRegion:
    """Rotated rectangle around a face, normalized to the image it lies in."""

    x_center: float
    y_center: float
    width: float
    height: float
    rotation: float = 0.0

    @classmethod
    def whole_image(cls) -> FaceRegion:
        return cls(0.5, 0.5, 1.0, 1.0)

    @classmethod
    def from_box(
        cls,
        box_min: np.ndarray,
        box_max: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        image_size: ImageSize,
    ) -> FaceRegion:
        """The box, turned so that the direction from start to end lies along the region's width."""
        width, height = image_size
        dx = (end[0] - start[0]) * width
        dy = (end[1] - start[1]) * height
        return cls(
            float(box_min[0] + box_max[0]) / 2.0,
            float(box_min[1] + box_max[1]) / 2.0,
            float(box_max[0] - box_min[0]),
            float(box_max[1] - box_min[1]),
            _normalize_radians(-math.atan2(-dy, dx)),
        )

    def scaled(self, scale: float, image_size: ImageSize, square: bool = False) -> FaceRegion:
        """The region grown by scale, first squared on its longer side in pixels when asked."""
        width, height = self.width, self.height
        if square:
            long_side = max(width * image_size[0], height * image_size[1])
            width = long_side / image_size[0]
            height = long_side / image_size[1]
        return FaceRegion(self.x_center, self.y_center, width * scale, height * scale, self.rotation)

    def crop(
        self,
        image: np.ndarray,
        size: int,
        value_range: Tuple[float, float],
        border: int,
        keep_aspect: bool = False,
    ) -> FaceCrop:
        """Square model input of the region as it lies in the image, its pixels mapped linearly onto value_range."""
        cos, sin = math.cos(self.rotation), math.sin(self.rotation)
        return self._sample(
            image,
            np.array([cos, sin, 0.0]),
            np.array([-sin, cos, 0.0]),
            size,
            value_range,
            border,
            keep_aspect,
        )

    def crop_face_on(
        self,
        image: np.ndarray,
        size: int,
        value_range: Tuple[float, float],
        border: int,
    ) -> FaceCrop:
        """Square model input of the region as a camera aimed at its centre would see it.

        A face away from the image centre is stretched by the perspective of the image, which the
        models would mistake for a turn of the head.
        """
        sight = self._center_ray((image.shape[1], image.shape[0]))
        sight /= np.linalg.norm(sight)
        across = np.array([math.cos(self.rotation), math.sin(self.rotation), 0.0])
        across -= (across @ sight) * sight
        across /= np.linalg.norm(across)
        return self._sample(image, across, np.cross(sight, across), size, value_range, border, False)

    def _center_ray(self, image_size: ImageSize) -> np.ndarray:
        width, height = image_size
        return np.array(
            [
                (self.x_center - 0.5) * width,
                (self.y_center - 0.5) * height,
                focal_length_px(image_size),
            ]
        )

    def _sample(
        self,
        image: np.ndarray,
        across: np.ndarray,
        down: np.ndarray,
        size: int,
        value_range: Tuple[float, float],
        border: int,
        keep_aspect: bool,
    ) -> FaceCrop:
        """The region seen on the plane through its centre spanned by two unit directions of the camera frame."""
        image_height, image_width = image.shape[:2]
        focal = focal_length_px((image_width, image_height))
        width = self.width * image_width
        height = self.height * image_height
        if keep_aspect:
            width = height = max(width, height)

        corner = (
            self._center_ray((image_width, image_height)) - 0.5 * width * across - 0.5 * height * down
        )
        camera = np.array(
            [[focal, 0.0, 0.5 * image_width], [0.0, focal, 0.5 * image_height], [0.0, 0.0, 1.0]]
        )
        to_pixels = camera @ np.column_stack([width * across, height * down, corner])
        pixels = cv2.warpPerspective(
            image,
            to_pixels @ np.diag([1.0 / size, 1.0 / size, 1.0]),
            (size, size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=border,
            borderValue=0,
        )
        low, high = value_range
        values = pixels.astype(np.float32) * np.float32((high - low) / 255.0) + np.float32(low)
        return FaceCrop(
            blob=np.ascontiguousarray(values.transpose(2, 0, 1)[np.newaxis]),
            matrix=np.diag([1.0 / image_width, 1.0 / image_height, 1.0]) @ to_pixels,
            z_scale=float(width / image_width),
        )
