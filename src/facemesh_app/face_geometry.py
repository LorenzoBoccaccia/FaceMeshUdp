"""Head pose in metric camera space, fitted from the face landmarks to the canonical face of the model bundle.

Follows MediaPipe's face geometry pipeline (Apache-2.0) in its camera, a 63 degree vertical field of
view, and in its canonical face and landmark weights, but measures landmark depth along the line of
sight to the face, so that where the face stands in the image does not alter its orientation.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .face_region import ImageSize, focal_length_px

MESH_LANDMARKS = 468
VERTEX_SIZE = 5
MIN_FACE_EXTENT = 1e-3
MIN_SPREAD_RATIO = 1e-9
FACE_LANDMARK_SOURCES = (0, 1)
EYE_CORNER_LANDMARKS = (133, 33, 362, 263)

WIRE_VARINT = 0
WIRE_FIXED64 = 1
WIRE_BYTES = 2
WIRE_FIXED32 = 5

METADATA_MESH = 1
METADATA_BASIS = 2
METADATA_SOURCE = 3
MESH_VERTICES = 3
MESH_INDICES = 4
BASIS_LANDMARK = 1
BASIS_WEIGHT = 2


def _varint(data: bytes, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, pos


def _fields(data: bytes) -> Iterator[Tuple[int, int, object]]:
    pos = 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        field, wire = key >> 3, key & 7
        if wire == WIRE_VARINT:
            value, pos = _varint(data, pos)
        elif wire == WIRE_BYTES:
            length, pos = _varint(data, pos)
            value, pos = data[pos : pos + length], pos + length
        elif wire == WIRE_FIXED32:
            value, pos = data[pos : pos + 4], pos + 4
        elif wire == WIRE_FIXED64:
            value, pos = data[pos : pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def _repeated_floats(wire: int, value) -> List[float]:
    if wire == WIRE_BYTES:
        return list(struct.unpack(f"<{len(value) // 4}f", value))
    return [struct.unpack("<f", value)[0]]


def _repeated_ints(wire: int, value) -> List[int]:
    if wire != WIRE_BYTES:
        return [value]
    ints, pos = [], 0
    while pos < len(value):
        item, pos = _varint(value, pos)
        ints.append(item)
    return ints


def face_anchor(landmarks: np.ndarray) -> np.ndarray:
    """Point of the face the landmark depths are measured about, in landmark coordinates."""
    return landmarks[:MESH_LANDMARKS].mean(axis=0)


def camera_points(
    landmarks: np.ndarray, anchor: np.ndarray, image_size: ImageSize
) -> Optional[np.ndarray]:
    """Landmarks in the camera frame, as multiples of the distance to the anchor; None when unusable.

    The landmark model is shown the face by a camera aimed at it, so its depth runs along the line of
    sight to the face rather than along the optical axis of the real camera.
    """
    if not (np.all(np.isfinite(landmarks)) and np.all(np.isfinite(anchor))):
        return None
    width, height = image_size
    focal = focal_length_px(image_size)

    def rays(points: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (points[..., 0] - 0.5) * width,
                (0.5 - points[..., 1]) * height,
                np.full(points.shape[:-1], -focal),
            ],
            axis=-1,
        )

    sight = rays(anchor)
    distance = float(np.linalg.norm(sight))
    directions = rays(landmarks)
    along_sight = directions @ (sight / distance)
    depth = 1.0 + (landmarks[:, 2] - anchor[2]) * width / distance
    if not (np.all(along_sight > 0.0) and np.all(depth > 0.0)):
        return None
    return directions * (depth / along_sight)[:, np.newaxis]


def _fit_similarity(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """Rotation, scale and translation best laying the source points on the target, or None when undetermined."""
    total_weight = float(weights.sum())
    if not (math.isfinite(total_weight) and total_weight > 0.0):
        return None
    source_center = weights @ source / total_weight
    target_center = weights @ target / total_weight
    centered_source = source - source_center
    centered_target = target - target_center
    energy = float(weights @ np.sum(centered_source * centered_source, axis=1))
    covariance = (centered_target * weights[:, np.newaxis]).T @ centered_source
    if not (math.isfinite(energy) and energy > 0.0 and np.all(np.isfinite(covariance))):
        return None
    u, spread, vt = np.linalg.svd(covariance)
    if not spread[1] > MIN_SPREAD_RATIO * spread[0]:
        return None
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    scale = float(np.sum(rotation * covariance)) / energy
    if not (math.isfinite(scale) and scale > 0.0):
        return None
    return rotation, scale, target_center - scale * rotation @ source_center


class FaceGeometry:
    """Canonical face of the model bundle and the head pose fit against it."""

    def __init__(self, metadata: bytes):
        vertices: List[float] = []
        indices: List[int] = []
        weights: Dict[int, float] = {}
        source = 0
        for field, wire, value in _fields(metadata):
            if field == METADATA_SOURCE:
                source = value
            elif field == METADATA_MESH:
                for mesh_field, mesh_wire, mesh_value in _fields(value):
                    if mesh_field == MESH_VERTICES:
                        vertices.extend(_repeated_floats(mesh_wire, mesh_value))
                    elif mesh_field == MESH_INDICES:
                        indices.extend(_repeated_ints(mesh_wire, mesh_value))
            elif field == METADATA_BASIS:
                entry = {f: v for f, _, v in _fields(value)}
                weights[entry.get(BASIS_LANDMARK, 0)] = struct.unpack(
                    "<f", entry.get(BASIS_WEIGHT, bytes(4))
                )[0]
        if source not in FACE_LANDMARK_SOURCES:
            raise ValueError(f"geometry metadata expects input source {source}, not face landmarks")

        self._canonical = np.array(vertices, dtype=np.float64).reshape(-1, VERTEX_SIZE)[:, :3]
        self._weights = np.zeros(len(self._canonical))
        for landmark, weight in weights.items():
            self._weights[landmark] = weight
        self.eye_midpoint = self._canonical[list(EYE_CORNER_LANDMARKS)].mean(axis=0)
        triangles = np.array(indices, dtype=np.int64).reshape(-1, 3)
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
        self.mesh_edges = np.unique(edges, axis=0)

    def pose(self, landmarks: np.ndarray, image_size: ImageSize) -> Optional[np.ndarray]:
        """Transform from the canonical face to the camera frame in centimetres, or None for a degenerate face."""
        mesh = landmarks[:MESH_LANDMARKS].astype(np.float64)
        points = camera_points(mesh, face_anchor(mesh), image_size)
        if points is None:
            return None
        offsets = mesh[:, :2] - mesh[:, :2].mean(axis=0)
        if float(np.max(np.linalg.norm(offsets, axis=1))) <= MIN_FACE_EXTENT:
            return None
        fit = _fit_similarity(self._canonical, points, self._weights)
        if fit is None:
            return None
        rotation, scale, translation = fit
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation / scale
        return transform
