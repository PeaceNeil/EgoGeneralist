"""Pixel-aligned semantic rendering for egocentric action and camera motion.

The output is an ordinary RGB video suitable for the frozen Wan VAE. Every
skeleton edge shares Posegrid's semantic palette. A neutral calibration cage
is fixed in the sampled clip's first-camera frame C0 and moves in the image
only because the camera moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np

from .posegrid_renderer import (
    BODY_COLOR,
    FINGER_COLORS,
    LEFT_ARM_COLOR,
    RIGHT_ARM_COLOR,
)


ANCHOR_COLOR_BGR = (160, 160, 160)


def _semantic_skeleton_edge_color(
    joint_a: str,
    joint_b: str,
) -> tuple[int, int, int]:
    edge_name = f"{joint_a} {joint_b}".lower()
    for finger, color in FINGER_COLORS.items():
        if finger in edge_name:
            return color
    if joint_a.startswith("left") or joint_b.startswith("left"):
        return LEFT_ARM_COLOR
    if joint_a.startswith("right") or joint_b.startswith("right"):
        return RIGHT_ARM_COLOR
    return BODY_COLOR


ARM_EDGES = (
    ("spine7", "leftShoulder"),
    ("leftShoulder", "leftArm"),
    ("leftArm", "leftForearm"),
    ("leftForearm", "leftHand"),
    ("spine7", "rightShoulder"),
    ("rightShoulder", "rightArm"),
    ("rightArm", "rightForearm"),
    ("rightForearm", "rightHand"),
)


def _finger_chain(side: str, finger: str) -> tuple[str, ...]:
    if finger == "Thumb":
        suffixes = ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
        joints = tuple(f"{side}Thumb{suffix}" for suffix in suffixes)
    else:
        suffixes = (
            "Metacarpal",
            "Knuckle",
            "IntermediateBase",
            "IntermediateTip",
            "Tip",
        )
        joints = tuple(f"{side}{finger}Finger{suffix}" for suffix in suffixes)
    return (f"{side}Hand",) + joints


HAND_CHAINS = tuple(
    _finger_chain(side, finger)
    for side in ("left", "right")
    for finger in ("Little", "Ring", "Middle", "Index", "Thumb")
)

def ego_view_edges() -> tuple[tuple[str, str], ...]:
    edges = list(ARM_EDGES)
    for chain in HAND_CHAINS:
        edges.extend(zip(chain[:-1], chain[1:]))
    return tuple(edges)


@dataclass(frozen=True)
class EgoViewRenderConfig:
    """Fixed geometry and rasterization contract for every data split."""

    cage_near_depth_c0_m: float = 0.25
    cage_far_depth_c0_m: float = 0.70
    cage_near_uv_bounds: tuple[float, float, float, float] = (
        0.16,
        0.12,
        0.84,
        0.88,
    )
    cage_far_uv_bounds: tuple[float, float, float, float] = (
        0.29,
        0.25,
        0.71,
        0.75,
    )
    render_anchors: bool = True
    line_thickness: int = 2
    cage_line_thickness: int = 1
    joint_radius: float = 3.5
    anchor_radius: int = 3
    max_fragment_pixels: float = 4.0

    def __post_init__(self):
        if not 0 < self.cage_near_depth_c0_m < self.cage_far_depth_c0_m:
            raise ValueError("Calibration-cage depths must satisfy 0 < near < far")
        for bounds in (self.cage_near_uv_bounds, self.cage_far_uv_bounds):
            if len(bounds) != 4:
                raise ValueError("Calibration-cage UV bounds must contain four values")
            left, top, right, bottom = bounds
            if not (0.0 < left < right < 1.0 and 0.0 < top < bottom < 1.0):
                raise ValueError("Calibration-cage UV bounds must lie inside (0, 1)")
        if min(
            self.line_thickness,
            self.cage_line_thickness,
            self.joint_radius,
            self.anchor_radius,
        ) < 1:
            raise ValueError("Ego-view raster sizes must be positive")
        if self.max_fragment_pixels <= 0:
            raise ValueError("max_fragment_pixels must be positive")


def _draw_filled_circle(
    image: np.ndarray,
    center: tuple[int, int],
    radius_px: float,
    color_bgr: tuple[int, int, int],
) -> None:
    """Draw integer or half-pixel radii without changing projected centers."""
    shift = 1
    scale = 1 << shift
    center_fixed = (int(center[0]) * scale, int(center[1]) * scale)
    radius_fixed = int(round(float(radius_px) * scale))
    cv2.circle(
        image,
        center_fixed,
        radius_fixed,
        color_bgr,
        -1,
        cv2.LINE_AA,
        shift=shift,
    )


def calibration_cage_c0(
    config: EgoViewRenderConfig,
    intrinsic: np.ndarray,
    source_width: int,
    source_height: int,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """Return a fixed non-coplanar wireframe cage in C0.

    Its near and far rectangles are defined by their frame-0 image bounds and
    metric depths. Back-projecting those corners makes the first frame an
    intuitive nested perspective cage while retaining metric 3D coordinates.
    """
    if not config.render_anchors:
        return np.empty((0, 3), dtype=np.float64), ()
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("intrinsic must be a finite 3x3 matrix")
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    inverse_intrinsic = np.linalg.inv(intrinsic)

    def rectangle(bounds: tuple[float, float, float, float], depth: float) -> np.ndarray:
        left, top, right, bottom = bounds
        pixels = (
            (left * source_width, top * source_height),
            (right * source_width, top * source_height),
            (right * source_width, bottom * source_height),
            (left * source_width, bottom * source_height),
        )
        points = []
        for u, v in pixels:
            ray = inverse_intrinsic @ np.array([u, v, 1.0], dtype=np.float64)
            points.append(ray * (depth / ray[2]))
        return np.stack(points)

    points = np.concatenate(
        (
            rectangle(config.cage_near_uv_bounds, config.cage_near_depth_c0_m),
            rectangle(config.cage_far_uv_bounds, config.cage_far_depth_c0_m),
        ),
        axis=0,
    )
    rectangle_edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    edges = (
        rectangle_edges
        + tuple((a + 4, b + 4) for a, b in rectangle_edges)
        + ((0, 4), (1, 5), (2, 6), (3, 7))
    )
    return points, edges


def _project(point_camera: np.ndarray, intrinsic: np.ndarray) -> np.ndarray | None:
    point = np.asarray(point_camera, dtype=np.float64)
    if not np.isfinite(point).all() or point[2] <= 1e-4:
        return None
    homogeneous = intrinsic @ point
    if not np.isfinite(homogeneous).all() or abs(float(homogeneous[2])) < 1e-8:
        return None
    return homogeneous[:2] / homogeneous[2]


def _outside_same_boundary(
    pixel_a: np.ndarray,
    pixel_b: np.ndarray,
    width: int,
    height: int,
) -> bool:
    return bool(
        (pixel_a[0] < 0 and pixel_b[0] < 0)
        or (pixel_a[0] >= width and pixel_b[0] >= width)
        or (pixel_a[1] < 0 and pixel_b[1] < 0)
        or (pixel_a[1] >= height and pixel_b[1] >= height)
    )


def _render_frame(
    points_current_camera: Mapping[str, np.ndarray],
    anchors_current_camera: np.ndarray,
    anchor_edges: tuple[tuple[int, int], ...],
    intrinsic: np.ndarray,
    width: int,
    height: int,
    config: EgoViewRenderConfig,
) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    primitives: list[tuple] = []

    cage_primitives: list[tuple] = []
    for edge_index, (point_index_a, point_index_b) in enumerate(anchor_edges):
        point_current_a = anchors_current_camera[point_index_a]
        point_current_b = anchors_current_camera[point_index_b]
        pixel_a = _project(point_current_a, intrinsic)
        pixel_b = _project(point_current_b, intrinsic)
        if (
            pixel_a is None
            or pixel_b is None
            or _outside_same_boundary(pixel_a, pixel_b, width, height)
        ):
            continue
        fragment_count = max(
            1,
            int(np.ceil(np.linalg.norm(pixel_b - pixel_a) / config.max_fragment_pixels)),
        )
        for fragment_index in range(fragment_count):
            alpha_a = fragment_index / fragment_count
            alpha_b = (fragment_index + 1) / fragment_count
            alpha_mid = 0.5 * (alpha_a + alpha_b)
            cage_primitives.append(
                (
                    float(
                        (
                            point_current_a
                            + alpha_mid * (point_current_b - point_current_a)
                        )[2]
                    ),
                    0,
                    edge_index * 1000 + fragment_index,
                    pixel_a + alpha_a * (pixel_b - pixel_a),
                    pixel_a + alpha_b * (pixel_b - pixel_a),
                )
            )

    for point_index, point_current in enumerate(anchors_current_camera):
        pixel = _project(point_current, intrinsic)
        if pixel is None or not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            continue
        cage_primitives.append(
            (float(point_current[2]), 1, point_index, pixel, None)
        )

    # Camera z grows with distance. Paint far primitives first so nearer cage
    # edges and points remain visible at projection crossings.
    for _, primitive_type, _, pixel_a, pixel_b in sorted(
        cage_primitives, key=lambda value: (-value[0], value[1], value[2])
    ):
        point_a = tuple(np.rint(pixel_a).astype(np.int32))
        if primitive_type == 0:
            cv2.line(
                image,
                point_a,
                tuple(np.rint(pixel_b).astype(np.int32)),
                ANCHOR_COLOR_BGR,
                config.cage_line_thickness,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(
                image,
                point_a,
                config.anchor_radius,
                ANCHOR_COLOR_BGR,
                -1,
                cv2.LINE_AA,
            )

    projected = {
        name: pixel
        for name, point in points_current_camera.items()
        if (pixel := _project(point, intrinsic)) is not None
    }
    joint_colors: dict[str, tuple[int, int, int]] = {}
    for edge_index, (joint_a, joint_b) in enumerate(ego_view_edges()):
        if joint_a not in projected or joint_b not in projected:
            continue
        pixel_a = projected[joint_a]
        pixel_b = projected[joint_b]
        if _outside_same_boundary(pixel_a, pixel_b, width, height):
            continue
        point_current_a = points_current_camera[joint_a]
        point_current_b = points_current_camera[joint_b]
        color_bgr = _semantic_skeleton_edge_color(joint_a, joint_b)
        fragment_count = max(
            1,
            int(np.ceil(np.linalg.norm(pixel_b - pixel_a) / config.max_fragment_pixels)),
        )
        for fragment_index in range(fragment_count):
            alpha_a = fragment_index / fragment_count
            alpha_b = (fragment_index + 1) / fragment_count
            alpha_mid = 0.5 * (alpha_a + alpha_b)
            primitives.append(
                (
                    float(
                        (point_current_a + alpha_mid * (point_current_b - point_current_a))[2]
                    ),
                    1,
                    edge_index * 1000 + fragment_index,
                    pixel_a + alpha_a * (pixel_b - pixel_a),
                    pixel_a + alpha_b * (pixel_b - pixel_a),
                    color_bgr,
                )
            )
        # Match Posegrid: the last incident edge determines a shared joint's
        # display color.
        joint_colors[joint_a] = color_bgr
        joint_colors[joint_b] = color_bgr

    for joint_index, (joint_name, color_bgr) in enumerate(
        sorted(joint_colors.items())
    ):
        pixel = projected[joint_name]
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            continue
        primitives.append(
            (
                float(points_current_camera[joint_name][2]),
                2,
                joint_index,
                pixel,
                None,
                color_bgr,
            )
        )

    # Larger camera z is farther away. The cage is already rasterized, so the
    # action remains visually dominant wherever the two overlap.
    for _, primitive_type, _, pixel_a, pixel_b, color_bgr in sorted(
        primitives, key=lambda value: (-value[0], value[1], value[2])
    ):
        point_a = tuple(np.rint(pixel_a).astype(np.int32))
        if primitive_type == 1:
            point_b = tuple(np.rint(pixel_b).astype(np.int32))
            cv2.line(
                image,
                point_a,
                point_b,
                color_bgr,
                config.line_thickness,
                cv2.LINE_AA,
            )
        else:
            _draw_filled_circle(
                image,
                point_a,
                config.joint_radius,
                color_bgr,
            )
    return image


def render_ego_view_clip(
    joint_transforms_world: Mapping[str, np.ndarray],
    camera_transforms_world: np.ndarray,
    intrinsic: np.ndarray,
    *,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
    config: EgoViewRenderConfig | None = None,
) -> np.ndarray:
    """Render BGR semantic ego-condition frames with shape ``[T,H,W,3]``."""
    config = config or EgoViewRenderConfig()
    if min(source_width, source_height, output_width, output_height) <= 0:
        raise ValueError("Source and output dimensions must be positive")
    camera_transforms_world = np.asarray(camera_transforms_world, dtype=np.float64)
    if camera_transforms_world.ndim != 3 or camera_transforms_world.shape[1:] != (4, 4):
        raise ValueError("camera_transforms_world must have shape [T,4,4]")
    num_frames = len(camera_transforms_world)
    if not num_frames:
        raise ValueError("camera_transforms_world cannot be empty")
    if any(len(values) != num_frames for values in joint_transforms_world.values()):
        raise ValueError("Joint and camera clip lengths must match")

    output_intrinsic = np.asarray(intrinsic, dtype=np.float64).copy()
    output_intrinsic[0] *= float(output_width) / float(source_width)
    output_intrinsic[1] *= float(output_height) / float(source_height)

    anchors_c0, anchor_edges = calibration_cage_c0(
        config,
        intrinsic,
        source_width,
        source_height,
    )
    anchors_c0_h = np.concatenate(
        [anchors_c0, np.ones((len(anchors_c0), 1), dtype=np.float64)], axis=1
    )
    anchors_world_h = (camera_transforms_world[0] @ anchors_c0_h.T).T

    frames = []
    for frame_index in range(num_frames):
        transform_current_from_world = np.linalg.inv(camera_transforms_world[frame_index])
        points_current = {
            name: (transform_current_from_world @ np.asarray(values[frame_index]))[:3, 3]
            for name, values in joint_transforms_world.items()
        }
        anchors_current = (transform_current_from_world @ anchors_world_h.T).T[:, :3]
        frames.append(
            _render_frame(
                points_current,
                anchors_current,
                anchor_edges,
                output_intrinsic,
                output_width,
                output_height,
                config,
            )
        )
    return np.stack(frames, axis=0)
