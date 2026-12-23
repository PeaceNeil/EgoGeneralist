"""Online EgoDex Posegrid rendering in the sampled clip-start camera frame.

The first three panels and the action target share one rigid reference frame:
the OpenCV camera frame at the first sampled source frame (``C_s``).  The
fourth panel remains an ego-perspective projection in each current camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np

from .action_dataset import EGODEX_UPPER_BODY_HANDS, matrix_to_rotation_6d


BODY_EDGES = (
    ("hip", "spine1"),
    ("spine1", "spine2"),
    ("spine2", "spine3"),
    ("spine3", "spine4"),
    ("spine4", "spine5"),
    ("spine5", "spine6"),
    ("spine6", "spine7"),
    ("spine7", "neck1"),
    ("neck1", "neck2"),
    ("neck2", "neck3"),
    ("neck3", "neck4"),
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
        suffixes = ("Metacarpal", "Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
        joints = tuple(f"{side}{finger}Finger{suffix}" for suffix in suffixes)
    return (f"{side}Hand",) + joints


HAND_CHAINS = {
    f"{side}{finger}": _finger_chain(side, finger)
    for side in ("left", "right")
    for finger in ("Little", "Ring", "Middle", "Index", "Thumb")
}

BG_COLOR = (0, 0, 0)
BODY_COLOR = (210, 210, 210)
LEFT_ARM_COLOR = (255, 150, 80)
RIGHT_ARM_COLOR = (80, 170, 255)
FINGER_COLORS = {
    "little": (0, 152, 191),
    "ring": (173, 255, 47),
    "middle": (230, 245, 250),
    "index": (255, 99, 71),
    "thumb": (238, 130, 238),
}
SEMANTIC_BACKGROUND = 0
SEMANTIC_UPPER_LIMB = 1
SEMANTIC_CAMERA = 2
AXIS_SPECS_BGR = (
    (0, (0, 0, 255), "X"),
    (1, (255, 0, 0), "Y"),
    (2, (0, 255, 0), "Z"),
)

# Transform OpenCV camera coordinates (x right, y down, z forward) into the
# display coordinates used by the legacy Posegrid painter (y points up).
CAMERA_TO_DISPLAY = np.diag([1.0, -1.0, 1.0]).astype(np.float64)


@dataclass(frozen=True)
class PosegridRenderConfig:
    view_extent_m: float = 0.95
    render_center_camera_m: tuple[float, float, float] = (0.0, 0.30, 0.17)
    line_thickness: int = 3
    joint_radius: int = 3
    ego_line_thickness: int = 3
    ego_joint_radius: int = 3
    draw_head_axes: bool = False
    axis_length_m: float = 0.12
    axis_thickness: int = 2
    render_at_source_resolution: bool = True
    draw_camera_frustum: bool = True
    panel_separator_thickness: int = 2


# axis_u points image-right. axis_v points image-up because project_ortho
# negates it when producing pixel rows.
ORTHOGRAPHIC_VIEWS = (
    # Front observer at +z, looking -z.
    (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    # Left observer at -x, looking +x.
    (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
    # True top observer at camera -y.  In display coordinates this is +y.
    # Both in-plane axes are flipped, putting forward (+z) hands lower.
    (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
)


def clip_start_world_to_camera(camera_transforms_world: np.ndarray) -> np.ndarray:
    """Return ``T_Cs_W`` for an already sampled camera-transform clip."""
    camera_transforms_world = np.asarray(camera_transforms_world)
    if camera_transforms_world.ndim != 3 or camera_transforms_world.shape[1:] != (4, 4):
        raise ValueError("camera_transforms_world must have shape [T,4,4]")
    if len(camera_transforms_world) == 0:
        raise ValueError("camera_transforms_world cannot be empty")
    return np.linalg.inv(camera_transforms_world[0]).astype(np.float64)


def transforms_in_clip_start_camera(
    joint_transforms_world: Mapping[str, np.ndarray],
    camera_transforms_world: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Transform every selected joint pose from world into fixed ``C_s``."""
    transform_start_camera_from_world = clip_start_world_to_camera(camera_transforms_world)
    transformed: dict[str, np.ndarray] = {}
    for name, values in joint_transforms_world.items():
        values = np.asarray(values)
        if values.ndim != 3 or values.shape[1:] != (4, 4):
            raise ValueError(f"Joint '{name}' must have shape [T,4,4], got {values.shape}")
        transformed[name] = np.einsum(
            "ij,tjk->tik", transform_start_camera_from_world, values, optimize=True
        ).astype(np.float32)
    return transformed, transform_start_camera_from_world.astype(np.float32)


def action_from_clip_start_transforms(
    joint_transforms_start_camera: Mapping[str, np.ndarray],
    joint_names: Sequence[str] = EGODEX_UPPER_BODY_HANDS,
    *,
    include_rotation: bool = True,
    position_scale: float = 1.0,
    confidences: Mapping[str, np.ndarray] | None = None,
    min_confidence: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack clip-start-camera transforms into xyz(+rotation6d) action."""
    if position_scale <= 0:
        raise ValueError("position_scale must be positive")
    lengths = [len(value) for value in joint_transforms_start_camera.values()]
    if not lengths:
        raise ValueError("No joint transforms were provided")
    num_frames = min(lengths)
    feature_dim = 9 if include_rotation else 3
    action = np.zeros((num_frames, len(joint_names), feature_dim), dtype=np.float32)
    mask = np.zeros((num_frames, len(joint_names)), dtype=np.float32)

    for joint_index, name in enumerate(joint_names):
        if name not in joint_transforms_start_camera:
            continue
        transform = np.asarray(joint_transforms_start_camera[name])[:num_frames]
        position = transform[:, :3, 3].astype(np.float32) / float(position_scale)
        rotation = transform[:, :3, :3].astype(np.float32)
        valid = np.isfinite(position).all(axis=1) & np.isfinite(rotation).all(axis=(1, 2))
        if confidences is not None and name in confidences:
            confidence = np.asarray(confidences[name])[:num_frames]
            valid &= np.isfinite(confidence) & (confidence >= float(min_confidence))
        features = [position]
        if include_rotation:
            features.append(matrix_to_rotation_6d(rotation).astype(np.float32))
        action[:, joint_index] = np.concatenate(features, axis=-1)
        mask[:, joint_index] = valid.astype(np.float32)

    action = np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
    action[mask == 0] = 0.0
    return action, mask


def camera_pose_in_clip_start_camera(
    camera_transforms_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``T_C0_Ct`` as metric xyz plus rotation6d for each frame."""
    camera_transforms_world = np.asarray(camera_transforms_world)
    transform_start_camera_from_world = clip_start_world_to_camera(
        camera_transforms_world
    )
    camera_transforms_start = np.einsum(
        "ij,tjk->tik",
        transform_start_camera_from_world,
        camera_transforms_world,
        optimize=True,
    )
    camera_transforms_start[0] = np.eye(4, dtype=camera_transforms_start.dtype)
    position = camera_transforms_start[:, :3, 3].astype(np.float32)
    rotation = camera_transforms_start[:, :3, :3].astype(np.float32)
    valid = np.isfinite(position).all(axis=1) & np.isfinite(rotation).all(axis=(1, 2))
    pose = np.concatenate(
        [position, matrix_to_rotation_6d(rotation).astype(np.float32)], axis=-1
    )
    pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)
    pose[~valid] = 0.0
    return pose, valid.astype(np.float32)


def _edge_color(joint_a: str, joint_b: str) -> tuple[int, int, int]:
    if joint_a.startswith("left") or joint_b.startswith("left"):
        return LEFT_ARM_COLOR
    if joint_a.startswith("right") or joint_b.startswith("right"):
        return RIGHT_ARM_COLOR
    return BODY_COLOR


def _chain_color(name: str) -> tuple[int, int, int]:
    lower_name = name.lower()
    for finger, color in FINGER_COLORS.items():
        if finger in lower_name:
            return color
    return BODY_COLOR


def _segment_semantic_id(joint_a: str, joint_b: str) -> int:
    if joint_a.startswith(("left", "right")) or joint_b.startswith(
        ("left", "right")
    ):
        return SEMANTIC_UPPER_LIMB
    return SEMANTIC_BACKGROUND


def _draw_segment(
    image,
    point_a,
    point_b,
    color,
    thickness,
    joint_radius,
    semantic_mask=None,
    semantic_id=SEMANTIC_BACKGROUND,
) -> None:
    height, width = image.shape[:2]
    if (
        (point_a[0] < 0 and point_b[0] < 0)
        or (point_a[0] >= width and point_b[0] >= width)
        or (point_a[1] < 0 and point_b[1] < 0)
        or (point_a[1] >= height and point_b[1] >= height)
    ):
        return
    cv2.line(image, tuple(point_a), tuple(point_b), color, thickness, cv2.LINE_AA)
    cv2.circle(image, tuple(point_a), joint_radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, tuple(point_b), joint_radius, color, -1, cv2.LINE_AA)
    if semantic_mask is not None:
        cv2.line(
            semantic_mask, tuple(point_a), tuple(point_b), semantic_id,
            thickness, cv2.LINE_8,
        )
        cv2.circle(
            semantic_mask, tuple(point_a), joint_radius, semantic_id, -1,
            cv2.LINE_8,
        )
        cv2.circle(
            semantic_mask, tuple(point_b), joint_radius, semantic_id, -1,
            cv2.LINE_8,
        )


def _project_ortho(point, axis_u, axis_v, width, height, meters_per_pixel):
    u = int(round(float(np.dot(point, axis_u)) / meters_per_pixel + width / 2))
    v = int(round(-float(np.dot(point, axis_v)) / meters_per_pixel + height / 2))
    return np.array([u, v], dtype=np.int32)


def _project_camera(point, intrinsic):
    x, y, z = point
    if not np.isfinite(point).all() or z <= 1e-4:
        return None
    u = intrinsic[0, 0] * x / z + intrinsic[0, 2]
    v = intrinsic[1, 1] * y / z + intrinsic[1, 2]
    if not np.isfinite([u, v]).all() or abs(u) > 1e6 or abs(v) > 1e6:
        return None
    return np.rint([u, v]).astype(np.int32)


def _draw_axes_ortho(
    image, origin, rotation, axis_u, axis_v, meters_per_pixel, config,
    semantic_mask=None,
):
    if origin is None or rotation is None or not config.draw_head_axes:
        return
    points = [origin] + [origin + rotation[:, axis] * config.axis_length_m for axis in range(3)]
    pixels = [
        _project_ortho(point, axis_u, axis_v, image.shape[1], image.shape[0], meters_per_pixel)
        for point in points
    ]
    cv2.circle(image, tuple(pixels[0]), 4, (235, 235, 235), -1, cv2.LINE_AA)
    if semantic_mask is not None:
        cv2.circle(
            semantic_mask, tuple(pixels[0]), 4, SEMANTIC_BACKGROUND, -1,
            cv2.LINE_8,
        )
    for axis, color, label in AXIS_SPECS_BGR:
        endpoint = pixels[axis + 1]
        cv2.arrowedLine(
            image, tuple(pixels[0]), tuple(endpoint), color, config.axis_thickness,
            cv2.LINE_AA, tipLength=0.35,
        )
        cv2.putText(
            image, label, (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
        )
        if semantic_mask is not None:
            cv2.arrowedLine(
                semantic_mask, tuple(pixels[0]), tuple(endpoint),
                SEMANTIC_BACKGROUND, config.axis_thickness, cv2.LINE_8,
                tipLength=0.35,
            )
            cv2.putText(
                semantic_mask, label,
                (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, SEMANTIC_BACKGROUND, 1,
                cv2.LINE_8,
            )


def _draw_axes_camera(
    image, origin, rotation, intrinsic, config, semantic_mask=None,
):
    if origin is None or rotation is None or not config.draw_head_axes:
        return
    points = [origin] + [origin + rotation[:, axis] * config.axis_length_m for axis in range(3)]
    pixels = [_project_camera(point, intrinsic) for point in points]
    if pixels[0] is None:
        return
    cv2.circle(image, tuple(pixels[0]), 4, (235, 235, 235), -1, cv2.LINE_AA)
    if semantic_mask is not None:
        cv2.circle(
            semantic_mask, tuple(pixels[0]), 4, SEMANTIC_BACKGROUND, -1,
            cv2.LINE_8,
        )
    for axis, color, label in AXIS_SPECS_BGR:
        endpoint = pixels[axis + 1]
        if endpoint is None:
            continue
        cv2.arrowedLine(
            image, tuple(pixels[0]), tuple(endpoint), color, config.axis_thickness,
            cv2.LINE_AA, tipLength=0.35,
        )
        cv2.putText(
            image, label, (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
        )
        if semantic_mask is not None:
            cv2.arrowedLine(
                semantic_mask, tuple(pixels[0]), tuple(endpoint),
                SEMANTIC_BACKGROUND, config.axis_thickness, cv2.LINE_8,
                tipLength=0.35,
            )
            cv2.putText(
                semantic_mask, label,
                (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, SEMANTIC_BACKGROUND, 1,
                cv2.LINE_8,
            )


def _draw_camera_frustum_ortho(
    image,
    camera_transform_start,
    axes,
    intrinsic,
    source_width,
    source_height,
    render_center,
    config,
    semantic_mask=None,
):
    """Draw the current camera with stable, physically correct local occlusion."""
    axis_u, axis_v, near_axis = axes
    meters_per_pixel = max(
        config.view_extent_m / image.shape[1],
        config.view_extent_m / image.shape[0],
    )

    def projector(point):
        return np.array(
            [
                float(np.dot(point, axis_u)) / meters_per_pixel + image.shape[1] / 2,
                -float(np.dot(point, axis_v)) / meters_per_pixel + image.shape[0] / 2,
            ],
            dtype=np.float64,
        )

    subpixel_shift = 4

    def fixed_point(pixel):
        return tuple(np.rint(pixel * (1 << subpixel_shift)).astype(np.int32))

    origin = CAMERA_TO_DISPLAY @ camera_transform_start[:3, 3] - render_center
    rotation = CAMERA_TO_DISPLAY @ camera_transform_start[:3, :3]
    source_corners = (
        np.array([0.0, 0.0, 1.0]),
        np.array([source_width - 1.0, 0.0, 1.0]),
        np.array([source_width - 1.0, source_height - 1.0, 1.0]),
        np.array([0.0, source_height - 1.0, 1.0]),
    )
    inverse_intrinsic = np.linalg.inv(intrinsic)
    local_rays = [inverse_intrinsic @ corner for corner in source_corners]
    local_rays = [ray / np.linalg.norm(ray) * 0.14 for ray in local_rays]
    corners = [origin + rotation @ ray for ray in local_rays]
    corner_colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255))

    rays = [
        (origin, corner, color)
        for corner, color in zip(corners, corner_colors)
    ]
    perimeter = [
        (
            corners[index],
            corners[(index + 1) % 4],
            corner_colors[index],
        )
        for index in range(4)
    ]
    segments = rays + perimeter
    for point_a, point_b, _ in segments:
        cv2.line(
            image,
            fixed_point(projector(point_a)),
            fixed_point(projector(point_b)),
            (8, 8, 8),
            4,
            cv2.LINE_AA, shift=subpixel_shift,
        )
        if semantic_mask is not None:
            cv2.line(
                semantic_mask,
                fixed_point(projector(point_a)),
                fixed_point(projector(point_b)),
                SEMANTIC_BACKGROUND,
                4,
                cv2.LINE_8,
                shift=subpixel_shift,
            )

    # Whole-edge ordering is wrong when opposite frustum edges overlap in an
    # orthographic view.  Sort short fragments instead, so each crossing uses
    # its local 3D depth.  Quantizing depth to 0.5 mm gives deterministic ties
    # without hiding physically meaningful camera motion.
    fragments = []
    fragment_count = 16
    depth_tolerance_m = 5e-4
    for semantic_order, (point_a, point_b, color) in enumerate(segments):
        for fragment_index in range(fragment_count):
            alpha_a = fragment_index / fragment_count
            alpha_b = (fragment_index + 1) / fragment_count
            fragment_a = point_a + alpha_a * (point_b - point_a)
            fragment_b = point_a + alpha_b * (point_b - point_a)
            midpoint = 0.5 * (fragment_a + fragment_b)
            depth_bin = int(
                np.rint(float(np.dot(midpoint, near_axis)) / depth_tolerance_m)
            )
            fragments.append(
                (
                    depth_bin,
                    semantic_order,
                    fragment_index,
                    projector(fragment_a),
                    projector(fragment_b),
                    color,
                )
            )
    for _, _, _, pixel_a, pixel_b, color in sorted(fragments):
        cv2.line(
            image, fixed_point(pixel_a), fixed_point(pixel_b), color, 2,
            cv2.LINE_AA, shift=subpixel_shift,
        )
        if semantic_mask is not None:
            cv2.line(
                semantic_mask, fixed_point(pixel_a), fixed_point(pixel_b),
                SEMANTIC_CAMERA, 2, cv2.LINE_8, shift=subpixel_shift,
            )

    for corner, color in zip(corners, corner_colors):
        pixel = projector(corner)
        cv2.circle(
            image, fixed_point(pixel), 4 << subpixel_shift, (8, 8, 8), -1,
            cv2.LINE_AA, shift=subpixel_shift,
        )
        if semantic_mask is not None:
            cv2.circle(
                semantic_mask, fixed_point(pixel), 4 << subpixel_shift,
                SEMANTIC_BACKGROUND, -1, cv2.LINE_8,
                shift=subpixel_shift,
            )
        cv2.circle(
            image, fixed_point(pixel), 3 << subpixel_shift, color, -1,
            cv2.LINE_AA, shift=subpixel_shift,
        )
        if semantic_mask is not None:
            cv2.circle(
                semantic_mask, fixed_point(pixel), 3 << subpixel_shift,
                SEMANTIC_CAMERA, -1, cv2.LINE_8, shift=subpixel_shift,
            )

    top_center = 0.5 * (corners[0] + corners[1])
    up_tip = top_center + rotation @ np.array([0.0, -0.055, 0.0])
    cv2.arrowedLine(
        image,
        fixed_point(projector(top_center)),
        fixed_point(projector(up_tip)),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
        shift=subpixel_shift,
        tipLength=0.35,
    )
    if semantic_mask is not None:
        cv2.arrowedLine(
            semantic_mask,
            fixed_point(projector(top_center)),
            fixed_point(projector(up_tip)),
            SEMANTIC_CAMERA,
            2,
            cv2.LINE_8,
            shift=subpixel_shift,
            tipLength=0.35,
        )
    cv2.circle(
        image,
        fixed_point(projector(origin)),
        3 << subpixel_shift,
        (255, 255, 255),
        -1,
        cv2.LINE_AA,
        shift=subpixel_shift,
    )
    if semantic_mask is not None:
        cv2.circle(
            semantic_mask,
            fixed_point(projector(origin)),
            3 << subpixel_shift,
            SEMANTIC_CAMERA,
            -1,
            cv2.LINE_8,
            shift=subpixel_shift,
        )


def _draw_panel_separator(frame, config):
    thickness = int(config.panel_separator_thickness)
    if thickness <= 0:
        return
    height, width = frame.shape[:2]
    color = (34, 34, 34)
    cv2.line(
        frame, (width // 2, 0), (width // 2, height - 1),
        color, thickness, cv2.LINE_8,
    )
    cv2.line(
        frame, (0, height // 2), (width - 1, height // 2),
        color, thickness, cv2.LINE_8,
    )


def _semantic_id_geometry_masks(
    semantic_mask: np.ndarray,
    output_width: int,
    output_height: int,
) -> np.ndarray:
    masks = np.stack(
        (
            semantic_mask == SEMANTIC_UPPER_LIMB,
            semantic_mask == SEMANTIC_CAMERA,
        ),
        axis=0,
    ).astype(np.uint8)
    if semantic_mask.shape != (output_height, output_width):
        masks = np.stack(
            [
                cv2.resize(
                    mask.astype(np.float32),
                    (output_width, output_height),
                    interpolation=cv2.INTER_AREA,
                )
                > 0
                for mask in masks
            ],
            axis=0,
        ).astype(np.uint8)
    return masks


def _clear_panel_separator_masks(masks: np.ndarray, thickness: int) -> None:
    thickness = int(thickness)
    if thickness <= 0:
        return
    height, width = masks.shape[-2:]
    for mask in masks:
        cv2.line(
            mask, (width // 2, 0), (width // 2, height - 1),
            0, thickness, cv2.LINE_8,
        )
        cv2.line(
            mask, (0, height // 2), (width - 1, height // 2),
            0, thickness, cv2.LINE_8,
        )


def _segments(points, projected):
    result = []
    for joint_a, joint_b in BODY_EDGES:
        if joint_a in projected and joint_b in projected:
            result.append(
                (
                    joint_a,
                    joint_b,
                    _edge_color(joint_a, joint_b),
                    _segment_semantic_id(joint_a, joint_b),
                )
            )
    for chain_name, chain in HAND_CHAINS.items():
        color = _chain_color(chain_name)
        for joint_a, joint_b in zip(chain[:-1], chain[1:]):
            if joint_a in projected and joint_b in projected:
                result.append(
                    (joint_a, joint_b, color, SEMANTIC_UPPER_LIMB)
                )
    return result


def _point_segment_distance_2d(point, segment_a, segment_b) -> float:
    direction = segment_b - segment_a
    squared_length = float(np.dot(direction, direction))
    if squared_length < 1e-12:
        return float(np.linalg.norm(point - segment_a))
    alpha = float(np.dot(point - segment_a, direction) / squared_length)
    closest = segment_a + np.clip(alpha, 0.0, 1.0) * direction
    return float(np.linalg.norm(point - closest))


def _cross_2d(first, second) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _centerlines_intersect_2d(point_a, point_b, point_c, point_d) -> bool:
    direction_ab = point_b - point_a
    direction_cd = point_d - point_c
    denominator = _cross_2d(direction_ab, direction_cd)
    if abs(denominator) < 1e-8:
        return False
    delta = point_c - point_a
    alpha = _cross_2d(delta, direction_cd) / denominator
    beta = _cross_2d(delta, direction_ab) / denominator
    return 0.0 <= alpha <= 1.0 and 0.0 <= beta <= 1.0


def _segments_overlap_2d(point_a, point_b, point_c, point_d, threshold) -> bool:
    """Return whether two rendered thick segments occupy common pixels."""
    if _centerlines_intersect_2d(point_a, point_b, point_c, point_d):
        return True
    minimum_distance = min(
        _point_segment_distance_2d(point_a, point_c, point_d),
        _point_segment_distance_2d(point_b, point_c, point_d),
        _point_segment_distance_2d(point_c, point_a, point_b),
        _point_segment_distance_2d(point_d, point_a, point_b),
    )
    return minimum_distance <= float(threshold)


def _draw_depth_sorted_skeleton(
    image,
    points,
    projected,
    segments,
    near_axis,
    thickness,
    joint_radius,
    semantic_mask=None,
):
    """Draw short bone fragments and joints from far to near.

    A whole-bone painter order fails when two projected bones overlap while
    their relative depth changes along the segment.  Short screen-space
    fragments give a close z-buffer approximation without allocating a dense
    depth image for every Posegrid panel.
    """
    described = [
        (
            joint_a,
            joint_b,
            color,
            projected[joint_a].astype(np.float64),
            projected[joint_b].astype(np.float64),
            semantic_id,
        )
        for joint_a, joint_b, color, semantic_id in segments
    ]
    overlap_indices = set()
    overlap_threshold = max(float(thickness), 2.0 * float(joint_radius))
    if described:
        endpoints = np.asarray(
            [[segment[3], segment[4]] for segment in described], dtype=np.float64
        )
        half_threshold = 0.5 * overlap_threshold
        bounds_min = endpoints.min(axis=1) - half_threshold
        bounds_max = endpoints.max(axis=1) + half_threshold
        candidate_matrix = (
            (bounds_min[:, None, 0] <= bounds_max[None, :, 0])
            & (bounds_max[:, None, 0] >= bounds_min[None, :, 0])
            & (bounds_min[:, None, 1] <= bounds_max[None, :, 1])
            & (bounds_max[:, None, 1] >= bounds_min[None, :, 1])
        )
        candidate_pairs = np.argwhere(np.triu(candidate_matrix, k=1))
        for first_index, second_index in candidate_pairs:
            first = described[int(first_index)]
            second = described[int(second_index)]
            if {first[0], first[1]} & {second[0], second[1]}:
                continue
            if _segments_overlap_2d(
                first[3], first[4], second[3], second[4], overlap_threshold
            ):
                overlap_indices.update((int(first_index), int(second_index)))

    # Preserve the legacy rasterization exactly wherever no other projected
    # bone occupies the same pixels.
    for semantic_order, (joint_a, joint_b, color, semantic_id) in enumerate(
        segments
    ):
        if semantic_order not in overlap_indices:
            _draw_segment(
                image,
                projected[joint_a],
                projected[joint_b],
                color,
                thickness,
                joint_radius,
                semantic_mask,
                semantic_id,
            )

    primitives = []
    joint_colors = {}
    max_fragment_pixels = max(2.0, float(thickness))

    for semantic_order, (joint_a, joint_b, color, semantic_id) in enumerate(
        segments
    ):
        if semantic_order not in overlap_indices:
            continue
        pixel_a = projected[joint_a].astype(np.float64)
        pixel_b = projected[joint_b].astype(np.float64)
        point_a = points[joint_a].astype(np.float64)
        point_b = points[joint_b].astype(np.float64)
        projected_length = float(np.linalg.norm(pixel_b - pixel_a))
        fragment_count = max(1, int(np.ceil(projected_length / max_fragment_pixels)))

        for fragment_index in range(fragment_count):
            alpha_a = fragment_index / fragment_count
            alpha_b = (fragment_index + 1) / fragment_count
            fragment_pixel_a = pixel_a + alpha_a * (pixel_b - pixel_a)
            fragment_pixel_b = pixel_a + alpha_b * (pixel_b - pixel_a)
            midpoint = point_a + 0.5 * (alpha_a + alpha_b) * (point_b - point_a)
            depth = float(np.dot(midpoint, near_axis))
            primitives.append(
                (
                    depth,
                    0,
                    semantic_order,
                    fragment_index,
                    "line",
                    fragment_pixel_a,
                    fragment_pixel_b,
                    color,
                    semantic_id,
                )
            )

        # Matching the previous painter, the last incident edge determines a
        # shared joint's display color.  The joint itself is drawn only once.
        joint_colors[joint_a] = (color, semantic_id, semantic_order)
        joint_colors[joint_b] = (color, semantic_id, semantic_order)

    for joint_name, (color, semantic_id, semantic_order) in joint_colors.items():
        depth = float(np.dot(points[joint_name], near_axis))
        primitives.append(
            (
                depth,
                1,
                semantic_order,
                0,
                "joint",
                projected[joint_name].astype(np.float64),
                None,
                color,
                semantic_id,
            )
        )

    # Larger dot(point, near_axis) means closer in every configured view.
    for _, _, _, _, kind, pixel_a, pixel_b, color, semantic_id in sorted(
        primitives, key=lambda primitive: primitive[:4]
    ):
        pixel_a = np.rint(pixel_a).astype(np.int32)
        if kind == "line":
            pixel_b = np.rint(pixel_b).astype(np.int32)
            cv2.line(
                image, tuple(pixel_a), tuple(pixel_b), color, thickness, cv2.LINE_AA
            )
            if semantic_mask is not None:
                cv2.line(
                    semantic_mask, tuple(pixel_a), tuple(pixel_b), semantic_id,
                    thickness, cv2.LINE_8,
                )
        else:
            cv2.circle(
                image, tuple(pixel_a), joint_radius, color, -1, cv2.LINE_AA
            )
            if semantic_mask is not None:
                cv2.circle(
                    semantic_mask, tuple(pixel_a), joint_radius, semantic_id,
                    -1, cv2.LINE_8,
                )


def _draw_orthographic(
    points, head_origin, head_rotation, axes, width, height, config,
    return_semantic_mask=False,
):
    axis_u, axis_v, near_axis = axes
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = BG_COLOR
    semantic_mask = (
        np.zeros((height, width), dtype=np.uint8)
        if return_semantic_mask
        else None
    )
    meters_per_pixel = max(config.view_extent_m / width, config.view_extent_m / height)
    projected = {
        name: _project_ortho(point, axis_u, axis_v, width, height, meters_per_pixel)
        for name, point in points.items()
        if np.isfinite(point).all()
    }
    segments = _segments(points, projected)
    _draw_depth_sorted_skeleton(
        image,
        points,
        projected,
        segments,
        near_axis,
        config.line_thickness,
        config.joint_radius,
        semantic_mask,
    )
    _draw_axes_ortho(
        image, head_origin, head_rotation, axis_u, axis_v, meters_per_pixel,
        config, semantic_mask,
    )
    if return_semantic_mask:
        return image, semantic_mask
    return image


def _draw_perspective(
    points, head_origin, head_rotation, intrinsic, source_width, source_height,
    width, height, config, return_semantic_mask=False,
):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = BG_COLOR
    semantic_mask = (
        np.zeros((height, width), dtype=np.uint8)
        if return_semantic_mask
        else None
    )
    intrinsic = np.asarray(intrinsic, dtype=np.float64).copy()
    intrinsic[0] *= float(width) / float(source_width)
    intrinsic[1] *= float(height) / float(source_height)
    projected = {}
    for name, point in points.items():
        pixel = _project_camera(point, intrinsic)
        if pixel is not None:
            projected[name] = pixel
    segments = _segments(points, projected)
    _draw_depth_sorted_skeleton(
        image,
        points,
        projected,
        segments,
        np.array([0.0, 0.0, -1.0]),
        config.ego_line_thickness,
        config.ego_joint_radius,
        semantic_mask,
    )
    _draw_axes_camera(
        image, head_origin, head_rotation, intrinsic, config, semantic_mask
    )
    if return_semantic_mask:
        return image, semantic_mask
    return image


def _head_origin(points: Mapping[str, np.ndarray]):
    return next((points[name] for name in ("neck4", "spine7", "spine6") if name in points), None)


def render_posegrid_clip(
    joint_transforms_world: Mapping[str, np.ndarray],
    camera_transforms_world: np.ndarray,
    intrinsic: np.ndarray,
    *,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
    config: PosegridRenderConfig | None = None,
    return_geometry_masks: bool = False,
    geometry_mask_stride: int = 1,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Render a BGR Posegrid clip with shape ``[T,H,W,3]``."""
    config = config or PosegridRenderConfig()
    if output_width % 2 or output_height % 2:
        raise ValueError("Posegrid output dimensions must be even")
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    if return_geometry_masks and (
        geometry_mask_stride <= 0
        or output_width % geometry_mask_stride
        or output_height % geometry_mask_stride
    ):
        raise ValueError(
            "geometry_mask_stride must be positive and divide the output size"
        )

    fixed_transforms, transform_start_camera_from_world = transforms_in_clip_start_camera(
        joint_transforms_world, camera_transforms_world
    )
    num_frames = len(camera_transforms_world)
    if any(len(values) != num_frames for values in fixed_transforms.values()):
        raise ValueError("Joint and camera clip lengths must match")

    if config.render_at_source_resolution:
        render_width, render_height = int(source_width), int(source_height)
        # yuv-friendly inputs are even in EgoDex, but keep the grid robust.
        render_width -= render_width % 2
        render_height -= render_height % 2
    else:
        render_width, render_height = int(output_width), int(output_height)
    tile_width, tile_height = render_width // 2, render_height // 2

    render_center = CAMERA_TO_DISPLAY @ np.asarray(
        config.render_center_camera_m, dtype=np.float64
    )
    rotation_start_camera_from_world = transform_start_camera_from_world[:3, :3]
    frames = []
    geometry_masks = []
    for frame_index in range(num_frames):
        points_fixed_display = {
            name: CAMERA_TO_DISPLAY @ values[frame_index, :3, 3].astype(np.float64) - render_center
            for name, values in fixed_transforms.items()
        }
        rotation_world_from_current_camera = camera_transforms_world[frame_index, :3, :3]
        current_camera_display_rotation_world = (
            rotation_world_from_current_camera @ CAMERA_TO_DISPLAY
        )
        head_rotation_fixed_display = (
            CAMERA_TO_DISPLAY
            @ rotation_start_camera_from_world
            @ current_camera_display_rotation_world
        )
        head_origin_fixed_display = _head_origin(points_fixed_display)

        transform_current_camera_from_world = np.linalg.inv(camera_transforms_world[frame_index])
        points_current_camera = {
            name: (transform_current_camera_from_world @ values[frame_index])[:3, 3]
            for name, values in joint_transforms_world.items()
        }
        head_origin_current_camera = _head_origin(points_current_camera)
        head_rotation_current_camera = (
            transform_current_camera_from_world[:3, :3]
            @ current_camera_display_rotation_world
        )

        frame = np.zeros((render_height, render_width, 3), dtype=np.uint8)
        frame[:] = BG_COLOR
        semantic_frame = (
            np.zeros((render_height, render_width), dtype=np.uint8)
            if return_geometry_masks
            else None
        )
        placements = ((0, 0), (tile_width, 0), (0, tile_height))
        for placement, view_axes in zip(placements, ORTHOGRAPHIC_VIEWS):
            x, y = placement
            tile_output = _draw_orthographic(
                points_fixed_display,
                head_origin_fixed_display,
                head_rotation_fixed_display,
                view_axes,
                tile_width,
                tile_height,
                config,
                return_semantic_mask=return_geometry_masks,
            )
            if return_geometry_masks:
                tile, tile_semantic = tile_output
            else:
                tile = tile_output
                tile_semantic = None
            if config.draw_camera_frustum:
                camera_transform_start = (
                    transform_start_camera_from_world
                    @ camera_transforms_world[frame_index]
                )
                _draw_camera_frustum_ortho(
                    tile,
                    camera_transform_start,
                    view_axes,
                    intrinsic,
                    source_width,
                    source_height,
                    render_center,
                    config,
                    tile_semantic,
                )
            frame[y : y + tile_height, x : x + tile_width] = tile
            if semantic_frame is not None:
                semantic_frame[y : y + tile_height, x : x + tile_width] = (
                    tile_semantic
                )
        perspective_output = _draw_perspective(
            points_current_camera,
            head_origin_current_camera,
            head_rotation_current_camera,
            intrinsic,
            source_width,
            source_height,
            tile_width,
            tile_height,
            config,
            return_semantic_mask=return_geometry_masks,
        )
        if return_geometry_masks:
            perspective, perspective_semantic = perspective_output
            semantic_frame[tile_height:, tile_width:] = perspective_semantic
        else:
            perspective = perspective_output
        frame[tile_height:, tile_width:] = perspective
        if (render_width, render_height) != (output_width, output_height):
            frame = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
        _draw_panel_separator(frame, config)
        frames.append(frame)
        if return_geometry_masks:
            geometry_mask = _semantic_id_geometry_masks(
                semantic_frame,
                output_width // geometry_mask_stride,
                output_height // geometry_mask_stride,
            )
            _clear_panel_separator_masks(
                geometry_mask,
                int(
                    np.ceil(
                        config.panel_separator_thickness / geometry_mask_stride
                    )
                ),
            )
            geometry_masks.append(geometry_mask)
    rendered = np.stack(frames, axis=0)
    if not return_geometry_masks:
        return rendered
    return rendered, np.stack(geometry_masks, axis=1)
