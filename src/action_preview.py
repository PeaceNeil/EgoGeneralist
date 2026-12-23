"""Shared display-only rendering for metric EgoDex action sequences.

The online representation is expressed in the sampled clip-start camera frame.
For human-readable previews only, this module recreates the legacy spine6/body
frame from GT and applies that same transform to GT and prediction.  It never
changes training targets, decoder outputs, or evaluation coordinates.
"""

from __future__ import annotations

import numpy as np
import torch

from .dataset.action_dataset import (
    EGODEX_UPPER_BODY_HANDS,
    build_spine6_canonical_frame,
    matrix_to_rotation_6d,
)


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

HAND_CHAINS = (
    ("leftHand", "leftLittleFingerMetacarpal", "leftLittleFingerKnuckle", "leftLittleFingerIntermediateBase", "leftLittleFingerIntermediateTip", "leftLittleFingerTip"),
    ("leftHand", "leftRingFingerMetacarpal", "leftRingFingerKnuckle", "leftRingFingerIntermediateBase", "leftRingFingerIntermediateTip", "leftRingFingerTip"),
    ("leftHand", "leftMiddleFingerMetacarpal", "leftMiddleFingerKnuckle", "leftMiddleFingerIntermediateBase", "leftMiddleFingerIntermediateTip", "leftMiddleFingerTip"),
    ("leftHand", "leftIndexFingerMetacarpal", "leftIndexFingerKnuckle", "leftIndexFingerIntermediateBase", "leftIndexFingerIntermediateTip", "leftIndexFingerTip"),
    ("leftHand", "leftThumbKnuckle", "leftThumbIntermediateBase", "leftThumbIntermediateTip", "leftThumbTip"),
    ("rightHand", "rightLittleFingerMetacarpal", "rightLittleFingerKnuckle", "rightLittleFingerIntermediateBase", "rightLittleFingerIntermediateTip", "rightLittleFingerTip"),
    ("rightHand", "rightRingFingerMetacarpal", "rightRingFingerKnuckle", "rightRingFingerIntermediateBase", "rightRingFingerIntermediateTip", "rightRingFingerTip"),
    ("rightHand", "rightMiddleFingerMetacarpal", "rightMiddleFingerKnuckle", "rightMiddleFingerIntermediateBase", "rightMiddleFingerIntermediateTip", "rightMiddleFingerTip"),
    ("rightHand", "rightIndexFingerMetacarpal", "rightIndexFingerKnuckle", "rightIndexFingerIntermediateBase", "rightIndexFingerIntermediateTip", "rightIndexFingerTip"),
    ("rightHand", "rightThumbKnuckle", "rightThumbIntermediateBase", "rightThumbIntermediateTip", "rightThumbTip"),
)


class _ArrayArchive(dict):
    @property
    def files(self):
        return tuple(self.keys())


def rotation6d_to_matrix(rot6: np.ndarray) -> np.ndarray | None:
    if rot6.shape[0] < 6 or not np.isfinite(rot6).all():
        return None
    rot2 = rot6.reshape(3, 2)
    x_axis = rot2[:, 0]
    y_axis = rot2[:, 1]
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-8:
        return None
    x_axis = x_axis / x_norm
    y_axis = y_axis - np.dot(x_axis, y_axis) * x_axis
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-8:
        return None
    y_axis = y_axis / y_norm
    z_axis = np.cross(x_axis, y_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=1)


def _pose9_to_transform(pose: np.ndarray) -> np.ndarray | None:
    rotation = rotation6d_to_matrix(np.asarray(pose)[3:9])
    translation = np.asarray(pose)[:3]
    if rotation is None or not np.isfinite(translation).all():
        return None
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _transform_to_pose9(transform: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            transform[:3, 3],
            matrix_to_rotation_6d(transform[:3, :3]),
        ],
        axis=0,
    ).astype(np.float32)


def align_prediction_to_reference_camera(
    pred_action: torch.Tensor | np.ndarray,
    pred_camera_pose: torch.Tensor | np.ndarray,
    reference_camera_pose: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rigidly align prediction frame 0 to a reference camera for display.

    The same rigid transform is applied to every predicted joint and camera,
    so their relative geometry is unchanged. This is display-only and does not
    modify saved decoder outputs or evaluation metrics.
    """
    action = (
        pred_action.detach().cpu().float().numpy()
        if torch.is_tensor(pred_action)
        else np.asarray(pred_action, dtype=np.float32)
    )
    pred_camera = (
        pred_camera_pose.detach().cpu().float().numpy()
        if torch.is_tensor(pred_camera_pose)
        else np.asarray(pred_camera_pose, dtype=np.float32)
    )
    reference_camera = (
        reference_camera_pose.detach().cpu().float().numpy()
        if torch.is_tensor(reference_camera_pose)
        else np.asarray(reference_camera_pose, dtype=np.float32)
    )
    if action.ndim != 3 or action.shape[-1] < 3:
        raise ValueError(f"Expected predicted action [T,J,>=3], got {action.shape}")
    expected_camera_shape = (action.shape[0], 9)
    if pred_camera.shape != expected_camera_shape:
        raise ValueError(
            f"Expected predicted camera {expected_camera_shape}, got {pred_camera.shape}"
        )
    if reference_camera.shape != expected_camera_shape:
        raise ValueError(
            f"Expected reference camera {expected_camera_shape}, got {reference_camera.shape}"
        )

    pred_first = _pose9_to_transform(pred_camera[0])
    reference_first = _pose9_to_transform(reference_camera[0])
    if pred_first is None or reference_first is None:
        return action.copy(), pred_camera.copy()
    alignment = reference_first @ np.linalg.inv(pred_first)

    aligned_action = action.copy()
    aligned_action[..., :3] = (
        action[..., :3] @ alignment[:3, :3].T + alignment[:3, 3]
    )
    if action.shape[-1] >= 9:
        for frame_index in range(action.shape[0]):
            for joint_index in range(action.shape[1]):
                rotation = rotation6d_to_matrix(
                    action[frame_index, joint_index, 3:9]
                )
                if rotation is not None:
                    aligned_action[frame_index, joint_index, 3:9] = (
                        matrix_to_rotation_6d(alignment[:3, :3] @ rotation)
                    )

    aligned_camera = pred_camera.copy()
    for frame_index in range(pred_camera.shape[0]):
        transform = _pose9_to_transform(pred_camera[frame_index])
        if transform is not None:
            aligned_camera[frame_index] = _transform_to_pose9(alignment @ transform)
    return aligned_action.astype(np.float32), aligned_camera.astype(np.float32)


def project_action_to_camera_plane(
    action: torch.Tensor | np.ndarray,
    camera_pose: torch.Tensor | np.ndarray,
    intrinsic: torch.Tensor | np.ndarray,
    action_mask: torch.Tensor | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project clip-start-camera action joints into each current camera.

    ``camera_pose[t]`` stores ``T_C0_Ct``.  For row-vector joint positions,
    the inverse transform is ``p_Ct = (p_C0 - t) @ R``.
    """
    action_np = (
        action.detach().cpu().float().numpy()
        if torch.is_tensor(action)
        else np.asarray(action, dtype=np.float32)
    )
    camera_np = (
        camera_pose.detach().cpu().float().numpy()
        if torch.is_tensor(camera_pose)
        else np.asarray(camera_pose, dtype=np.float32)
    )
    intrinsic_np = (
        intrinsic.detach().cpu().float().numpy()
        if torch.is_tensor(intrinsic)
        else np.asarray(intrinsic, dtype=np.float32)
    )
    if action_np.ndim != 3 or action_np.shape[-1] < 3:
        raise ValueError(f"Expected action [T,J,>=3], got {action_np.shape}")
    if camera_np.shape != (action_np.shape[0], 9):
        raise ValueError(
            f"Expected camera pose {(action_np.shape[0], 9)}, got {camera_np.shape}"
        )
    if intrinsic_np.shape == (3, 3):
        intrinsic_np = np.broadcast_to(
            intrinsic_np[None], (action_np.shape[0], 3, 3)
        )
    elif intrinsic_np.shape != (action_np.shape[0], 3, 3):
        raise ValueError(
            "Expected camera intrinsic [3,3] or "
            f"[{action_np.shape[0]},3,3], got {intrinsic_np.shape}"
        )

    if action_mask is None:
        valid = np.ones(action_np.shape[:2], dtype=bool)
    else:
        valid = (
            action_mask.detach().cpu().bool().numpy().copy()
            if torch.is_tensor(action_mask)
            else np.asarray(action_mask).astype(bool)
        )
        if valid.shape != action_np.shape[:2]:
            raise ValueError(
                f"Action mask shape mismatch: {valid.shape} vs {action_np.shape[:2]}"
            )

    uv = np.full((*action_np.shape[:2], 2), np.nan, dtype=np.float32)
    depth = np.full(action_np.shape[:2], np.nan, dtype=np.float32)
    valid &= np.isfinite(action_np[..., :3]).all(axis=-1)
    valid &= np.isfinite(camera_np).all(axis=-1)[:, None]
    for frame_index in range(action_np.shape[0]):
        rotation = rotation6d_to_matrix(camera_np[frame_index, 3:9])
        if rotation is None:
            valid[frame_index] = False
            continue
        points_current = (
            action_np[frame_index, :, :3] - camera_np[frame_index, None, :3]
        ) @ rotation
        depth[frame_index] = points_current[:, 2]
        homogeneous = points_current @ intrinsic_np[frame_index].T
        frame_valid = (
            valid[frame_index]
            & np.isfinite(homogeneous).all(axis=-1)
            & (depth[frame_index] > 1e-4)
        )
        uv[frame_index, frame_valid] = (
            homogeneous[frame_valid, :2]
            / homogeneous[frame_valid, 2:3]
        )
        valid[frame_index] = frame_valid
    return uv, depth, valid


def render_hand_camera_overlay(
    rgb_video: torch.Tensor,
    action: torch.Tensor | np.ndarray,
    camera_pose: torch.Tensor | np.ndarray,
    intrinsic: torch.Tensor | np.ndarray,
    action_mask: torch.Tensor | np.ndarray | None = None,
    joint_names=EGODEX_UPPER_BODY_HANDS,
) -> torch.Tensor:
    """Overlay left/right arms and hands on an RGB video."""
    import cv2

    video = rgb_video.detach().cpu().float()
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"Expected RGB video [3,T,H,W], got {tuple(video.shape)}")
    frames = (
        ((video * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 3, 0).contiguous() * 255)
        .to(torch.uint8)
        .numpy()
    )
    uv, depth, valid = project_action_to_camera_plane(
        action, camera_pose, intrinsic, action_mask
    )
    if len(frames) != len(uv):
        raise ValueError(f"RGB/action frame mismatch: {len(frames)} vs {len(uv)}")

    joint_to_index = {name: index for index, name in enumerate(joint_names)}
    side_specs = (
        ("left", (80, 255, 100), "L"),
        ("right", (255, 80, 220), "R"),
    )
    for frame_index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        for side, color, label in side_specs:
            chains = [chain for chain in HAND_CHAINS if chain[0].startswith(side)]
            named_edges = [
                edge
                for edge in BODY_EDGES
                if edge[0].startswith(side) or edge[1].startswith(side)
            ]
            named_edges.extend(
                (a, b)
                for chain in chains
                for a, b in zip(chain[:-1], chain[1:])
            )
            edges = [
                (joint_to_index[a], joint_to_index[b])
                for a, b in named_edges
                if a in joint_to_index and b in joint_to_index
            ]
            visible_edges = [
                (a, b)
                for a, b in edges
                if valid[frame_index, a] and valid[frame_index, b]
            ]
            visible_edges.sort(
                key=lambda edge: float(depth[frame_index, list(edge)].mean()),
                reverse=True,
            )
            for joint_a, joint_b in visible_edges:
                point_a = tuple(np.rint(uv[frame_index, joint_a]).astype(np.int32))
                point_b = tuple(np.rint(uv[frame_index, joint_b]).astype(np.int32))
                cv2.line(frame, point_a, point_b, (12, 12, 12), 5, cv2.LINE_AA)
                cv2.line(frame, point_a, point_b, color, 2, cv2.LINE_AA)

            side_indices = sorted(
                {
                    joint_to_index[name]
                    for name in {
                        joint_name
                        for edge in named_edges
                        for joint_name in edge
                    }
                    if name in joint_to_index
                    and valid[frame_index, joint_to_index[name]]
                },
                key=lambda index: float(depth[frame_index, index]),
                reverse=True,
            )
            for joint_index in side_indices:
                x, y = np.rint(uv[frame_index, joint_index]).astype(np.int32)
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (int(x), int(y)), 4, (12, 12, 12), -1, cv2.LINE_AA)
                    cv2.circle(frame, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)

            hand_index = joint_to_index.get(f"{side}Hand")
            if hand_index is not None and valid[frame_index, hand_index]:
                x, y = np.rint(uv[frame_index, hand_index]).astype(np.int32)
                if 0 <= x < width and 0 <= y < height:
                    cv2.putText(
                        frame,
                        label,
                        (int(x) + 6, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

    return torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).float() / 127.5 - 1.0


def legacy_display_frame(
    gt_positions: np.ndarray,
    action_mask: np.ndarray | None,
    joint_names=EGODEX_UPPER_BODY_HANDS,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (
        np.isfinite(gt_positions).all(axis=-1)
        if action_mask is None
        else np.asarray(action_mask).astype(bool)
    )
    archive = _ArrayArchive()
    for joint_index, joint_name in enumerate(joint_names):
        values = gt_positions[:, joint_index].copy()
        values[~mask[:, joint_index]] = np.nan
        archive[joint_name] = values
    # Use the legacy body frame only when the schema contains enough torso
    # information to define an up axis.  The ego-view skeleton keeps spine7 only, so passing
    # it through the torso fallback can flip front/side vertically and top
    # front-to-back.
    torso_up_pairs = (
        ("hip", "neck4"),
        ("hip", "spine7"),
        ("spine1", "neck4"),
        ("spine3", "spine6"),
        ("spine4", "neck4"),
    )
    has_torso_up_pair = any(
        lower in archive
        and upper in archive
        and np.isfinite(archive[lower]).any()
        and np.isfinite(archive[upper]).any()
        for lower, upper in torso_up_pairs
    )
    if has_torso_up_pair:
        frame = build_spine6_canonical_frame(archive, len(gt_positions))
        return frame["origin"], frame["axes"]

    name_to_index = {name: index for index, name in enumerate(joint_names)}

    def joint_mean(name: str) -> np.ndarray | None:
        index = name_to_index.get(name)
        if index is None:
            return None
        values = gt_positions[:, index]
        valid = mask[:, index] & np.isfinite(values).all(axis=-1)
        return values[valid].mean(axis=0) if np.any(valid) else None

    left_shoulder = joint_mean("leftShoulder")
    right_shoulder = joint_mean("rightShoulder")
    left_hand = joint_mean("leftHand")
    right_hand = joint_mean("rightHand")

    origin_candidates = [
        value for value in (left_shoulder, right_shoulder) if value is not None
    ]
    if not origin_candidates:
        origin_candidates = [
            value for value in (left_hand, right_hand) if value is not None
        ]
    if origin_candidates:
        origin = np.mean(origin_candidates, axis=0)
    else:
        valid_points = gt_positions[mask & np.isfinite(gt_positions).all(axis=-1)]
        origin = (
            valid_points.mean(axis=0)
            if len(valid_points)
            else np.zeros(3, dtype=np.float32)
        )

    # EgoDex actions use OpenCV C0 coordinates: +x right, +y down, +z forward.
    # The display frame therefore uses -y as up and GT shoulders only for yaw.
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if left_shoulder is not None and right_shoulder is not None:
        right = right_shoulder - left_shoulder
    elif left_hand is not None and right_hand is not None:
        right = right_hand - left_hand
    else:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = right - np.dot(right, up) * up
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / right_norm
    forward = np.cross(right, up)
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-8:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        forward = forward / forward_norm
    right = np.cross(up, forward)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    axes = np.stack([right, up, forward], axis=0).astype(np.float32)
    return np.asarray(origin, dtype=np.float32), axes


def transform_action_for_legacy_display(
    action: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
) -> np.ndarray:
    transformed = action.copy()
    transformed[..., :3] = (action[..., :3] - origin[None, None]) @ axes.T
    if action.shape[-1] >= 9:
        for frame_index in range(action.shape[0]):
            for joint_index in range(action.shape[1]):
                rotation = rotation6d_to_matrix(
                    action[frame_index, joint_index, 3:9]
                )
                if rotation is None:
                    continue
                transformed_rotation = axes @ rotation
                transformed[frame_index, joint_index, 3:9] = (
                    transformed_rotation[:, :2].reshape(6)
                )
    return transformed


def transform_camera_for_legacy_display(
    camera_pose: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
) -> np.ndarray:
    """Apply the action preview's GT-derived display transform to camera pose."""
    camera_pose = np.asarray(camera_pose)
    if camera_pose.ndim != 2 or camera_pose.shape[-1] < 9:
        raise ValueError(f"Expected camera pose [T,>=9], got {camera_pose.shape}")
    transformed = camera_pose.copy()
    transformed[..., :3] = (camera_pose[..., :3] - origin[None]) @ axes.T
    for frame_index in range(camera_pose.shape[0]):
        rotation = rotation6d_to_matrix(camera_pose[frame_index, 3:9])
        if rotation is None:
            continue
        transformed_rotation = axes @ rotation
        transformed[frame_index, 3:9] = transformed_rotation[:, :2].reshape(6)
    return transformed


def canonicalize_actions_for_legacy_preview(
    gt_action: np.ndarray,
    pred_action: np.ndarray,
    action_mask: np.ndarray | None,
    joint_names=EGODEX_UPPER_BODY_HANDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    origin, axes = legacy_display_frame(
        gt_action[..., :3], action_mask, joint_names=joint_names
    )
    return (
        transform_action_for_legacy_display(gt_action, origin, axes),
        transform_action_for_legacy_display(pred_action, origin, axes),
        origin,
        axes,
    )


def _project(points: np.ndarray, view: str, canvas_size: int, view_extent: float):
    if view == "front":
        uv = np.stack([-points[:, 0], points[:, 1]], axis=-1)
    elif view == "side":
        uv = points[:, [2, 1]]
    elif view == "top":
        uv = np.stack([-points[:, 0], points[:, 2]], axis=-1)
    else:
        raise ValueError(f"Unknown canonical preview view: {view}")
    scale = canvas_size / view_extent
    pixels = np.empty_like(uv)
    pixels[:, 0] = uv[:, 0] * scale + canvas_size / 2
    pixels[:, 1] = -uv[:, 1] * scale + canvas_size / 2
    return np.rint(pixels).astype(np.int32)


def _edges(joint_names):
    joint_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    named_edges = list(BODY_EDGES)
    for chain in HAND_CHAINS:
        named_edges.extend(zip(chain[:-1], chain[1:]))
    return [
        (joint_to_idx[a], joint_to_idx[b])
        for a, b in named_edges
        if a in joint_to_idx and b in joint_to_idx
    ]


def _draw_skeleton(
    canvas: np.ndarray,
    action_frame: np.ndarray,
    color: tuple[int, int, int],
    view: str,
    valid_joints: np.ndarray,
    *,
    canvas_size: int,
    view_extent: float,
    edges,
) -> None:
    import cv2

    points = action_frame[:, :3]
    projected = _project(points, view, canvas_size, view_extent)
    for joint_a, joint_b in edges:
        if not (valid_joints[joint_a] and valid_joints[joint_b]):
            continue
        if not np.isfinite(points[[joint_a, joint_b]]).all():
            continue
        cv2.line(
            canvas,
            tuple(projected[joint_a]),
            tuple(projected[joint_b]),
            color,
            2,
            cv2.LINE_AA,
        )
    for joint_index, point in enumerate(projected):
        if valid_joints[joint_index] and np.isfinite(points[joint_index]).all():
            cv2.circle(canvas, tuple(point), 3, color, -1, cv2.LINE_AA)
    joint_to_idx = {name: idx for idx, name in enumerate(EGODEX_UPPER_BODY_HANDS)}
    for joint_name, label in (("leftHand", "L"), ("rightHand", "R")):
        joint_index = joint_to_idx.get(joint_name)
        if (
            joint_index is None
            or joint_index >= len(points)
            or not valid_joints[joint_index]
            or not np.isfinite(points[joint_index]).all()
        ):
            continue
        x, y = projected[joint_index]
        cv2.putText(
            canvas,
            label,
            (int(x) + 5, int(y) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def _draw_camera_frustum(
    canvas: np.ndarray,
    camera_pose_frame: np.ndarray,
    color: tuple[int, int, int],
    view: str,
    *,
    canvas_size: int,
    view_extent: float,
    line_thickness: int,
) -> None:
    """Draw one metric camera frustum in the canonical action-preview view."""
    import cv2

    origin = camera_pose_frame[:3]
    rotation = rotation6d_to_matrix(camera_pose_frame[3:9])
    if rotation is None or not np.isfinite(origin).all():
        return

    # Fixed 16:9 proxy at metric scale.  The preview visualizes the decoded
    # extrinsic; calibrated intrinsics remain encoded in the Posegrid input.
    depth = 0.14
    half_width = 0.085
    half_height = half_width * 9.0 / 16.0
    local_corners = np.array(
        [
            [-half_width, -half_height, depth],
            [half_width, -half_height, depth],
            [half_width, half_height, depth],
            [-half_width, half_height, depth],
        ],
        dtype=np.float32,
    )
    corners = origin[None] + local_corners @ rotation.T
    points = np.concatenate([origin[None], corners], axis=0)
    pixels = _project(points, view, canvas_size, view_extent)
    origin_pixel = tuple(pixels[0])
    corner_pixels = [tuple(pixel) for pixel in pixels[1:]]

    segments = [(origin_pixel, pixel) for pixel in corner_pixels]
    segments.extend(
        (corner_pixels[index], corner_pixels[(index + 1) % 4])
        for index in range(4)
    )
    halo_thickness = line_thickness + 2
    for point_a, point_b in segments:
        cv2.line(canvas, point_a, point_b, (8, 8, 8), halo_thickness, cv2.LINE_AA)
    for point_a, point_b in segments:
        cv2.line(canvas, point_a, point_b, color, line_thickness, cv2.LINE_AA)
    cv2.circle(canvas, origin_pixel, line_thickness + 2, color, -1, cv2.LINE_AA)

    # An asymmetric up marker makes camera roll observable.
    top_center = 0.5 * (corners[0] + corners[1])
    up_tip = top_center + rotation @ np.array([0.0, -0.06, 0.0])
    up_pixels = _project(
        np.stack([top_center, up_tip]), view, canvas_size, view_extent
    )
    cv2.arrowedLine(
        canvas,
        tuple(up_pixels[0]),
        tuple(up_pixels[1]),
        color,
        line_thickness,
        cv2.LINE_AA,
        tipLength=0.35,
    )


def render_legacy_canonical_action_preview(
    gt: torch.Tensor,
    pred: torch.Tensor,
    action_mask: torch.Tensor | np.ndarray | None = None,
    *,
    gt_camera_pose: torch.Tensor | np.ndarray | None = None,
    pred_camera_pose: torch.Tensor | np.ndarray | None = None,
    camera_mask: torch.Tensor | np.ndarray | None = None,
    canvas_size: int = 384,
    view_extent: float = 1.5,
    joint_names=EGODEX_UPPER_BODY_HANDS,
) -> torch.Tensor:
    """Reproduce the legacy 3x3 GT/pred/overlay preview after display alignment."""

    gt_action = gt.detach().cpu().float().numpy()
    pred_action = pred.detach().cpu().float().numpy()
    if gt_action.shape != pred_action.shape:
        raise ValueError(
            f"Action preview shape mismatch: {gt_action.shape} vs {pred_action.shape}"
        )
    if gt_action.ndim != 3 or gt_action.shape[1] != len(joint_names):
        raise ValueError(
            f"Expected action [T,{len(joint_names)},D], got {gt_action.shape}"
        )
    if action_mask is None:
        mask = np.isfinite(gt_action[..., :3]).all(axis=-1)
    elif torch.is_tensor(action_mask):
        mask = action_mask.detach().cpu().bool().numpy()
    else:
        mask = np.asarray(action_mask).astype(bool)
    if mask.shape != gt_action.shape[:2]:
        raise ValueError(
            f"Action preview mask mismatch: {mask.shape} vs {gt_action.shape[:2]}"
        )

    gt_canonical, pred_canonical, origin, axes = canonicalize_actions_for_legacy_preview(
        gt_action, pred_action, mask, joint_names=joint_names
    )
    if (gt_camera_pose is None) != (pred_camera_pose is None):
        raise ValueError("GT and predicted camera poses must be provided together")
    gt_camera_canonical = None
    pred_camera_canonical = None
    valid_camera = None
    if gt_camera_pose is not None:
        gt_camera = (
            gt_camera_pose.detach().cpu().float().numpy()
            if torch.is_tensor(gt_camera_pose)
            else np.asarray(gt_camera_pose, dtype=np.float32)
        )
        pred_camera = (
            pred_camera_pose.detach().cpu().float().numpy()
            if torch.is_tensor(pred_camera_pose)
            else np.asarray(pred_camera_pose, dtype=np.float32)
        )
        if gt_camera.shape != pred_camera.shape or gt_camera.shape != (
            len(gt_action), 9
        ):
            raise ValueError(
                f"Camera preview shape mismatch: {gt_camera.shape} vs "
                f"{pred_camera.shape}; expected {(len(gt_action), 9)}"
            )
        if camera_mask is None:
            valid_camera = np.isfinite(gt_camera).all(axis=-1)
        elif torch.is_tensor(camera_mask):
            valid_camera = camera_mask.detach().cpu().bool().numpy()
        else:
            valid_camera = np.asarray(camera_mask).astype(bool)
        if valid_camera.shape != (len(gt_action),):
            raise ValueError(
                f"Camera preview mask mismatch: {valid_camera.shape} vs "
                f"{(len(gt_action),)}"
            )
        gt_camera_canonical = transform_camera_for_legacy_display(
            gt_camera, origin, axes
        )
        pred_camera_canonical = transform_camera_for_legacy_display(
            pred_camera, origin, axes
        )
    edges = _edges(joint_names)
    frames = []
    for frame_index in range(len(gt_canonical)):
        rows = []
        for view in ("front", "side", "top"):
            columns = []
            for panel in ("gt", "pred", "overlay"):
                canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
                if panel in ("gt", "overlay"):
                    _draw_skeleton(
                        canvas,
                        gt_canonical[frame_index],
                        (80, 220, 80),
                        view,
                        mask[frame_index],
                        canvas_size=canvas_size,
                        view_extent=view_extent,
                        edges=edges,
                    )
                    if gt_camera_canonical is not None and valid_camera[frame_index]:
                        _draw_camera_frustum(
                            canvas,
                            gt_camera_canonical[frame_index],
                            (60, 180, 60),
                            view,
                            canvas_size=canvas_size,
                            view_extent=view_extent,
                            line_thickness=4 if panel == "overlay" else 2,
                        )
                if panel in ("pred", "overlay"):
                    _draw_skeleton(
                        canvas,
                        pred_canonical[frame_index],
                        (80, 120, 255),
                        view,
                        mask[frame_index],
                        canvas_size=canvas_size,
                        view_extent=view_extent,
                        edges=edges,
                    )
                    if pred_camera_canonical is not None and valid_camera[frame_index]:
                        _draw_camera_frustum(
                            canvas,
                            pred_camera_canonical[frame_index],
                            (80, 120, 255),
                            view,
                            canvas_size=canvas_size,
                            view_extent=view_extent,
                            line_thickness=2,
                        )

                import cv2

                cv2.putText(
                    canvas,
                    f"{view} {panel}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (235, 235, 235),
                    2,
                    cv2.LINE_AA,
                )
                columns.append(canvas)
            rows.append(np.concatenate(columns, axis=1))
        frames.append(torch.from_numpy(np.concatenate(rows, axis=0)))
    return torch.stack(frames, dim=0)
