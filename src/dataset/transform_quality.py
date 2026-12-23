"""Temporal quality checks for raw EgoDex camera and joint transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class TransformJumpThresholds:
    """Maximum plausible motion between adjacent source frames."""

    camera_translation_m: float = 0.03
    camera_rotation_deg: float = 5.0
    joint_translation_m: float = 0.20
    local_outlier_ratio: float = 5.0
    min_joint_count: int = 2

    def __post_init__(self) -> None:
        for name, value in (
            ("camera_translation_m", self.camera_translation_m),
            ("camera_rotation_deg", self.camera_rotation_deg),
            ("joint_translation_m", self.joint_translation_m),
            ("local_outlier_ratio", self.local_outlier_ratio),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} must be finite and positive, got {value}"
                )
        if self.min_joint_count < 1:
            raise ValueError("min_joint_count must be positive")


@dataclass(frozen=True)
class TransformTransitionQuality:
    """Per-transition measurements for a raw source-frame sequence."""

    valid: np.ndarray
    camera_translation_m: np.ndarray
    camera_rotation_deg: np.ndarray
    max_joint_translation_m: np.ndarray


def _rotation_step_degrees(rotations: np.ndarray) -> np.ndarray:
    relative = np.einsum(
        "tji,tjk->tik",
        rotations[:-1],
        rotations[1:],
        optimize=True,
    )
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1.0) * 0.5
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _isolated_outlier_mask(
    values: np.ndarray,
    absolute_mask: np.ndarray,
    *,
    minimum_ratio: float,
    radius: int = 5,
) -> np.ndarray:
    """Keep absolute threshold crossings that are isolated local spikes."""

    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(values.shape, dtype=bool)
    for index in np.flatnonzero(absolute_mask):
        left = values[max(0, index - radius) : index]
        right = values[index + 1 : min(len(values), index + radius + 1)]
        neighbors = np.concatenate((left, right))
        neighbors = neighbors[np.isfinite(neighbors)]
        baseline = float(np.median(neighbors)) if neighbors.size else 0.0
        result[index] = values[index] >= minimum_ratio * max(
            baseline,
            1.0e-8,
        )
    return result


def compute_transform_transition_quality(
    camera_transforms_world: np.ndarray,
    joint_transforms_world: Mapping[str, np.ndarray],
    *,
    confidences: Mapping[str, np.ndarray] | None = None,
    min_joint_confidence: float = 0.0,
    thresholds: TransformJumpThresholds | None = None,
) -> TransformTransitionQuality:
    """Measure and classify adjacent-frame transform discontinuities."""

    thresholds = thresholds or TransformJumpThresholds()
    camera = np.asarray(camera_transforms_world, dtype=np.float64)
    if camera.ndim != 3 or camera.shape[1:] != (4, 4):
        raise ValueError(
            f"camera_transforms_world must have shape [T,4,4], got {camera.shape}"
        )
    num_frames = camera.shape[0]
    if num_frames < 1:
        raise ValueError("camera_transforms_world cannot be empty")
    if num_frames == 1:
        empty = np.empty((0,), dtype=np.float64)
        return TransformTransitionQuality(
            valid=np.empty((0,), dtype=bool),
            camera_translation_m=empty,
            camera_rotation_deg=empty.copy(),
            max_joint_translation_m=empty.copy(),
        )

    camera_finite = np.isfinite(camera).all(axis=(1, 2))
    camera_translation = np.linalg.norm(
        np.diff(camera[:, :3, 3], axis=0),
        axis=-1,
    )
    camera_rotation = _rotation_step_degrees(camera[:, :3, :3])
    camera_transition_finite = camera_finite[:-1] & camera_finite[1:]
    camera_translation[~camera_transition_finite] = np.inf
    camera_rotation[~camera_transition_finite] = np.inf

    max_joint_translation = np.zeros(num_frames - 1, dtype=np.float64)
    joint_count_over_threshold = np.zeros(num_frames - 1, dtype=np.int64)
    any_valid_joint = np.zeros(num_frames - 1, dtype=bool)
    for name, values in joint_transforms_world.items():
        transform = np.asarray(values, dtype=np.float64)
        if transform.shape != camera.shape:
            raise ValueError(
                f"Joint '{name}' has shape {transform.shape}; expected {camera.shape}"
            )
        position = transform[:, :3, 3]
        finite = np.isfinite(transform).all(axis=(1, 2))
        endpoint_valid = finite[:-1] & finite[1:]
        if confidences is not None and name in confidences:
            confidence = np.asarray(confidences[name], dtype=np.float64).reshape(-1)
            if confidence.shape[0] != num_frames:
                raise ValueError(
                    f"Confidence '{name}' has length {confidence.shape[0]}; "
                    f"expected {num_frames}"
                )
            confident = np.isfinite(confidence) & (
                confidence > float(min_joint_confidence)
            )
            endpoint_valid &= confident[:-1] & confident[1:]
        step = np.linalg.norm(np.diff(position, axis=0), axis=-1)
        max_joint_translation = np.maximum(
            max_joint_translation,
            np.where(endpoint_valid, step, 0.0),
        )
        joint_count_over_threshold += endpoint_valid & (
            step > thresholds.joint_translation_m
        )
        any_valid_joint |= endpoint_valid

    max_joint_translation[~any_valid_joint] = 0.0
    camera_translation_jump = (
        camera_translation > thresholds.camera_translation_m
    )
    camera_rotation_jump = camera_rotation > thresholds.camera_rotation_deg
    joint_translation_jump = _isolated_outlier_mask(
        max_joint_translation,
        (max_joint_translation > thresholds.joint_translation_m)
        & (joint_count_over_threshold >= thresholds.min_joint_count),
        minimum_ratio=thresholds.local_outlier_ratio,
    )
    valid = camera_transition_finite & ~(
        camera_translation_jump
        | camera_rotation_jump
        | joint_translation_jump
    )
    return TransformTransitionQuality(
        valid=valid,
        camera_translation_m=camera_translation,
        camera_rotation_deg=camera_rotation,
        max_joint_translation_m=max_joint_translation,
    )


def valid_sampled_clip_starts(
    available_frame_indices: np.ndarray,
    *,
    num_frames: int,
    transition_valid: np.ndarray,
) -> np.ndarray:
    """Return sampled-index starts whose complete raw interval is valid."""

    available = np.asarray(available_frame_indices, dtype=np.int64)
    transition_valid = np.asarray(transition_valid, dtype=bool)
    if available.ndim != 1 or available.size == 0:
        raise ValueError("available_frame_indices must be a non-empty 1D array")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if transition_valid.ndim != 1 or transition_valid.size < int(available[-1]):
        raise ValueError(
            "transition_valid must cover every raw transition through the last "
            f"available frame; got {transition_valid.shape}, need at least "
            f"{int(available[-1])} transitions"
        )

    num_starts = max(1, available.size - int(num_frames) + 1)
    starts = np.arange(num_starts, dtype=np.int64)
    ends = np.minimum(starts + int(num_frames) - 1, available.size - 1)
    first_frames = available[starts]
    last_frames = available[ends]

    invalid_prefix = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(~transition_valid)]
    )
    invalid_counts = invalid_prefix[last_frames] - invalid_prefix[first_frames]
    return starts[invalid_counts == 0]
