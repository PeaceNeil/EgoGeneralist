from __future__ import annotations

from collections.abc import Mapping


EGODEX_INTRINSIC_WIDTH = 1920.0
EGODEX_INTRINSIC_HEIGHT = 1080.0
EGODEX_INTRINSIC_FOCAL = 736.6339


def scaled_egodex_camera_intrinsic(width: int, height: int) -> list[list[float]]:
    """Return the EgoDex camera calibration scaled to an output resolution."""
    scale_x = float(width) / EGODEX_INTRINSIC_WIDTH
    scale_y = float(height) / EGODEX_INTRINSIC_HEIGHT
    return [
        [EGODEX_INTRINSIC_FOCAL * scale_x, 0.0, float(width) / 2.0],
        [0.0, EGODEX_INTRINSIC_FOCAL * scale_y, float(height) / 2.0],
        [0.0, 0.0, 1.0],
    ]


def direct_input_paths(config: Mapping, task: Mapping) -> dict[str, str]:
    """Map public RGB/action inputs to the task's concrete video sources."""
    video_sources = task.get("video_sources", {})
    action_source = video_sources.get("action_video", "action_video")
    paths = {}
    if config.get("rgb_input"):
        paths["rgb"] = str(config["rgb_input"])
    if config.get("action_input"):
        paths[action_source] = str(config["action_input"])
    return paths


def validate_direct_inputs(config: Mapping, task: Mapping, *, is_i2v: bool) -> None:
    """Validate the inputs required for no-dataset EgoGeneralist inference."""
    paths = direct_input_paths(config, task)
    video_sources = task.get("video_sources", {})

    missing_full = [
        video_sources.get(modality, modality)
        for modality in task.get("full_conditions", [])
        if video_sources.get(modality, modality) not in paths
    ]
    if missing_full:
        raise ValueError(
            "Direct inference is missing full condition input(s): "
            f"{sorted(set(missing_full))}. Supply --rgb-input or --action-input."
        )

    if is_i2v:
        missing_first_frames = []
        for modality in task.get("first_frame_masks", []):
            source_name = video_sources.get(modality, modality)
            if source_name not in paths:
                missing_first_frames.append(source_name)
        if missing_first_frames:
            raise ValueError(
                "Wan2.2 I2V requires a real first-frame input for every modality row; "
                f"missing {sorted(set(missing_first_frames))}. "
                "Supply both --rgb-input and --action-input as required by the task."
            )

    if task.get("text", False) and not str(config.get("prompt", "")).strip():
        raise ValueError("This task requires --prompt when no EgoDex sample is used.")
