"""Shared decoder input-representation configuration helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.dataset.action_dataset import JOINT_PRESETS


SUPPORTED_DECODER_INPUT_REPRESENTATIONS = ("posegrid", "ego_view")
DECODER_JOINT_PRESETS = {
    "posegrid": "egodex_upper_body_hands",
    "ego_view": "egodex_shoulder_arms_hands",
}


def normalize_decoder_input_representation(value: str) -> str:
    representation = str(value).strip().lower()
    if representation not in SUPPORTED_DECODER_INPUT_REPRESENTATIONS:
        raise ValueError(
            "decoder input representation must be one of "
            f"{SUPPORTED_DECODER_INPUT_REPRESENTATIONS}, got '{value}'"
        )
    return representation


def decoder_joint_contract(representation: str) -> tuple[str, int]:
    representation = normalize_decoder_input_representation(representation)
    joint_preset = DECODER_JOINT_PRESETS[representation]
    return joint_preset, len(JOINT_PRESETS[joint_preset])


def validate_decoder_checkpoint_representation(
    checkpoint_path: str | Path,
    representation: str,
) -> None:
    """Reject a known representation mismatch while allowing legacy weights."""
    representation = normalize_decoder_input_representation(representation)
    metadata_path = Path(checkpoint_path).parent / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        return
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    recorded = metadata.get("input_representation")
    if (
        metadata.get("model_family") == "wan_skeleton_latent_action_decoder"
        and recorded is not None
        and recorded != representation
    ):
        raise ValueError(
            f"Decoder checkpoint was trained with '{recorded}', but the current "
            f"configuration requests '{representation}'."
        )
    recorded_joint_preset = metadata.get("joint_preset")
    expected_joint_preset, _ = decoder_joint_contract(representation)
    if (
        metadata.get("model_family") == "wan_skeleton_latent_action_decoder"
        and recorded_joint_preset is not None
        and recorded_joint_preset != expected_joint_preset
    ):
        raise ValueError(
            f"Decoder checkpoint uses joint preset '{recorded_joint_preset}', but "
            f"'{representation}' requires '{expected_joint_preset}'."
        )


def _decoder_modalities(modalities: list[str] | tuple[str, ...]) -> list[str]:
    result: list[str] = []
    for modality in modalities:
        normalized = (
            "action_video"
            if modality in {"posegrid", "ego_view", "action_video"}
            else str(modality)
        )
        if normalized not in result:
            result.append(normalized)
    if "action_video" not in result:
        result.insert(0, "action_video")
    if "action" not in result:
        result.append("action")
    return result


def configure_decoder_input(
    config: dict[str, Any],
    representation_override: str | None = None,
) -> str | None:
    """Normalize a decoder config in place and return the selected renderer.

    Non-decoder training configs are deliberately left untouched, allowing the
    generic training entry point to call this helper unconditionally.
    """
    if config.get("model", {}).get("name") != "WanSkeletonLatentActionDecoder":
        if representation_override is not None:
            raise ValueError(
                "--decoder_input_representation is only valid for "
                "WanSkeletonLatentActionDecoder configs"
            )
        return None

    configured = config.get("decoder_input_representation", "posegrid")
    representation = normalize_decoder_input_representation(
        representation_override if representation_override is not None else configured
    )
    config["decoder_input_representation"] = representation
    joint_preset, num_joints = decoder_joint_contract(representation)

    for split_key in ("dataset", "val_dataset"):
        split = config[split_key]
        split["name"] = "EgoDexOnlineActionVideoDataset"
        params = split.setdefault("params", {})
        params["modalities"] = _decoder_modalities(
            params.get("modalities", ["action_video", "action"])
        )
        params["action_video_representation"] = representation
        params["action_joint_preset"] = joint_preset

    model_params = config["model"].setdefault("params", {})
    model_params["skeleton_key"] = "action_video"
    model_params["input_representation"] = representation
    model_params["joint_preset"] = joint_preset
    model_params["num_joints"] = num_joints

    for callback in config.get("callbacks", []):
        params = callback.get("params", {})
        if callback.get("name") == "SkeletonLatentActionReconstructionCallback":
            params["joint_preset"] = joint_preset
        for path_key in ("logging_dir", "output_path"):
            value = params.get(path_key)
            if isinstance(value, str):
                params[path_key] = value.replace("{representation}", representation)
    return representation
