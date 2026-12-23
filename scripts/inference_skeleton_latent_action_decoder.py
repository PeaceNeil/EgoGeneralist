import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from decord import VideoReader, cpu
from safetensors.torch import load_file
from torchvision.io import write_video

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import EgoDexOnlineActionVideoDataset  # noqa: E402
from src.dataset.action_dataset import JOINT_PRESETS  # noqa: E402
from src.dataset.clip_sampling import resolve_episode_frame_stride  # noqa: E402
from src.action_preview import (  # noqa: E402
    align_prediction_to_reference_camera,
    render_hand_camera_overlay,
)
from src.decoder_input import (  # noqa: E402
    SUPPORTED_DECODER_INPUT_REPRESENTATIONS,
    decoder_joint_contract,
    normalize_decoder_input_representation,
    validate_decoder_checkpoint_representation,
)
from src.models.skeleton_latent_action_decoder import WanSkeletonLatentActionDecoder  # noqa: E402
from src.trainers.egogeneralist_trainer import SkeletonLatentActionReconstructionCallback  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def frame_indices(
    total_frames: int,
    num_frames: int,
    frame_stride: int,
    start_frame: int,
    short_episode_fallback_stride: int | None = None,
) -> torch.Tensor:
    effective_stride = resolve_episode_frame_stride(
        total_frames,
        num_frames,
        frame_stride,
        short_episode_fallback_stride,
    )
    if effective_stride is None:
        raise ValueError(
            f"Video has {total_frames} frames and cannot provide {num_frames} "
            "strictly increasing samples"
        )
    available = torch.arange(0, total_frames, effective_stride, dtype=torch.long)
    start_frame = max(0, int(start_frame))
    start_idx = min(start_frame, max(0, len(available) - 1))
    indices = available[start_idx : start_idx + num_frames]
    if len(indices) < num_frames:
        raise ValueError(
            f"start_frame={start_frame} leaves only {len(indices)} sampled frames"
        )
    return indices


def load_video(
    path: str,
    height: int,
    width: int,
    num_frames: int,
    frame_stride: int,
    start_frame: int,
    short_episode_fallback_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    vr = VideoReader(path, ctx=cpu(0))
    if len(vr) == 0:
        raise ValueError(f"Empty video: {path}")
    indices = frame_indices(
        len(vr),
        num_frames,
        frame_stride,
        start_frame,
        short_episode_fallback_stride,
    )
    video = torch.from_numpy(vr.get_batch(indices.tolist()).asnumpy()).float() / 255.0
    video = video.permute(0, 3, 1, 2)
    video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
    video = video.permute(1, 0, 2, 3).contiguous()
    return video * 2.0 - 1.0, indices


def build_model(config: dict, checkpoint: str, device: torch.device) -> WanSkeletonLatentActionDecoder:
    representation = normalize_decoder_input_representation(
        config.get("decoder_input_representation", "posegrid")
    )
    model_config = dict(config["model"])
    model_config["skeleton_key"] = "action_video"
    model_config["input_representation"] = representation
    model = WanSkeletonLatentActionDecoder(**model_config)
    validate_decoder_checkpoint_representation(checkpoint, representation)
    state_dict = load_file(checkpoint, device="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if not key.startswith("wan_vae.")]
    if missing or unexpected:
        raise ValueError(
            "Decoder checkpoint is incompatible with the action+camera architecture. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )
    model.to(device)
    model.eval()
    return model


def action_to_npz_dict(
    action: torch.Tensor,
    joint_names: tuple[str, ...],
    metadata: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    action_np = action.detach().cpu().float().numpy()
    result = {name: action_np[:, idx] for idx, name in enumerate(joint_names)}
    if metadata:
        result.update(metadata)
    return result


def camera_pose_to_npz_dict(
    camera_pose: torch.Tensor,
    metadata: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    pose = camera_pose.detach().cpu().float().numpy()
    rotation_columns = pose[:, 3:].reshape(-1, 3, 2)
    first = rotation_columns[:, :, 0]
    first /= np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = rotation_columns[:, :, 1]
    second -= np.sum(first * second, axis=-1, keepdims=True) * first
    second /= np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    rotation = np.stack([first, second, third], axis=-1)
    transforms = np.tile(np.eye(4, dtype=np.float32), (len(pose), 1, 1))
    transforms[:, :3, :3] = rotation
    transforms[:, :3, 3] = pose[:, :3]
    result = {
        "translation_m": pose[:, :3],
        "rotation6d": pose[:, 3:],
        "T_clip_start_camera_from_current_camera": transforms,
        "transform_convention": np.asarray("T_clip_start_camera_from_current_camera"),
    }
    if metadata:
        result.update(metadata)
    return result


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def compute_metrics(model, gt: torch.Tensor, recon: torch.Tensor, mask: torch.Tensor | None) -> dict[str, float]:
    losses = model.reconstruction_losses(recon, gt, mask)
    pos_err = torch.linalg.norm(recon[..., :3] - gt[..., :3], dim=-1)
    rot_mse = (recon[..., 3:] - gt[..., 3:]).pow(2).mean(dim=-1) if gt.shape[-1] > 3 else torch.zeros_like(pos_err)
    return {
        "loss": float(losses["recon_loss"].detach().cpu()),
        "position_loss": float(losses["position_loss"].detach().cpu()),
        "rotation_loss": float(losses["rotation_loss"].detach().cpu()),
        "velocity_loss": float(losses["velocity_loss"].detach().cpu()),
        "position_l2_mean": float(masked_mean(pos_err, mask).detach().cpu()),
        "rotation_mse_mean": float(masked_mean(rot_mse, mask).detach().cpu()),
    }


def compute_camera_metrics(
    model,
    gt: torch.Tensor,
    recon: torch.Tensor,
    mask: torch.Tensor | None,
) -> dict[str, float]:
    losses = model.camera_reconstruction_losses(recon, gt, mask)
    position_error = torch.linalg.norm(recon[..., :3] - gt[..., :3], dim=-1)
    rotation_mse = (recon[..., 3:] - gt[..., 3:]).pow(2).mean(dim=-1)
    return {
        **{key: float(value.detach().cpu()) for key, value in losses.items()},
        "camera_position_l2_mean": float(
            masked_mean(position_error, mask).detach().cpu()
        ),
        "camera_rotation_mse_mean": float(
            masked_mean(rotation_mse, mask).detach().cpu()
        ),
    }


def render_preview(
    action_video_input: torch.Tensor,
    gt_or_recon: torch.Tensor,
    recon: torch.Tensor,
    action_mask: torch.Tensor | None,
    gt_or_recon_camera_pose: torch.Tensor,
    recon_camera_pose: torch.Tensor,
    camera_mask: torch.Tensor | None,
    input_video_output_path: Path,
    action_output_path: Path,
    config: dict,
):
    renderer = SkeletonLatentActionReconstructionCallback(
        fps=int(config.get("fps", 15)),
        canvas_size=int(config.get("canvas_size", 384)),
        view_extent=float(config.get("view_extent", 0.95)),
        canonical_view_extent=float(config.get("canonical_view_extent", 1.5)),
        render_center_camera=tuple(
            config.get("action", {}).get(
                "posegrid_render_center", [0.0, 0.30, 0.17]
            )
        ),
        joint_preset=config.get("action", {}).get(
            "joint_preset", "egodex_upper_body_hands"
        ),
        log_to_tensorboard=False,
    )
    input_video = torch.from_numpy(
        renderer._posegrid_rgb_frames(action_video_input)
    )
    action_video = renderer._render_canonical_video(
        gt_or_recon,
        recon,
        action_mask,
        gt_camera_pose=gt_or_recon_camera_pose,
        pred_camera_pose=recon_camera_pose,
        camera_mask=camera_mask,
    )
    input_video_output_path.parent.mkdir(parents=True, exist_ok=True)
    write_video(
        str(input_video_output_path),
        input_video,
        fps=int(config.get("fps", 15)),
        video_codec="h264",
    )
    write_video(
        str(action_output_path),
        action_video,
        fps=int(config.get("fps", 15)),
        video_codec="h264",
    )


def write_metrics_csv(path: Path, rows: list[dict[str, float | str]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sample_name"] + sorted(k for k in rows[0] if k != "sample_name")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/skeleton_latent_action_decoder_inference.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--video", default=None)
    parser.add_argument(
        "--rgb_video",
        default=None,
        help="Optional RGB background for projecting decoded joints. Requires a raw EgoDex reference.",
    )
    parser.add_argument("--raw_root", default=None)
    parser.add_argument("--split_names_root", default=None)
    parser.add_argument("--sample_name", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--start_frame", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument(
        "--decoder_input_representation",
        choices=SUPPORTED_DECODER_INPUT_REPRESENTATIONS,
        default=None,
        help="Override the decoder input representation (PoseGrid or ego-view).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.checkpoint is not None:
        config["checkpoint"] = args.checkpoint
    if args.video is not None:
        config["input_video"] = args.video
    if args.rgb_video is not None:
        config["rgb_video"] = args.rgb_video
    if args.raw_root is not None:
        config["egodex_raw_root"] = args.raw_root
    if args.split_names_root is not None:
        config["split_names_root"] = args.split_names_root or None
    if args.sample_name is not None:
        config["sample_name"] = args.sample_name
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.start_frame is not None:
        config.setdefault("video", {})["start_frame"] = args.start_frame
    if args.fps is not None:
        config["fps"] = args.fps
    if args.decoder_input_representation is not None:
        config["decoder_input_representation"] = args.decoder_input_representation
    representation = normalize_decoder_input_representation(
        config.get("decoder_input_representation", "posegrid")
    )
    config["decoder_input_representation"] = representation
    joint_preset, num_joints = decoder_joint_contract(representation)
    config.setdefault("action", {})["joint_preset"] = joint_preset
    config.setdefault("model", {})["joint_preset"] = joint_preset
    config["model"]["num_joints"] = num_joints

    use_raw_reference = bool(
        config.get("egodex_raw_root") and config.get("sample_name")
    )
    if not use_raw_reference and not config.get("input_video"):
        raise ValueError(
            "Set egodex_raw_root + sample_name for evaluated raw data, or set "
            "input_video/--video to decode a generated action video."
        )
    if not config.get("checkpoint"):
        raise ValueError("Set checkpoint in config or pass --checkpoint.")

    device_name = config.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    video_cfg = config["video"]
    action_cfg = config["action"]
    joint_names = tuple(JOINT_PRESETS[action_cfg.get("joint_preset", "egodex_upper_body_hands")])
    model = build_model(config, config["checkpoint"], device)

    gt_action = None
    gt_mask = None
    gt_camera_pose = None
    gt_camera_mask = None
    camera_intrinsic = None
    reference_rgb = None
    action_metadata = {
        "coordinate_frame": np.asarray("opencv_clip_start_camera"),
    }
    if use_raw_reference:
        raw_dataset = EgoDexOnlineActionVideoDataset(
            root=config["egodex_raw_root"],
            split_names_root=config.get("split_names_root"),
            modalities=("rgb", "action_video", "action"),
            action_video_representation=representation,
            height=int(video_cfg["height"]),
            width=int(video_cfg["width"]),
            num_frames=int(video_cfg["num_frames"]),
            frame_stride=int(video_cfg.get("frame_stride", 1)),
            short_episode_fallback_stride=video_cfg.get(
                "short_episode_fallback_stride"
            ),
            sample_mode="head",
            start_frame=int(video_cfg.get("start_frame", 0)),
            action_joint_preset=action_cfg.get("joint_preset", "egodex_upper_body_hands"),
            action_include_rotation=bool(action_cfg.get("include_rotation", True)),
            action_position_scale=float(action_cfg.get("position_scale", 1.0)),
            min_joint_confidence=float(action_cfg.get("min_joint_confidence", 0.0)),
            posegrid_view_extent=float(action_cfg.get("posegrid_view_extent", 0.95)),
            posegrid_render_center=action_cfg.get("posegrid_render_center", [0.0, 0.30, 0.17]),
            posegrid_draw_camera_frustum=bool(
                action_cfg.get("posegrid_draw_camera_frustum", True)
            ),
            posegrid_panel_separator_thickness=int(
                action_cfg.get("posegrid_panel_separator_thickness", 2)
            ),
            ego_view_render_anchors=bool(
                action_cfg.get("ego_view_render_anchors", True)
            ),
            ego_view_line_thickness=int(
                action_cfg.get("ego_view_line_thickness", 2)
            ),
            ego_view_joint_radius=float(
                action_cfg.get("ego_view_joint_radius", 3.5)
            ),
            ego_view_anchor_radius=int(action_cfg.get("ego_view_anchor_radius", 3)),
            ego_view_max_fragment_pixels=float(
                action_cfg.get("ego_view_max_fragment_pixels", 4.0)
            ),
        )
        matching = [
            index for index, sample in enumerate(raw_dataset.samples)
            if sample["name"] == config["sample_name"]
        ]
        if not matching:
            raise ValueError(f"Sample '{config['sample_name']}' is not in the selected split")
        raw_sample = raw_dataset[matching[0]]
        sample_name = raw_sample["sample_name"]
        gt_action = raw_sample["action"].unsqueeze(0).to(device)
        gt_mask = raw_sample["action_mask"].unsqueeze(0).to(device)
        gt_camera_pose = raw_sample["camera_pose"].unsqueeze(0).to(device)
        gt_camera_mask = raw_sample["camera_pose_mask"].unsqueeze(0).to(device)
        camera_intrinsic = raw_sample["camera_intrinsic"]
        reference_rgb = raw_sample["rgb"]
        source_indices = raw_sample["source_frame_indices"]
        action_metadata.update(
            {
                "source_frame_indices": source_indices.numpy(),
                "transform_start_camera_from_world": raw_sample[
                    "transform_start_camera_from_world"
                ].numpy(),
            }
        )
        if config.get("input_video"):
            input_video = config["input_video"]
            skeleton_video, indices = load_video(
                input_video,
                int(video_cfg["height"]),
                int(video_cfg["width"]),
                int(video_cfg["num_frames"]),
                int(video_cfg.get("frame_stride", 1)),
                0,
                video_cfg.get("short_episode_fallback_stride"),
            )
            input_description = (
                f"{input_video} with raw EgoDex reference {sample_name} "
                f"@ {raw_sample['clip_start_frame']}"
            )
        else:
            skeleton_video = raw_sample["action_video"]
            indices = source_indices
            input_description = (
                f"raw EgoDex {sample_name} @ {raw_sample['clip_start_frame']}"
            )
    else:
        input_video = config["input_video"]
        sample_name = Path(input_video).stem
        skeleton_video, indices = load_video(
            input_video,
            int(video_cfg["height"]),
            int(video_cfg["width"]),
            int(video_cfg["num_frames"]),
            int(video_cfg.get("frame_stride", 1)),
            int(video_cfg.get("start_frame", 0)),
            video_cfg.get("short_episode_fallback_stride"),
        )
        input_description = input_video

    if config.get("rgb_video"):
        if not use_raw_reference:
            raise ValueError(
                "--rgb_video requires --raw_root and --sample_name so camera "
                "intrinsics and reference camera poses are available."
            )
        reference_rgb, _ = load_video(
            config["rgb_video"],
            int(video_cfg["height"]),
            int(video_cfg["width"]),
            int(video_cfg["num_frames"]),
            int(video_cfg.get("frame_stride", 1)),
            0,
            video_cfg.get("short_episode_fallback_stride"),
        )
    with torch.no_grad():
        latents, _ = model.encode(skeleton_video.unsqueeze(0))
        recon, recon_camera_pose = model.decode_with_camera(
            latents, num_frames=int(video_cfg["num_frames"])
        )

    sample_dir = output_dir / sample_name
    sample_dir.mkdir(parents=True, exist_ok=True)
    if config.get("save_latents", True):
        torch.save({"latents": latents.detach().cpu(), "indices": indices, "sample_name": sample_name}, sample_dir / "wan_latents.pt")
    if config.get("save_action_npz", True):
        np.savez(
            sample_dir / "decoded_action.npz",
            **action_to_npz_dict(recon[0], joint_names, action_metadata),
        )
        np.savez(
            sample_dir / "decoded_camera_pose.npz",
            **camera_pose_to_npz_dict(recon_camera_pose[0], action_metadata),
        )

    metrics = None
    if gt_action is not None:
        gt_action = gt_action.to(device=device, dtype=recon.dtype)
        gt_mask = gt_mask.to(device=device, dtype=recon.dtype)
        metrics = compute_metrics(model, gt_action, recon, gt_mask)
        gt_camera_pose = gt_camera_pose.to(device=device, dtype=recon_camera_pose.dtype)
        gt_camera_mask = gt_camera_mask.to(device=device, dtype=recon_camera_pose.dtype)
        metrics.update(
            compute_camera_metrics(
                model, gt_camera_pose, recon_camera_pose, gt_camera_mask
            )
        )
        np.savez(
            sample_dir / "gt_action.npz",
            **action_to_npz_dict(gt_action[0], joint_names, action_metadata),
        )
        np.savez(
            sample_dir / "gt_camera_pose.npz",
            **camera_pose_to_npz_dict(gt_camera_pose[0], action_metadata),
        )
        with open(sample_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        write_metrics_csv(output_dir / "metrics.csv", [{"sample_name": sample_name, **metrics}])

    if config.get("render_video", True):
        reference = gt_action[0] if gt_action is not None else recon[0]
        camera_reference = (
            gt_camera_pose[0] if gt_camera_pose is not None else recon_camera_pose[0]
        )
        preview_camera_mask = (
            gt_camera_mask[0] if gt_camera_mask is not None else None
        )
        input_video_name = f"{representation}_input.mp4"
        render_preview(
            skeleton_video,
            reference,
            recon[0],
            None if gt_mask is None else gt_mask[0],
            camera_reference,
            recon_camera_pose[0],
            preview_camera_mask,
            sample_dir / input_video_name,
            sample_dir / "decoded_action_preview.mp4",
            config,
        )
        if (
            reference_rgb is not None
            and gt_camera_pose is not None
            and camera_intrinsic is not None
        ):
            aligned_action, _ = align_prediction_to_reference_camera(
                recon[0], recon_camera_pose[0], gt_camera_pose[0]
            )
            overlay_video = render_hand_camera_overlay(
                reference_rgb,
                aligned_action,
                gt_camera_pose[0],
                camera_intrinsic,
                action_mask=None if gt_mask is None else gt_mask[0],
                joint_names=joint_names,
            )
            write_video(
                str(sample_dir / "decoded_action_rgb_overlay.mp4"),
                ((overlay_video * 0.5 + 0.5).clamp(0, 1) * 255)
                .permute(1, 2, 3, 0)
                .to(torch.uint8),
                fps=int(config.get("fps", 15)),
                video_codec="h264",
            )

    print(f"Loaded checkpoint: {config['checkpoint']}")
    print(f"Decoder input representation: {representation}")
    print(f"Input: {input_description}")
    print(f"Saved decoded action to: {sample_dir / 'decoded_action.npz'}")
    print(f"Saved decoded camera pose to: {sample_dir / 'decoded_camera_pose.npz'}")
    print(f"Saved action-video input to: {sample_dir / f'{representation}_input.mp4'}")
    print(f"Saved preview to: {sample_dir / 'decoded_action_preview.mp4'}")
    if reference_rgb is not None and gt_camera_pose is not None:
        print(
            "Saved decoded RGB overlay to: "
            f"{sample_dir / 'decoded_action_rgb_overlay.mp4'}"
        )
    if metrics:
        print(
            f"Metrics: pos_l2={metrics['position_l2_mean']:.6f}, "
            f"rot_mse={metrics['rotation_mse_mean']:.6f}, loss={metrics['loss']:.6f}"
        )


if __name__ == "__main__":
    main()
