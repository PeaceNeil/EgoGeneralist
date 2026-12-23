import json
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from src.dataset.action_dataset import JOINT_PRESETS
from src.decoder_input import (
    normalize_decoder_input_representation,
    validate_decoder_checkpoint_representation,
)
from .model_manager import ModelManager


class ResidualSpatioTemporalBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=0)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=0)
        self.dropout = nn.Dropout3d(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
        x = self.conv1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
        x = self.conv2(x)
        return self.act(residual + x)


class ResidualTemporalReplicateBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=0)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.pad(x, (1, 1), mode="replicate")
        x = self.conv1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = F.pad(x, (1, 1), mode="replicate")
        x = self.conv2(x)
        return self.act(residual + x)


class WanSkeletonLatentActionDecoder(nn.Module):
    """Decode true 3D action from frozen Wan VAE latents of a skeleton video.

    The input video is a dense multi-view skeleton composite. Wan VAE is kept
    frozen, so the trainable module learns two explicit outputs:
        skeleton video Wan latent -> joint action [T, J, xyz + rotation6d]
                                  + camera pose [T, xyz + rotation6d].
    """

    def __init__(
        self,
        model_paths: str | list[str],
        skeleton_key: str = "posegrid",
        input_representation: str | None = None,
        action_key: str = "action",
        camera_key: str = "camera_pose",
        joint_preset: str | None = None,
        joint_names: list[str] | tuple[str, ...] | None = None,
        num_joints: int = 68,
        joint_feature_dim: int = 9,
        camera_feature_dim: int = 9,
        num_frames: int = 41,
        latent_channels: int = 16,
        hidden_dim: int = 384,
        num_spatial_layers: int = 3,
        num_temporal_layers: int = 4,
        pooled_height: int = 12,
        pooled_width: int = 16,
        dropout: float = 0.0,
        torch_dtype: str | torch.dtype = "bfloat16",
        tiled: bool = False,
        tile_size: list[int] | tuple[int, int] = (34, 34),
        tile_stride: list[int] | tuple[int, int] = (18, 16),
        mask_reconstruction_loss: bool = True,
        position_loss_weight: float = 1.0,
        rotation_loss_weight: float = 0.3,
        velocity_loss_weight: float = 0.5,
        camera_loss_weight: float = 1.0,
        camera_position_loss_weight: float = 1.0,
        camera_rotation_loss_weight: float = 0.3,
        camera_velocity_loss_weight: float = 0.5,
        hand_joint_weight: float = 5.0,
        fingertip_joint_weight: float = 10.0,
        resume_from_checkpoint: str | None = None,
    ):
        super().__init__()
        self.skeleton_key = str(skeleton_key)
        self.input_representation = normalize_decoder_input_representation(
            input_representation or (
                self.skeleton_key
                if self.skeleton_key in {"posegrid", "ego_view"}
                else "posegrid"
            )
        )
        self.action_key = str(action_key)
        self.camera_key = str(camera_key)
        self.num_joints = int(num_joints)
        self.joint_preset = str(joint_preset or "egodex_upper_body_hands")
        if joint_names is None:
            if self.joint_preset not in JOINT_PRESETS:
                raise ValueError(
                    f"Unknown joint_preset '{self.joint_preset}'. "
                    f"Available: {sorted(JOINT_PRESETS)}"
                )
            preset_joint_names = tuple(JOINT_PRESETS[self.joint_preset])
            if joint_preset is not None and self.num_joints != len(preset_joint_names):
                raise ValueError(
                    f"num_joints={self.num_joints} does not match joint_preset "
                    f"'{self.joint_preset}' ({len(preset_joint_names)} joints)"
                )
            if self.num_joints > len(preset_joint_names):
                raise ValueError(
                    f"num_joints={self.num_joints} exceeds joint_preset "
                    f"'{self.joint_preset}' ({len(preset_joint_names)} joints)"
                )
            self.joint_names = preset_joint_names[: self.num_joints]
        else:
            self.joint_names = tuple(str(name) for name in joint_names)
            if self.num_joints != len(self.joint_names):
                raise ValueError(
                    f"num_joints={self.num_joints} does not match explicit "
                    f"joint_names ({len(self.joint_names)} joints)"
                )
        self.joint_feature_dim = int(joint_feature_dim)
        self.camera_feature_dim = int(camera_feature_dim)
        self.num_frames = int(num_frames)
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.pooled_height = int(pooled_height)
        self.pooled_width = int(pooled_width)
        self.tiled = bool(tiled)
        self.tile_size = tuple(tile_size)
        self.tile_stride = tuple(tile_stride)
        self.mask_reconstruction_loss = bool(mask_reconstruction_loss)
        self.position_loss_weight = float(position_loss_weight)
        self.rotation_loss_weight = float(rotation_loss_weight)
        self.velocity_loss_weight = float(velocity_loss_weight)
        self.camera_loss_weight = float(camera_loss_weight)
        self.camera_position_loss_weight = float(camera_position_loss_weight)
        self.camera_rotation_loss_weight = float(camera_rotation_loss_weight)
        self.camera_velocity_loss_weight = float(camera_velocity_loss_weight)

        self.wan_vae = self._build_wan_vae(model_paths, torch_dtype)

        self.input_proj = nn.Conv3d(self.latent_channels, self.hidden_dim, kernel_size=1)
        self.spatial_encoder = nn.Sequential(
            *[ResidualSpatioTemporalBlock(self.hidden_dim, dropout=dropout) for _ in range(num_spatial_layers)]
        )
        self.temporal_proj = nn.Conv1d(
            self.hidden_dim * self.pooled_height * self.pooled_width,
            self.hidden_dim,
            kernel_size=1,
        )
        self.temporal_encoder = nn.Sequential(
            *[ResidualTemporalReplicateBlock(self.hidden_dim, dropout=dropout) for _ in range(num_temporal_layers)]
        )
        self.joint_embedding = nn.Parameter(torch.zeros(1, self.num_joints, self.hidden_dim, 1))
        self.joint_decoder = nn.Sequential(
            *[ResidualTemporalReplicateBlock(self.hidden_dim, dropout=dropout) for _ in range(num_temporal_layers)]
        )
        self.output_proj = nn.Conv1d(self.hidden_dim, self.joint_feature_dim, kernel_size=1)
        self.camera_output_proj = nn.Conv1d(
            self.hidden_dim, self.camera_feature_dim, kernel_size=1
        )
        nn.init.normal_(self.joint_embedding, mean=0.0, std=0.02)

        self.register_buffer(
            "joint_loss_weight",
            self._build_joint_loss_weight(hand_joint_weight, fingertip_joint_weight),
            persistent=False,
        )
        self.last_metrics: dict[str, float] = {}
        if resume_from_checkpoint is not None:
            self._load_decoder_checkpoint(resume_from_checkpoint)

    def _load_decoder_checkpoint(self, checkpoint_path: str) -> None:
        validate_decoder_checkpoint_representation(
            checkpoint_path, self.input_representation
        )
        state_dict = load_file(checkpoint_path, device="cpu")
        missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)
        missing_decoder_keys = [
            key for key in missing_keys if not key.startswith("wan_vae.")
        ]
        if missing_decoder_keys or unexpected_keys:
            raise ValueError(
                "Decoder checkpoint is incompatible with the current architecture. "
                f"Missing decoder keys: {missing_decoder_keys}; "
                f"unexpected keys: {unexpected_keys}."
            )
        print(f"[SkeletonLatentActionDecoder] Resumed weights from {checkpoint_path}")

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model_family": "wan_skeleton_latent_action_decoder",
            "input_representation": self.input_representation,
            "skeleton_key": self.skeleton_key,
            "joint_preset": self.joint_preset,
            "joint_names": list(self.joint_names),
            "num_joints": self.num_joints,
            "joint_feature_dim": self.joint_feature_dim,
            "camera_feature_dim": self.camera_feature_dim,
            "num_frames": self.num_frames,
        }

    def _parse_torch_dtype(self, value: str | torch.dtype) -> torch.dtype:
        if isinstance(value, torch.dtype):
            return value
        value = str(value).lower()
        if value in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if value in {"fp16", "float16", "half"}:
            return torch.float16
        if value in {"fp32", "float32", "float"}:
            return torch.float32
        raise ValueError(f"Unknown torch_dtype: {value}")

    def _parse_model_paths(self, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("["):
                return [str(path) for path in json.loads(value)]
            return [value]
        return [str(path) for path in value]

    def _build_wan_vae(self, model_paths: str | list[str], torch_dtype: str | torch.dtype):
        paths = self._parse_model_paths(model_paths)
        dtype = self._parse_torch_dtype(torch_dtype)
        manager = ModelManager(torch_dtype=dtype, device="cpu")
        manager.load_models(paths, model_names=["wan_video_vae"], device="cpu", torch_dtype=dtype)
        vae = manager.fetch_model("wan_video_vae")
        if vae is None:
            raise ValueError(f"Failed to load Wan VAE from: {paths}")
        vae.eval()
        for param in vae.parameters():
            param.requires_grad_(False)
        print(f"[SkeletonLatentActionDecoder] Loaded frozen Wan VAE: {paths}")
        return vae

    def _build_joint_loss_weight(self, hand_joint_weight: float, fingertip_joint_weight: float) -> torch.Tensor:
        weights = torch.ones(self.num_joints, dtype=torch.float32)
        for idx, name in enumerate(self.joint_names):
            lower = name.lower()
            is_finger = "finger" in lower or "thumb" in lower
            is_hand_root = lower.endswith("hand")
            if is_finger or is_hand_root:
                weights[idx] = float(hand_joint_weight)
            if lower.endswith("tip"):
                weights[idx] = float(fingertip_joint_weight)
        return weights.view(1, 1, self.num_joints)

    def encode(self, skeleton_video: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Encode skeleton video [B,3,T,H,W] to frozen Wan latent."""
        device = next(self.parameters()).device
        vae_dtype = next(self.wan_vae.parameters()).dtype
        skeleton_video = skeleton_video.to(device=device, dtype=vae_dtype)
        with torch.no_grad():
            latents = self.wan_vae.encode(
                skeleton_video,
                device=device,
                tiled=self.tiled,
                tile_size=self.tile_size,
                tile_stride=self.tile_stride,
            )
        latents = latents.to(device=device, dtype=next(self.input_proj.parameters()).dtype)
        return latents, None

    def _decode_temporal_features(
        self, latents: torch.Tensor, num_frames: int
    ) -> torch.Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Expected Wan latents [B,C,L,H,W], got {tuple(latents.shape)}")
        b = latents.shape[0]
        x = self.input_proj(latents)
        x = self.spatial_encoder(x)
        x = F.adaptive_avg_pool3d(x, (x.shape[2], self.pooled_height, self.pooled_width))
        x = x.permute(0, 2, 1, 3, 4).reshape(
            b,
            x.shape[2],
            self.hidden_dim * self.pooled_height * self.pooled_width,
        )
        x = x.transpose(1, 2)
        x = self.temporal_proj(x)
        x = self.temporal_encoder(x)
        return F.interpolate(x, size=num_frames, mode="linear", align_corners=False)

    def decode_with_camera(
        self, latents: torch.Tensor, num_frames: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode joint action and relative ``T_C0_Ct`` camera pose."""
        num_frames = self.num_frames if num_frames is None else int(num_frames)
        b = latents.shape[0]
        x = self._decode_temporal_features(latents, num_frames)
        camera_pose = self.camera_output_proj(x).transpose(1, 2)

        action = x[:, None] + self.joint_embedding.to(device=x.device, dtype=x.dtype)
        action = action.reshape(b * self.num_joints, self.hidden_dim, num_frames)
        action = self.joint_decoder(action)
        action = self.output_proj(action).transpose(1, 2)
        action = action.reshape(
            b, self.num_joints, num_frames, self.joint_feature_dim
        ).permute(0, 2, 1, 3)
        return action, camera_pose

    def decode(self, latents: torch.Tensor, num_frames: int | None = None) -> torch.Tensor:
        """Backward-compatible action-only decode interface."""
        action, _ = self.decode_with_camera(latents, num_frames=num_frames)
        return action

    def reconstruct_from_batch(self, data: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        action = data[self.action_key].to(next(self.parameters()).device)
        action = action.to(dtype=next(self.parameters()).dtype)
        skeleton_video = data[self.skeleton_key]
        latents, _ = self.encode(skeleton_video)
        recon = self.decode(latents, num_frames=action.shape[1])
        return action, recon

    def reconstruct_all_from_batch(
        self, data: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action = data[self.action_key].to(next(self.parameters()).device)
        camera_pose = data[self.camera_key].to(next(self.parameters()).device)
        dtype = next(self.parameters()).dtype
        action = action.to(dtype=dtype)
        camera_pose = camera_pose.to(dtype=dtype)
        latents, _ = self.encode(data[self.skeleton_key])
        recon_action, recon_camera_pose = self.decode_with_camera(
            latents, num_frames=action.shape[1]
        )
        return action, camera_pose, recon_action, recon_camera_pose

    def _weighted_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        feature_dim: int,
    ) -> torch.Tensor:
        weight = self.joint_loss_weight.to(device=pred.device, dtype=pred.dtype)
        if mask is not None and self.mask_reconstruction_loss:
            weight = weight * mask
        else:
            weight = weight.expand(pred.shape[0], pred.shape[1], -1)
        weight = weight[..., None]
        return ((pred - target) ** 2 * weight).sum() / (weight.sum() * feature_dim).clamp_min(1.0)

    def reconstruction_losses(
        self,
        recon: torch.Tensor,
        action: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        pos_loss = self._weighted_mse(recon[..., :3], action[..., :3], mask, feature_dim=3)
        if self.joint_feature_dim > 3:
            rot_loss = self._weighted_mse(
                recon[..., 3:],
                action[..., 3:],
                mask,
                feature_dim=self.joint_feature_dim - 3,
            )
        else:
            rot_loss = torch.zeros((), device=action.device, dtype=action.dtype)

        if action.shape[1] > 1:
            recon_vel = recon[:, 1:, :, :3] - recon[:, :-1, :, :3]
            action_vel = action[:, 1:, :, :3] - action[:, :-1, :, :3]
            velocity_mask = mask[:, 1:] * mask[:, :-1] if mask is not None else None
            velocity_loss = self._weighted_mse(recon_vel, action_vel, velocity_mask, feature_dim=3)
        else:
            velocity_loss = torch.zeros((), device=action.device, dtype=action.dtype)

        recon_loss = (
            self.position_loss_weight * pos_loss
            + self.rotation_loss_weight * rot_loss
            + self.velocity_loss_weight * velocity_loss
        )
        return {
            "recon_loss": recon_loss,
            "position_loss": pos_loss,
            "rotation_loss": rot_loss,
            "velocity_loss": velocity_loss,
        }

    @staticmethod
    def _masked_camera_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        values = (pred - target) ** 2
        if mask is None:
            return values.mean()
        weight = mask
        while weight.ndim < values.ndim:
            weight = weight.unsqueeze(-1)
        return (values * weight).sum() / (
            weight.sum() * values.shape[-1]
        ).clamp_min(1.0)

    def camera_reconstruction_losses(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        position_loss = self._masked_camera_mse(
            recon[..., :3], target[..., :3], mask
        )
        if self.camera_feature_dim > 3:
            rotation_loss = self._masked_camera_mse(
                recon[..., 3:], target[..., 3:], mask
            )
        else:
            rotation_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        if target.shape[1] > 1:
            velocity_mask = mask[:, 1:] * mask[:, :-1] if mask is not None else None
            velocity_loss = self._masked_camera_mse(
                recon[:, 1:, :3] - recon[:, :-1, :3],
                target[:, 1:, :3] - target[:, :-1, :3],
                velocity_mask,
            )
        else:
            velocity_loss = torch.zeros((), device=target.device, dtype=target.dtype)
        camera_loss = (
            self.camera_position_loss_weight * position_loss
            + self.camera_rotation_loss_weight * rotation_loss
            + self.camera_velocity_loss_weight * velocity_loss
        )
        return {
            "camera_recon_loss": camera_loss,
            "camera_position_loss": position_loss,
            "camera_rotation_loss": rotation_loss,
            "camera_velocity_loss": velocity_loss,
        }

    def forward(self, data: dict[str, Any]) -> torch.Tensor:
        action, camera_pose, recon, recon_camera_pose = self.reconstruct_all_from_batch(data)
        mask = data.get(f"{self.action_key}_mask", data.get("action_mask"))
        if mask is not None:
            mask = mask.to(device=action.device, dtype=action.dtype)
        loss_parts = self.reconstruction_losses(recon, action, mask)
        camera_mask = data.get(f"{self.camera_key}_mask", data.get("camera_pose_mask"))
        if camera_mask is not None:
            camera_mask = camera_mask.to(device=action.device, dtype=action.dtype)
        camera_loss_parts = self.camera_reconstruction_losses(
            recon_camera_pose, camera_pose, camera_mask
        )
        loss = (
            loss_parts["recon_loss"]
            + self.camera_loss_weight * camera_loss_parts["camera_recon_loss"]
        )
        with torch.no_grad():
            self.last_metrics = {
                "loss": float(loss.detach().cpu()),
                "recon_loss": float(loss.detach().cpu()),
                "action_recon_loss": float(loss_parts["recon_loss"].detach().cpu()),
                "position_loss": float(loss_parts["position_loss"].detach().cpu()),
                "rotation_loss": float(loss_parts["rotation_loss"].detach().cpu()),
                "velocity_loss": float(loss_parts["velocity_loss"].detach().cpu()),
                **{
                    key: float(value.detach().cpu())
                    for key, value in camera_loss_parts.items()
                },
            }
        return loss

    def extra_repr(self) -> str:
        return (
            f"skeleton_key={self.skeleton_key}, "
            f"input_representation={self.input_representation}, "
            f"action_key={self.action_key}, "
            f"joint_preset={self.joint_preset}, "
            f"action=[T={self.num_frames}, J={self.num_joints}, D={self.joint_feature_dim}], "
            f"camera=[T={self.num_frames}, D={self.camera_feature_dim}], "
            f"hidden_dim={self.hidden_dim}, pooled={self.pooled_height}x{self.pooled_width}"
        )
