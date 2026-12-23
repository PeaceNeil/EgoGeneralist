"""Wan2.2 I2V first-frame conditioning utilities.

The A14B I2V backbone consumes a 20-channel condition tensor: the official
four-channel temporal mask followed by the 16-channel VAE encoding of a video
whose first frame is the input image and whose remaining frames are zero.
"""

from __future__ import annotations

import torch


def build_first_frame_video(video: torch.Tensor) -> torch.Tensor:
    """Return ``[first_frame, zeros(F-1)]`` for a ``[B,C,F,H,W]`` video."""
    if video.ndim != 5:
        raise ValueError(f"Expected video [B,C,F,H,W], got shape {tuple(video.shape)}.")
    if video.shape[2] < 1:
        raise ValueError("Wan2.2 I2V conditioning requires at least one frame.")
    condition_video = torch.zeros_like(video)
    condition_video[:, :, :1] = video[:, :, :1]
    return condition_video


def build_temporal_condition_mask(
    *,
    batch_size: int,
    num_frames: int,
    latent_height: int,
    latent_width: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the official Wan2.1/2.2 I2V four-channel temporal mask.

    Wan's temporal VAE stride is four and valid video lengths are ``4n+1``.
    Repeating the first frame mask four times before grouping creates one
    conditioned latent timestep followed by unconditioned timesteps.
    """
    if num_frames < 1 or num_frames % 4 != 1:
        raise ValueError(f"Wan I2V num_frames must satisfy F=4n+1, got {num_frames}.")
    if batch_size < 1 or latent_height < 1 or latent_width < 1:
        raise ValueError("Mask batch and spatial dimensions must be positive.")

    mask = torch.zeros(
        batch_size,
        num_frames,
        latent_height,
        latent_width,
        device=device,
        dtype=dtype,
    )
    mask[:, :1] = 1
    mask = torch.cat([mask[:, :1].repeat(1, 4, 1, 1), mask[:, 1:]], dim=1)
    latent_frames = (num_frames - 1) // 4 + 1
    return mask.view(
        batch_size,
        latent_frames,
        4,
        latent_height,
        latent_width,
    ).transpose(1, 2).contiguous()


def assemble_i2v_condition(
    image_latents: torch.Tensor,
    *,
    num_frames: int,
) -> torch.Tensor:
    """Concatenate the official temporal mask and 16-channel image latents."""
    if image_latents.ndim != 5:
        raise ValueError(
            f"Expected image latents [B,16,L,H,W], got shape {tuple(image_latents.shape)}."
        )
    if image_latents.shape[1] != 16:
        raise ValueError(f"Wan2.2 I2V-A14B requires 16 VAE channels, got {image_latents.shape[1]}.")
    expected_latent_frames = (num_frames - 1) // 4 + 1
    if image_latents.shape[2] != expected_latent_frames:
        raise ValueError(
            "I2V latent length mismatch: "
            f"expected {expected_latent_frames} from {num_frames} frames, got {image_latents.shape[2]}."
        )
    mask = build_temporal_condition_mask(
        batch_size=image_latents.shape[0],
        num_frames=num_frames,
        latent_height=image_latents.shape[3],
        latent_width=image_latents.shape[4],
        device=image_latents.device,
        dtype=image_latents.dtype,
    )
    return torch.cat([mask, image_latents], dim=1)
