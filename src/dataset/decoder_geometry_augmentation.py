"""Opt-in decoder-only geometry; never augment paired RGB supervision."""

import numpy as np
import torch

from .posegrid_renderer import (
    CAMERA_TO_DISPLAY, ORTHOGRAPHIC_VIEWS, transforms_in_clip_start_camera,
)


def scale_and_translate(joints, scales, shift):
    """Constant clip-wise upper-arm/forearm/hand scales, shared by both sides."""
    out = {name: value.copy() for name, value in joints.items()}
    for side in ("left", "right"):
        shoulder, elbow, wrist = [joints[side + name][:, :3, 3]
                                  for name in ("Arm", "Forearm", "Hand")]
        new_elbow = shoulder + scales[0] * (elbow - shoulder)
        new_wrist = new_elbow + scales[1] * (wrist - elbow)
        out[side + "Forearm"][:, :3, 3] = new_elbow
        out[side + "Hand"][:, :3, 3] = new_wrist
        for name in joints:
            if name.startswith(side) and name not in {
                side + suffix for suffix in ("Shoulder", "Arm", "Forearm", "Hand")
            }:
                out[name][:, :3, 3] = new_wrist + scales[2] * (joints[name][:, :3, 3] - wrist)
    for value in out.values():
        value[:, :3, 3] += shift
    return out


def view_visibility(joints, cameras, intrinsic, width, height, config):
    """Same projections as renderer, with room for dots/AA/separators."""
    points = np.stack([value[:, :3, 3] for value in joints.values()], axis=1)
    display = (points - config.render_center_camera_m) @ CAMERA_TO_DISPLAY.T
    tw, th = width // 2, height // 2
    mpp = max(config.view_extent_m / tw, config.view_extent_m / th)
    margin = max(config.joint_radius, config.ego_joint_radius,
                 config.line_thickness, config.ego_line_thickness,
                 config.panel_separator_thickness) + 3
    def inside(x, y):
        return (x >= margin) & (x < tw - margin) & (y >= margin) & (y < th - margin)
    views = [inside(display @ u / mpp + tw / 2, -display @ v / mpp + th / 2)
             for u, v, _ in ORTHOGRAPHIC_VIEWS]
    inv = np.linalg.inv(cameras)
    current = np.einsum("tij,tnj->tni", inv[:, :3, :3], points) + inv[:, None, :3, 3]
    projected = current @ intrinsic.T
    z = current[..., 2]
    denominator = np.where(z > 1e-6, projected[..., 2], 1.)
    views.append(inside(projected[..., 0] / denominator * .5,
                        projected[..., 1] / denominator * .5) & (z > 1e-6))
    return np.stack(views)


def augment_decoder_geometry(world, cameras, intrinsic, *, source_width,
                             source_height, output_width, output_height, config):
    """Return original object on no-op/rejection. Cameras and rotations never change.

    Four equally likely proposed modes: identity/scale/translation/both. Unsafe
    proposals back off as a whole clip, then fall back without resampling data.
    """
    mode = int(torch.randint(4, (1,)).item())
    if mode == 0:
        return world
    required = [side + name for side in ("left", "right")
                for name in ("Arm", "Forearm", "Hand")]
    if any(name not in world or not np.isfinite(world[name]).all() for name in required):
        return world
    fixed, start_from_world = transforms_in_clip_start_camera(world, cameras)
    camera_fixed = start_from_world @ cameras
    width, height = ((source_width, source_height) if config.render_at_source_resolution
                     else (output_width, output_height))
    width, height = width - width % 2, height - height % 2
    k = intrinsic.copy()
    k[0] *= width / source_width
    k[1] *= height / source_height
    hands = [i for i, name in enumerate(fixed) if name.startswith(("left", "right"))
             and name not in {side + suffix for side in ("left", "right")
                              for suffix in ("Shoulder", "Arm", "Forearm")}]
    finite = np.stack([np.isfinite(v[:, :3, 3]).all(-1) for v in fixed.values()], axis=1)
    before = view_visibility(fixed, camera_fixed, k, width, height, config)
    if not hands or not finite[:, hands].any() or not np.all(before[:, :, hands] | ~finite[None, :, hands]):
        return world
    # Upper arm / forearm / hand; do not uniformly shrink the palm.
    scales = (np.array([.7, .8, .9]) + torch.rand(3).numpy() * [.4, .35, .25]
              if mode in (1, 3) else np.ones(3))
    shift = (np.array([0., -.10, -.05]) + torch.rand(3).numpy() * [0., .20, .25]
             if mode in (2, 3) else np.zeros(3))
    for strength in (1., .75, .5, .25, .125):
        candidate = scale_and_translate(fixed, 1 + (scales - 1) * strength, shift * strength)
        # Apply only world-space displacements, preserving rotation and no-op pixels.
        result = {name: value.copy() for name, value in world.items()}
        for name in result:
            delta = candidate[name][:, :3, 3] - fixed[name][:, :3, 3]
            result[name][:, :3, 3] += delta @ cameras[0, :3, :3].T
        back, _ = transforms_in_clip_start_camera(result, cameras)
        after = view_visibility(back, camera_fixed, k, width, height, config)
        if (np.all(after[:, :, hands] | ~finite[None, :, hands])
                and not np.any(before & ~after & finite[None])):
            return result
    return world
