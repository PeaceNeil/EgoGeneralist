#!/usr/bin/env python3
"""Prepare the README's direct-inference media from one EgoDex episode."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import EgoDexOnlinePosegridDataset


def frames(tensor):
    """Convert the dataset's C×T×H×W video in [-1, 1] to RGB uint8."""
    return ((tensor.permute(1, 2, 3, 0) + 1) * 127.5).round().clamp(0, 255).byte().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/egodex_demo"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo"))
    args = parser.parse_args()

    stem = args.raw_root / "test/basic_pick_place/27"
    for suffix in (".mp4", ".hdf5"):
        if not stem.with_suffix(suffix).is_file():
            parser.error(f"Missing {stem.with_suffix(suffix)}; extract the EgoDex sample first.")

    rgb_video = "rgb_41frames.mp4"
    action_video = "ego_action.mp4"
    rgb_first = "first_frame.png"
    posegrid_first = "posegrid_first_frame.png"
    names = (rgb_video, action_video, rgb_first, posegrid_first, "action.npz")
    for name in names:
        target = args.output_dir / name
        if target.exists() or target.is_symlink():
            parser.error(f"{target} already exists; use a different --output-dir to regenerate.")

    config = yaml.safe_load((ROOT / "configs/egogeneralist_wan22_i2v_inference.yaml").read_text())
    dataset_keys = (
        "height", "width", "num_frames", "frame_stride",
        "action_joint_preset", "action_include_rotation", "action_position_scale",
        "min_joint_confidence", "posegrid_view_extent", "posegrid_render_center",
        "posegrid_draw_camera_frustum", "posegrid_panel_separator_thickness",
        "ego_view_line_thickness", "ego_view_joint_radius", "ego_view_anchor_radius",
    )
    dataset = EgoDexOnlinePosegridDataset(
        root=str(args.raw_root), modalities=("rgb", "posegrid", "ego_view", "action"),
        sample_mode="head", start_frame=0, **{key: config[key] for key in dataset_keys},
    )
    index = next(i for i, row in enumerate(dataset.samples)
                 if row["name"] == "test__basic_pick_place__27")
    sample = dataset[index]
    rgb = frames(sample["rgb"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staging = Path(temporary)
        keys = ("action", "action_mask", "camera_pose", "camera_pose_mask", "camera_intrinsic")
        np.savez_compressed(staging / "action.npz", **{k: sample[k].numpy() for k in keys})
        Image.fromarray(rgb[0]).save(staging / rgb_first)
        Image.fromarray(frames(sample["posegrid"][:, :1])[0]).save(staging / posegrid_first)
        for name, video in ((rgb_video, rgb), (action_video, frames(sample["ego_view"]))):
            with imageio.get_writer(staging / name, fps=config["fps"], codec="libx264",
                                    quality=8, macro_block_size=1) as writer:
                for frame in video:
                    writer.append_data(frame)
        for name in names:
            (staging / name).rename(args.output_dir / name)

    print(f"Prepared {args.output_dir}: {', '.join(names)}")


if __name__ == "__main__":
    main()
