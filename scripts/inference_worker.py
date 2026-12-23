import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from decord import VideoReader, cpu
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.registry import MODEL_REGISTRY
from src.dataset import EgoDexOnlinePosegridDataset
from src.pipelines.egogeneralist import DEFAULT_NEGATIVE_PROMPT
from src.distributed.sequence_parallel import (
    destroy_distributed_if_owned,
    initialize_distributed_from_env,
)
from src.inference_request import (
    direct_input_paths,
    scaled_egodex_camera_intrinsic,
    validate_direct_inputs,
)
from src.task_config import load_task_catalog, resolve_task
from src.prompt_utils import normalize_prompt


now = datetime.now().strftime("%Y%m%d_%H%M%S")


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def load_direct_media(
    media_path: str,
    *,
    num_frames: int,
    height: int,
    width: int,
    strict_video: bool = False,
) -> torch.Tensor:
    """Load direct media, requiring exact video dimensions for dataset overrides."""
    path = Path(media_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Inference input does not exist: {path}")

    if not strict_video and path.suffix.lower() in IMAGE_SUFFIXES:
        resampling = getattr(Image, "Resampling", Image)
        with Image.open(path) as image:
            frame = np.asarray(
                image.convert("RGB").resize((width, height), resampling.BILINEAR)
            )
        frames_rgb = np.repeat(frame[None], num_frames, axis=0)
        return EgoDexOnlinePosegridDataset._video_tensor(frames_rgb, height, width)

    reader = VideoReader(str(path), ctx=cpu(0))
    if len(reader) != num_frames:
        raise ValueError(
            f"Direct video input must contain exactly {num_frames} frames, "
            f"but {path} contains {len(reader)}. Use an image for a first-frame-only input."
        )
    frames_rgb = reader.get_batch(list(range(num_frames))).asnumpy()
    if strict_video and frames_rgb.shape[1:3] != (height, width):
        raise ValueError(f"Video override must match the inference resolution: {width}x{height}")
    return EgoDexOnlinePosegridDataset._video_tensor(frames_rgb, height, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/egogeneralist_wan22_i2v_inference.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Override model.params.resume_from_checkpoint from the YAML config.",
    )
    parser.add_argument(
        "--sequence_parallel_size",
        type=int,
        default=None,
        help="Wan/Ulysses sequence-parallel GPUs. Use 1 for the unchanged single-GPU path.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Override config output_path (useful for single-vs-multi parity runs).",
    )
    parser.add_argument(
        "--save_latents",
        action="store_true",
        help="Save final diffusion latents for exact/numerical parity comparison.",
    )
    parser.add_argument("--batch_configs", help="JSON list of resolved request YAML paths.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    if args.checkpoint is not None:
        config["model"]["params"]["resume_from_checkpoint"] = args.checkpoint

    configs = []
    if args.batch_configs:
        paths = json.loads(Path(args.batch_configs).read_text(encoding="utf-8"))
        if not isinstance(paths, list) or not paths:
            raise ValueError("batch_configs must contain a nonempty list of YAML paths.")
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                item = yaml.safe_load(handle)
            if args.checkpoint is not None:
                item["model"]["params"]["resume_from_checkpoint"] = args.checkpoint
            if item["model"] != config["model"]:
                raise ValueError("All batch requests must share the same model configuration.")
            if not item.get("output_path"):
                raise ValueError("Batch requests need separate output_path values.")
            configs.append(item)
        outputs = [str(Path(item["output_path"]).resolve()) for item in configs]
        if len(outputs) != len(set(outputs)):
            raise ValueError("Batch output paths must be unique.")

    for request in configs or [config]:
        if not request.get("task_name") or not request.get("task_catalog"):
            raise ValueError("Inference requires task_name and task_catalog.")
        if request.get("task") is not None or request.get("evaluate_all_conditions") or request.get("disable_task_text"):
            raise ValueError("Use a single catalog task via scripts/infer.py --task.")

    distributed_owned = initialize_distributed_from_env()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    sequence_parallel_size = args.sequence_parallel_size
    if sequence_parallel_size is None:
        sequence_parallel_size = int(config.get("sequence_parallel_size", world_size))
    if world_size > 1 and sequence_parallel_size <= 1:
        raise ValueError(
            "torchrun inference requires sequence_parallel_size > 1; "
            "use ordinary python for the single-GPU path."
        )

    model_class = MODEL_REGISTRY[config["model"]["name"]]
    model = model_class(**config["model"]["params"])
    model.eval()
    sequence_parallel_context = model.enable_sequence_parallel(sequence_parallel_size)
    if not sequence_parallel_context.active:
        destroy_distributed_if_owned(distributed_owned)
        return

    try:
        if args.batch_configs:
            for index, item in enumerate(configs, 1):
                output = item["output_path"]
                if sequence_parallel_context.is_root:
                    print(f"[Batch {index}/{len(configs)}] {output}", flush=True)
                    update_item_status(output, "running")
                item_args = argparse.Namespace(**vars(args))
                item_args.output_path = output
                try:
                    run_inference(item, item_args, model, sequence_parallel_context)
                    if sequence_parallel_context.is_root:
                        update_item_status(output, "completed")
                except Exception as error:
                    if sequence_parallel_context.is_root:
                        update_item_status(output, "failed", error=str(error))
                    raise
        else:
            run_inference(config, args, model, sequence_parallel_context)
    finally:
        model.disable_sequence_parallel()
        destroy_distributed_if_owned(distributed_owned)


def update_item_status(output, status, **extra):
    path = Path(output) / "run_metadata.json"
    if path.is_file():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.update(status=status, **extra)
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_inference(config, args, model, sequence_parallel_context):
    """Prepare one request and generate the selected catalog task."""
    modalities = config["modalities"]
    task_name = config["task_name"]
    task = resolve_task(load_task_catalog(config["task_catalog"], modalities=modalities), task_name)
    height = int(config.get("height", 480))
    width = int(config.get("width", 640))
    num_frames = int(config.get("num_frames", 41))
    configured_prompt = config.get("prompt", "")
    negative_prompt = config.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)
    cfg_scale_value = config.get("cfg_scale", 5.0)
    if isinstance(cfg_scale_value, (list, tuple)):
        cfg_scale = [float(value) for value in cfg_scale_value]
    else:
        cfg_scale = float(cfg_scale_value)
    denoising_strength = float(config.get("denoising_strength", 1.0))
    sigma_shift = float(config.get("sigma_shift", 5.0))
    inference_solver = config.get("inference_solver", "euler")
    tiled = bool(config.get("tiled", True))
    tile_size = config.get("tile_size", [30, 52])
    tile_stride = config.get("tile_stride", [15, 26])

    seed = config.get("seed", None)
    if seed is not None:
        seed = int(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    device = torch.device(model.pipe.device)
    sample_name = config.get("sample_name")
    raw_root = config.get("egodex_raw_root")
    if bool(sample_name) != bool(raw_root):
        raise ValueError("sample_name and egodex_raw_root must be set together.")
    dataset_mode = bool(sample_name)

    video_sources = task.get("video_sources", {})
    source_names = [video_sources.get(modality, modality) for modality in modalities]
    if dataset_mode:
        dataset = EgoDexOnlinePosegridDataset(
            root=raw_root,
            split_names_root=config.get("split_names_root"),
            modalities=("rgb", "posegrid", "ego_view", "action"),
            height=height,
            width=width,
            num_frames=num_frames,
            frame_stride=int(config.get("frame_stride", 1)),
            short_episode_fallback_stride=config.get(
                "short_episode_fallback_stride"
            ),
            sample_mode="head",
            start_frame=int(config.get("start_frame", 0)),
            action_joint_preset=config.get("action_joint_preset", "egodex_upper_body_hands"),
            action_include_rotation=bool(config.get("action_include_rotation", True)),
            action_position_scale=float(config.get("action_position_scale", 1.0)),
            min_joint_confidence=float(config.get("min_joint_confidence", 0.0)),
            posegrid_view_extent=float(config.get("posegrid_view_extent", 0.95)),
            posegrid_render_center=config.get("posegrid_render_center", [0.0, 0.30, 0.17]),
            posegrid_draw_camera_frustum=bool(
                config.get("posegrid_draw_camera_frustum", True)
            ),
            posegrid_panel_separator_thickness=int(
                config.get("posegrid_panel_separator_thickness", 2)
            ),
            ego_view_line_thickness=int(config.get("ego_view_line_thickness", 2)),
            ego_view_joint_radius=float(config.get("ego_view_joint_radius", 3.5)),
            ego_view_anchor_radius=int(config.get("ego_view_anchor_radius", 3)),
        )
        matching = [
            index for index, candidate in enumerate(dataset.samples)
            if candidate["name"] == sample_name
        ]
        if not matching:
            raise ValueError(f"Sample '{sample_name}' is not present in the selected split.")
        sample = dataset[matching[0]]
        for modality in ("rgb", "posegrid", "ego_view"):
            override_path = config.get(f"{modality}_override")
            if override_path:
                sample[modality] = load_direct_media(
                    str(override_path), strict_video=True,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                )
                if int(os.environ.get("RANK", "0")) == 0:
                    print(f"Using controlled {modality} override: {override_path}")

        direct_paths = direct_input_paths(config, task)
        for source_name, input_path in direct_paths.items():
            sample[source_name] = load_direct_media(
                input_path,
                num_frames=num_frames,
                height=height,
                width=width,
            )
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"Using direct {source_name} input: {input_path}")
        prompt = configured_prompt or sample["prompt"]
    else:
        validate_direct_inputs(config, task, is_i2v=model.pipe.is_wan22_i2v)
        direct_paths = direct_input_paths(config, task)
        sample_name = "direct"
        sample = {}
        for source_name in set(source_names):
            input_path = direct_paths.get(source_name)
            if input_path is not None:
                sample[source_name] = load_direct_media(
                    input_path,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                )
            else:
                sample[source_name] = torch.full(
                    (3, num_frames, height, width), -1.0, dtype=torch.float32
                )
        prompt = configured_prompt

    prompt = normalize_prompt(prompt)
    if not task.get("text", False) or not prompt:
        cfg_scale = 1.0
    data = {
        "prompt": [prompt],
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "sample_name": [sample_name],
    }
    required_video_sources = set(source_names)
    for source_name in required_video_sources:
        data[source_name] = sample[source_name].unsqueeze(0).to(
            device=device, dtype=model.pipe.torch_dtype
        )
    if dataset_mode:
        model_params = config["model"].get("params", {})
        action_key = config.get(
            "skeleton_action_decoder_gt_key",
            model_params.get("skeleton_action_decoder_gt_key", "action"),
        )
        decoder = getattr(model.pipe, "skeleton_action_decoder", None)
        action_dtype = (
            next(decoder.parameters()).dtype
            if decoder is not None
            else model.pipe.torch_dtype
        )
        data[action_key] = sample["action"].unsqueeze(0).to(
            device=device, dtype=action_dtype
        )
        data[f"{action_key}_mask"] = sample["action_mask"].unsqueeze(0).to(
            device=device, dtype=action_dtype
        )
        data["camera_pose"] = sample["camera_pose"].unsqueeze(0).to(
            device=device, dtype=action_dtype
        )
        data["camera_pose_mask"] = sample["camera_pose_mask"].unsqueeze(0).to(
            device=device, dtype=action_dtype
        )
        data["camera_intrinsic"] = sample["camera_intrinsic"].unsqueeze(0)
    else:
        # Direct inputs are conditions, not future ground truth. This marker
        # prevents placeholders from being written as misleading GT videos.
        data["reference_video_sources"] = []
        camera_intrinsic = config.get("camera_intrinsic")
        if camera_intrinsic is None:
            camera_intrinsic = scaled_egodex_camera_intrinsic(width, height)
        camera_intrinsic = torch.as_tensor(camera_intrinsic, dtype=torch.float32)
        if tuple(camera_intrinsic.shape) != (3, 3):
            raise ValueError(
                "camera_intrinsic must be a 3x3 matrix at the inference resolution."
            )
        data["camera_intrinsic"] = camera_intrinsic.unsqueeze(0)

    if config.get("overlay_action"):
        if dataset_mode or task_name != "wm":
            raise ValueError("Overlay annotations are only supported for direct WM inputs.")
        # Reuse the dataset-backed visualization path, not the video conditioning inputs.
        with np.load(config["overlay_action"], allow_pickle=False) as annotations:
            shapes = {
                "action": (num_frames, 68, 9), "action_mask": (num_frames, 68),
                "camera_pose": (num_frames, 9), "camera_pose_mask": (num_frames,),
                "camera_intrinsic": (3, 3),
            }
            for key, expected in shapes.items():
                array = annotations[key]
                if array.shape != expected:
                    raise ValueError(f"Invalid overlay {key}: expected {expected}, got {array.shape}")
                data[key] = torch.from_numpy(array).unsqueeze(0)

    output_path = (
        args.output_path
        or config.get("output_path")
        or f"results/{config['experiment_name']}/inference_results_{now}"
    )
    if sequence_parallel_context.is_root:
        os.makedirs(output_path, exist_ok=True)
        print(f"Output directory: {output_path}")

    with torch.no_grad():
        model.generate_preview(
            data,
            output_dir=output_path,
            num_inference_steps=int(config.get("num_inference_steps", 50)),
            task=task,
            fps=int(config.get("fps", 15)),
            show_progress=True,
            seed=seed,
            negative_prompt=negative_prompt,
            cfg_scale=cfg_scale,
            denoising_strength=denoising_strength,
            sigma_shift=sigma_shift,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
            inference_solver=inference_solver,
            save_latents=args.save_latents,
        )

    if sequence_parallel_context.is_root:
        print(f"Inference completed: {output_path}")


if __name__ == "__main__":
    main()
