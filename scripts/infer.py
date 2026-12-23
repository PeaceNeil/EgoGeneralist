#!/usr/bin/env python3
"""One-command launcher for current EgoGeneralist I2V/T2V inference tasks."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference_request import (
    scaled_egodex_camera_intrinsic,
    validate_direct_inputs,
)
from src.task_config import load_task_catalog, resolve_task


BASE_CONFIGS = {
    "i2v": "configs/egogeneralist_wan22_i2v_inference.yaml",
    "t2v": "configs/egogeneralist_wan22_t2v_inference.yaml",
}
WAN22_ATTENTION_HEADS = 40


def parse_gpu_ids(value: str) -> list[str]:
    devices = [item.strip() for item in value.split(",") if item.strip()]
    if not devices or any(not item.isdigit() for item in devices):
        raise ValueError("--devices must be a comma-separated GPU list such as 0 or 0,1,2,3.")
    if len(set(devices)) != len(devices):
        raise ValueError("--devices contains duplicate GPU indices.")
    if WAN22_ATTENTION_HEADS % len(devices) != 0:
        raise ValueError(
            f"GPU count {len(devices)} must divide Wan2.2's {WAN22_ATTENTION_HEADS} attention heads."
        )
    return devices


def _absolute_existing_file(path: str, label: str) -> str:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return str(resolved)


def build_inference_command(
    *,
    python_executable: str,
    config_path: str,
    checkpoint: str,
    output_dir: str,
    devices: list[str],
    save_latents: bool,
    batch_configs: str | None = None,
) -> list[str]:
    worker_args = [
        str(PROJECT_ROOT / "scripts/inference_worker.py"),
        "--config",
        config_path,
        "--checkpoint",
        checkpoint,
        "--sequence_parallel_size",
        str(len(devices)),
        "--output_path",
        output_dir,
    ]
    if batch_configs is not None:
        worker_args.extend(["--batch_configs", batch_configs])
    if save_latents:
        worker_args.append("--save_latents")
    if len(devices) == 1:
        return [python_executable, *worker_args]

    return [
        python_executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(devices)}",
        *worker_args,
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run EgoGeneralist IDM/WM/WAM with either Wan2.2 I2V or T2V. "
            "Use --sample-name with EgoDex for dataset-backed inference, or omit it "
            "and provide only the task inputs."
        )
    )
    parser.add_argument("--base-model", choices=("i2v", "t2v"), required=True)
    parser.add_argument("--task", choices=("idm", "wm", "wam"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--devices", required=True, help="Visible GPUs, e.g. 0 or 0,1,2,3.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", help="Optional compatible base YAML override.")

    parser.add_argument("--prompt")
    parser.add_argument("--rgb-input", help="RGB image or exact-length RGB video.")
    parser.add_argument(
        "--action-input",
        help="Action render: ego-view action video for WM, initial PoseGrid image for I2V IDM/WAM.",
    )
    parser.add_argument("--overlay-action", help="Optional action.npz for WM hand visualization only.")
    parser.add_argument("--batch-manifest", help="JSONL requests; load the model once and process sequentially.")
    parser.add_argument("--sample-name", help="Optional EgoDex episode name.")
    parser.add_argument("--raw-root", help="EgoDex root; required with --sample-name.")
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--frame-stride", type=int)

    parser.add_argument("--seed", type=int)
    parser.add_argument("--cfg-scale", type=float, nargs="+")
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument(
        "--camera-intrinsic",
        type=float,
        nargs=4,
        metavar=("FX", "FY", "CX", "CY"),
        help=(
            "Projection intrinsic at output resolution. Direct inference defaults "
            "to the EgoDex calibration scaled to width/height."
        ),
    )
    parser.add_argument("--save-latents", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def prepare_inference_request(args):
    devices = parse_gpu_ids(args.devices)
    checkpoint = _absolute_existing_file(args.checkpoint, "Checkpoint")
    base_config_path = _absolute_existing_file(
        args.config or str(PROJECT_ROOT / BASE_CONFIGS[args.base_model]),
        "Inference config",
    )

    with open(base_config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    params = config["model"]["params"]
    configured_type = params.get("wan22_model_type", "i2v")
    if configured_type != args.base_model:
        raise ValueError(
            f"Config is for {configured_type}, but --base-model is {args.base_model}."
        )

    config["task_name"] = args.task
    # The public launcher always selects a single catalog task.
    for key in ("task", "evaluate_all_conditions", "disable_task_text", "condition_modalities"):
        config.pop(key, None)
    config["sequence_parallel_size"] = len(devices)
    params["resume_from_checkpoint"] = checkpoint

    task_catalog_path = Path(config["task_catalog"])
    if not task_catalog_path.is_absolute():
        task_catalog_path = PROJECT_ROOT / task_catalog_path
    config["task_catalog"] = _absolute_existing_file(
        str(task_catalog_path), "Task catalog"
    )

    if bool(args.sample_name) != bool(args.raw_root):
        raise ValueError("--sample-name and --raw-root must be supplied together.")
    config["sample_name"] = args.sample_name
    if args.raw_root:
        raw_root = Path(args.raw_root).expanduser().resolve()
        if not raw_root.is_dir():
            raise FileNotFoundError(f"EgoDex root does not exist: {raw_root}")
        config["egodex_raw_root"] = str(raw_root)
    else:
        config["egodex_raw_root"] = None
    config["split_names_root"] = None
    config["rgb_input"] = (
        _absolute_existing_file(args.rgb_input, "RGB input") if args.rgb_input else None
    )
    config["action_input"] = (
        _absolute_existing_file(args.action_input, "Action input")
        if args.action_input
        else None
    )
    config["prompt"] = args.prompt or ""

    simple_overrides = {
        "start_frame": args.start_frame,
        "frame_stride": args.frame_stride,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
    }
    for key, value in simple_overrides.items():
        if value is not None:
            config[key] = value
    if args.cfg_scale is not None:
        config["cfg_scale"] = (
            args.cfg_scale[0] if len(args.cfg_scale) == 1 else args.cfg_scale
        )
    if args.overlay_action:
        if args.task != "wm" or args.sample_name or args.camera_intrinsic is not None:
            raise ValueError("--overlay-action requires direct WM inputs and supplies its own intrinsics.")
        config["overlay_action"] = _absolute_existing_file(args.overlay_action, "WM overlay")
    elif args.camera_intrinsic is not None:
        fx, fy, cx, cy = args.camera_intrinsic
        config["camera_intrinsic"] = [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ]
    elif not args.sample_name:
        config["camera_intrinsic"] = scaled_egodex_camera_intrinsic(
            int(config["width"]), int(config["height"])
        )

    task = resolve_task(
        load_task_catalog(config["task_catalog"], modalities=config["modalities"]),
        args.task,
    )
    if not args.sample_name:
        validate_direct_inputs(config, task, is_i2v=args.base_model == "i2v")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config["output_path"] = str(output_dir)
    resolved_config_path = output_dir / "resolved_inference.yaml"
    with resolved_config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    command = build_inference_command(
        python_executable=sys.executable,
        config_path=str(resolved_config_path),
        checkpoint=checkpoint,
        output_dir=str(output_dir),
        devices=devices,
        save_latents=args.save_latents,
    )
    metadata_path = output_dir / "run_metadata.json"
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "base_model": args.base_model,
        "task": args.task,
        "checkpoint": checkpoint,
        "devices": devices,
        "input_mode": "egodex" if args.sample_name else "direct",
        "action_render": task.get("video_sources", {}).get("action_video", "action_video"),
        "use_text": bool(task.get("text", False)),
        "command": command,
        "status": "dry_run" if args.dry_run else "running",
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return command, metadata_path, metadata


def load_batch_requests(args):
    if args.sample_name or args.rgb_input or args.action_input or args.overlay_action:
        raise ValueError("--batch-manifest cannot be combined with single-item input flags.")
    manifest = Path(_absolute_existing_file(args.batch_manifest, "Batch manifest"))
    root = Path(args.output_dir).expanduser().resolve()
    requests, outputs = [], set()
    fields = ("sample_name", "prompt", "start_frame", "frame_stride", "seed",
              "rgb_input", "action_input", "overlay_action")
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Batch line {line_number} must be an object.")
        item = copy.deepcopy(args)
        for key in fields:
            if key in row:
                setattr(item, key, row[key])
        for key in ("rgb_input", "action_input", "overlay_action"):
            value = getattr(item, key)
            if value and not Path(value).is_absolute():
                setattr(item, key, str(manifest.parent / value))
        name = row.get("output_subdir") or row.get("sample_name") or row.get("id")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Batch line {line_number} needs sample_name, id or output_subdir.")
        output = (root / name).resolve()
        if output == root or root not in output.parents or output in outputs:
            raise ValueError(f"Duplicate or unsafe batch output: {name}")
        outputs.add(output)
        item.output_dir = str(output)
        requests.append(item)
    if not requests:
        raise ValueError("Batch manifest is empty.")
    return requests


def launch_inference(command, metadata_path, metadata, args):
    print(f"Launch command: {shlex.join(command)}")
    if args.dry_run:
        return
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(parse_gpu_ids(args.devices))
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, env=environment, check=True)
    except subprocess.CalledProcessError as error:
        metadata["status"] = "failed"
        metadata["returncode"] = error.returncode
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raise
    metadata["status"] = "completed"
    metadata["completed_at"] = datetime.now().astimezone().isoformat()
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )



def main() -> None:
    args = parse_args()
    if not args.batch_manifest:
        launch_inference(*prepare_inference_request(args), args)
        return

    # Resolve/validate every request before loading any GPU models.
    requests = load_batch_requests(args)
    prepared = [prepare_inference_request(item) for item in requests]
    root = Path(args.output_dir).expanduser().resolve()
    batch_path = root / "batch_configs.json"
    config_paths = [str(path.parent / "resolved_inference.yaml") for _, path, _ in prepared]
    batch_path.write_text(json.dumps(config_paths, indent=2) + "\n", encoding="utf-8")
    command = build_inference_command(
        python_executable=sys.executable, config_path=config_paths[0],
        checkpoint=_absolute_existing_file(args.checkpoint, "Checkpoint"),
        output_dir=str(root), devices=parse_gpu_ids(args.devices),
        save_latents=args.save_latents, batch_configs=str(batch_path),
    )
    for _, path, metadata in prepared:
        metadata["status"] = "dry_run" if args.dry_run else "pending"
        metadata["command"] = command
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metadata = dict(prepared[0][2], batch_manifest=str(Path(args.batch_manifest).resolve()),
                    num_requests=len(requests), command=command,
                    status="dry_run" if args.dry_run else "running")
    metadata_path = root / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Batch: {len(requests)} requests, one model load per worker.")
    launch_inference(command, metadata_path, metadata, args)


if __name__ == "__main__":
    main()
