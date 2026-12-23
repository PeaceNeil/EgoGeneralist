import torch
import random
import numpy as np
import gc
import math
from pathlib import Path
import warnings
import json
import re
import sys
import traceback
from tqdm import tqdm
from typing import Optional
from importlib.util import find_spec
from torch.utils.tensorboard import SummaryWriter
from accelerate import Accelerator
from accelerate.state import AcceleratorState
import os
from ..trainers.util import Callback
from .valid_episode_loader import ValidEpisodeLoader
from ..pipelines.egogeneralist import DEFAULT_NEGATIVE_PROMPT
from ..dataset.action_dataset import JOINT_PRESETS
from ..dataset.egodex_online_dataset import NoValidTransformClipError
from ..action_preview import (
    legacy_display_frame,
    render_legacy_canonical_action_preview,
    transform_action_for_legacy_display,
)
from torchvision.io import write_video
from torchvision.utils import make_grid


def _positive_interval(value: Optional[int], name: str) -> Optional[int]:
    if value is None:
        return None
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive when configured")
    return value


def _sample_interval_due(trainer, every_n_samples: Optional[int]) -> bool:
    """Return true once when a completed global batch crosses an interval."""

    if every_n_samples is None:
        return False
    current = int(getattr(trainer, "samples_seen", 0))
    step_samples = int(getattr(trainer, "last_step_samples", 0))
    if current <= 0 or step_samples <= 0:
        return False
    previous = max(0, current - step_samples)
    return current // every_n_samples > previous // every_n_samples


def _scale_sample_interval(
    every_n_samples: Optional[int],
    *,
    reference_global_batch_size: int,
    current_global_batch_size: int,
) -> Optional[int]:
    """Preserve an interval's optimizer-update cadence across batch sizes."""

    if every_n_samples is None:
        return None
    reference_global_batch_size = int(reference_global_batch_size)
    current_global_batch_size = int(current_global_batch_size)
    if reference_global_batch_size <= 0:
        raise ValueError("reference_global_batch_size must be positive")
    if current_global_batch_size <= 0:
        raise ValueError("current_global_batch_size must be positive")
    reference_steps = math.ceil(
        int(every_n_samples) / reference_global_batch_size
    )
    return reference_steps * current_global_batch_size


def _epoch_interval_due(trainer, every_n_epochs: Optional[int]) -> bool:
    return (
        every_n_epochs is not None
        and (int(trainer.epoch_id) + 1) % every_n_epochs == 0
    )


def _event_output_dir(root: Path, trainer, *, sample_trigger: bool) -> Path:
    epoch_dir = root / f"epoch_{int(trainer.epoch_id)}"
    if sample_trigger and not bool(
        getattr(trainer, "is_epoch_end_step", False)
    ):
        return epoch_dir / f"samples_{int(trainer.samples_seen):012d}"
    return epoch_dir


def _sample_valid_preview_batches(
    dataset,
    collate_fn,
    *,
    sample_count: int,
    rng: random.Random,
    excluded_indices=None,
    return_indices: bool = False,
):
    """Keep the requested random samples, replacing only ineligible clips."""

    if sample_count <= 0:
        return ([], []) if return_indices else []
    excluded_indices = set(excluded_indices or ())
    available = [
        index for index in range(len(dataset)) if index not in excluded_indices
    ]
    if sample_count > len(available):
        raise RuntimeError(
            f"Cannot collect {sample_count} distinct preview sample(s) from "
            f"{len(available)} available validation episodes"
        )
    selected = rng.sample(available, sample_count)
    selected_set = set(selected)
    replacements = [
        index for index in available if index not in selected_set
    ]
    rng.shuffle(replacements)

    batches = []
    batch_indices = []
    skipped = 0
    last_error = None
    for index in (*selected, *replacements):
        try:
            batches.append(collate_fn([dataset[index]]))
            batch_indices.append(index)
        except NoValidTransformClipError as error:
            skipped += 1
            last_error = error
            continue
        if len(batches) == sample_count:
            break

    if skipped:
        print(
            f"[Preview][SKIP] replaced {skipped} ineligible validation "
            "episode(s)",
            flush=True,
        )
    if len(batches) != sample_count:
        raise RuntimeError(
            f"Could not collect {sample_count} eligible preview sample(s) from "
            f"{len(dataset)} validation episodes"
        ) from last_error
    return (batches, batch_indices) if return_indices else batches


class ModelCheckpointCallback(Callback):     
    """
    checkpoint callback
    """
    def __init__(
        self,
        output_path,
        remove_prefix_in_ckpt=None,
        save_training_state: bool = False,
        every_n_epochs: Optional[int] = 1,
        every_n_samples: Optional[int] = None,
    ):
        self.output_path = Path(output_path)
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.save_training_state = save_training_state
        self.every_n_epochs = _positive_interval(every_n_epochs, "every_n_epochs")
        self.every_n_samples = _positive_interval(every_n_samples, "every_n_samples")
        if self.save_training_state and self.every_n_samples is not None:
            raise ValueError(
                "Mid-epoch full-state resume is not supported; use interval "
                "weight checkpoints with save_training_state=false."
            )
        self._last_checkpoint_dir: Optional[Path] = None
     
    def _save_trainable_weights(self, trainer, checkpoint_dir: Path):
        """
        Helper function: extract, clean and save trainable weights.
        """
        print("--- Extracting and saving trainable-only weights... ---")
        
        # a. Get the original unwrapped model
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        
        # b. Filter out all trainable parameters
        trainable_state_dict = {
            name: param
            for name, param in unwrapped_model.named_parameters()
            if param.requires_grad
        }

        if not trainable_state_dict:
            warnings.warn("No trainable parameters found in the model, skipping saving trainable_only.safetensors.")
            return
        if self.remove_prefix_in_ckpt:
            clean_state_dict = {}
            prefix = self.remove_prefix_in_ckpt
            for k, v in trainable_state_dict.items():
                if k.startswith(prefix):
                    # Only keep the part after the prefix
                    clean_state_dict[k[len(prefix):]] = v
                else:
                    # If there is no such prefix, keep the key as is
                    clean_state_dict[k] = v
            trainable_state_dict = clean_state_dict

        # d. Define the save path and write weights
        save_path = checkpoint_dir / "diffusion_pytorch_model.safetensors"
        trainer.accelerator.save(trainable_state_dict, str(save_path),safe_serialization=True) # safe_serialization=True must be enabled
        metadata_fn = getattr(unwrapped_model, "checkpoint_metadata", None)
        if callable(metadata_fn):
            metadata = metadata_fn()
            if metadata is not None:
                with open(checkpoint_dir / "checkpoint_metadata.json", "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, indent=2, ensure_ascii=False)
        print(f"✅ Trainable-only weights have been saved to -> {save_path}")

    def _save(self, trainer, checkpoint_dir: Path, *, next_epoch_id: int):
        trainer.accelerator.wait_for_everyone()
        trainer.run_output_dir = self.output_path
        trainer.latest_checkpoint_dir = checkpoint_dir
        if trainer.accelerator.is_main_process:
            print(f"\n--- Saving checkpoint at {checkpoint_dir.name} ---")
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self._save_trainable_weights(trainer, checkpoint_dir)
            if self.save_training_state:
                state = {
                    "epoch_id": trainer.epoch_id,
                    "next_epoch_id": next_epoch_id,
                    "global_step": trainer.global_step,
                    "samples_seen": trainer.samples_seen,
                }
                with open(checkpoint_dir / "trainer_state.json", "w") as f:
                    json.dump(state, f, indent=2)
            print("Checkpoint directory is ready. Starting to save state...")
        trainer.accelerator.wait_for_everyone()
        if self.save_training_state:
            state_dir = checkpoint_dir / "training_state"
            trainer.accelerator.save_state(str(state_dir))
            trainer.accelerator.wait_for_everyone()
            if trainer.accelerator.is_main_process:
                print(f"✅ Full training state has been saved to -> {state_dir}")

    def on_step_end(self, trainer):
        if not _sample_interval_due(trainer, self.every_n_samples):
            return
        checkpoint_dir = _event_output_dir(
            self.output_path,
            trainer,
            sample_trigger=True,
        )
        self._save_once(
            trainer,
            checkpoint_dir,
            next_epoch_id=(
                trainer.epoch_id + 1
                if getattr(trainer, "is_epoch_end_step", False)
                else trainer.epoch_id
            ),
        )

    def on_epoch_end(self, trainer):
        if not _epoch_interval_due(trainer, self.every_n_epochs):
            return
        checkpoint_dir = self.output_path / f"epoch_{trainer.epoch_id}"
        self._save_once(
            trainer,
            checkpoint_dir,
            next_epoch_id=trainer.epoch_id + 1,
        )

    def _save_once(self, trainer, checkpoint_dir: Path, *, next_epoch_id: int):
        if checkpoint_dir == self._last_checkpoint_dir:
            return
        self._save(trainer, checkpoint_dir, next_epoch_id=next_epoch_id)
        self._last_checkpoint_dir = checkpoint_dir


class TensorboardLoggingCallback(Callback):    
    """tensorboard callback"""

    _MODEL_METRIC_KEYS = frozenset(
        {
            "wan22/high_noise_raw_loss",
            "wan22/low_noise_raw_loss",
            "posegrid_geometry/loss_scale",
        }
    )

    def __init__(self, logging_dir=None, hps=None):
        self.logging_dir = logging_dir
        self.hps = hps
        self.writer = None

    def on_train_begin(self, trainer):
        if trainer.accelerator.is_main_process:
            if self.logging_dir is None:
                raise ValueError("TensorboardLoggingCallback requires logging_dir.")
            os.makedirs(self.logging_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.logging_dir)
            trainer.tensorboard_writer = self.writer
            print(f"[TensorBoard] Logging to: {self.logging_dir}")

    def on_step_end(self, trainer):
        if trainer.accelerator.is_main_process:
            current_lr = trainer.scheduler.get_last_lr()[0]
            loss = (
                trainer.mean_loss
                if getattr(trainer, "mean_loss", None) is not None
                else trainer.loss.detach().float().cpu().item()
            )
            task_losses = {
                key: value
                for key, value in getattr(trainer, "task_metrics", {}).items()
                if key.startswith("task_loss/")
            }
            task_components = {
                key: value
                for key, value in getattr(trainer, "task_metrics", {}).items()
                if key.startswith("task_component_loss/")
            }
            if self.writer is not None:
                self.writer.add_scalar("training_loss", loss, trainer.global_step)
                self.writer.add_scalar("learning_rate", current_lr, trainer.global_step)
                if trainer.grad_norm is not None:
                    grad_norm = (
                        torch.as_tensor(trainer.grad_norm)
                        .detach()
                        .float()
                        .cpu()
                        .item()
                    )
                    self.writer.add_scalar(
                        "train/grad_norm", grad_norm, trainer.global_step
                    )
                model = trainer.accelerator.unwrap_model(trainer.model)
                for key, value in getattr(model, "last_metrics", {}).items():
                    if key not in self._MODEL_METRIC_KEYS:
                        continue
                    self.writer.add_scalar(f"train/{key}", value, trainer.global_step)
                for key, value in task_losses.items():
                    task_name = key.removeprefix("task_loss/")
                    self.writer.add_scalar(
                        f"train/{task_name}/loss", value, trainer.global_step
                    )
                for key, value in task_components.items():
                    component_name = key.removeprefix("task_component_loss/")
                    task_name, modality_name = component_name.split("/", 1)
                    self.writer.add_scalar(
                        f"train/{task_name}/{modality_name}_loss",
                        value,
                        trainer.global_step,
                    )
    
    def on_validation_end(self, trainer):
        if trainer.accelerator.is_main_process:
            if self.writer is not None:
                self.writer.add_scalar("val_loss", trainer.val_loss, trainer.global_step)
                self.writer.flush()

    def on_epoch_end(self, trainer):
        if trainer.accelerator.is_main_process and self.writer is not None:
            self.writer.flush()
    
    def on_train_end(self, trainer):
        if trainer.accelerator.is_main_process and self.writer is not None:
            self.writer.flush()
            self.writer.close()
        trainer.accelerator.end_training()


class InferencePreviewCallback(Callback):
    def __init__(
        self,
        output_path=None,
        subdir: str = "preview",
        every_n_epochs: Optional[int] = 1,
        every_n_samples: Optional[int] = None,
        num_inference_steps: int = 50,
        condition_modalities: Optional[list[str]] = None,
        task: Optional[dict] = None,
        task_name: Optional[str] = None,
        evaluate_all_conditions: bool = True,
        fps: int = 15,
        seed: Optional[int] = None,
        num_preview_samples: int = 2,
        resample_each_epoch: bool = False,
        log_to_tensorboard: bool = True,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        cfg_scale: float = 5.0,
        denoising_strength: float = 1.0,
        sigma_shift: float = 5.0,
        tiled: bool = True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        inference_solver: str = "euler",
        sequence_parallel_size: Optional[int] = None,
    ):
        self.output_path = Path(output_path) if output_path is not None else None
        self.subdir = subdir
        self.every_n_epochs = _positive_interval(every_n_epochs, "every_n_epochs")
        self.every_n_samples = _positive_interval(every_n_samples, "every_n_samples")
        self.num_inference_steps = num_inference_steps
        self.condition_modalities = condition_modalities
        self.task = task
        self.task_name = task_name
        self.evaluate_all_conditions = evaluate_all_conditions
        self.fps = fps
        self.seed = seed
        self.num_preview_samples = num_preview_samples
        self.resample_each_epoch = resample_each_epoch
        self.log_to_tensorboard = log_to_tensorboard
        self.negative_prompt = negative_prompt
        self.cfg_scale = cfg_scale
        self.denoising_strength = denoising_strength
        self.sigma_shift = sigma_shift
        self.tiled = tiled
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.inference_solver = inference_solver
        self.sequence_parallel_size = _positive_interval(sequence_parallel_size, "sequence_parallel_size")
        self._moviepy_available = find_spec("moviepy") is not None
        self._moviepy_warning_printed = False
        self._last_preview_dir: Optional[Path] = None

    def _to_tensorboard_video(self, video: torch.Tensor) -> torch.Tensor:
        video = (video.detach().cpu().float() * 0.5 + 0.5).clamp(0, 1)
        return video.permute(1, 0, 2, 3).unsqueeze(0)

    def _log_preview_frame_strip(self, writer, tag: str, video: torch.Tensor, global_step: int):
        video = (video.detach().cpu().float() * 0.5 + 0.5).clamp(0, 1)
        num_frames = video.shape[1]
        sample_count = min(8, num_frames)
        frame_ids = torch.linspace(0, num_frames - 1, sample_count).long()
        frames = video[:, frame_ids].permute(1, 0, 2, 3)
        writer.add_image(
            f"{tag}_frames",
            make_grid(frames, nrow=sample_count),
            global_step=global_step,
        )

    def _tensorboard_tag(self, raw_tag: str, sample_name: str) -> str:
        leaf = raw_tag.rsplit("/", 1)[-1]
        if leaf.endswith("_gt"):
            return f"preview/{sample_name}/gt/{leaf}"
        return f"preview/{sample_name}/{raw_tag.removeprefix('preview/')}"

    def _log_preview_videos(self, trainer, preview_records, sample_name: str):
        if not self.log_to_tensorboard:
            return
        writer = getattr(trainer, "tensorboard_writer", None)
        if writer is None or not preview_records:
            return
        if not self._moviepy_available and not self._moviepy_warning_printed:
            print("[TensorBoard] moviepy is not installed; logging preview frame strips under Images instead of Videos.")
            self._moviepy_warning_printed = True
        log_key = (trainer.epoch_id, trainer.global_step)
        if getattr(trainer, "_tensorboard_preview_log_key", None) != log_key:
            trainer._tensorboard_preview_log_key = log_key
            trainer._tensorboard_preview_logged_tags = set()
        logged_tags = trainer._tensorboard_preview_logged_tags
        for record in preview_records:
            tag = self._tensorboard_tag(record["tag"], sample_name)
            if tag in logged_tags:
                continue
            if not self._moviepy_available:
                self._log_preview_frame_strip(writer, tag, record["video"], trainer.global_step)
                logged_tags.add(tag)
                continue
            try:
                writer.add_video(
                    tag,
                    self._to_tensorboard_video(record["video"]),
                    global_step=trainer.global_step,
                    fps=self.fps,
                )
            except Exception as e:
                print(f"[TensorBoard] Failed to log preview video '{tag}': {e}")
                self._log_preview_frame_strip(writer, tag, record["video"], trainer.global_step)
                logged_tags.add(tag)
                continue
            logged_tags.add(tag)
        writer.flush()

    def _sample_preview_batches(self, trainer):
        dataset = getattr(trainer, "val_dataset", None)
        collate_fn = getattr(trainer, "val_collate_fn", None)
        if dataset is None or collate_fn is None:
            return [next(iter(trainer.val_dataloader))]

        sample_count = min(self.num_preview_samples, len(dataset))
        base_seed = self.seed if self.seed is not None else 0
        rng_seed = base_seed
        if self.resample_each_epoch:
            rng_seed += (
                trainer.global_step
                if self.every_n_samples is not None
                else trainer.epoch_id
            )
        return _sample_valid_preview_batches(
            dataset,
            collate_fn,
            sample_count=sample_count,
            rng=random.Random(rng_seed),
        )

    @staticmethod
    def _save_preview_prompt(batch, sample_dir: Path):
        sample_dir.mkdir(parents=True, exist_ok=True)
        prompt = batch["prompt"][0]
        (sample_dir / "prompt.txt").write_text(str(prompt), encoding="utf-8")

    @staticmethod
    def _release_preview_memory(trainer, *, clear_training_state: bool = False):
        """Release training leftovers and cached preview allocations."""
        if clear_training_state:
            optimizer = getattr(trainer, "optimizer", None)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = getattr(trainer, "loss", None)
            if torch.is_tensor(loss):
                trainer.loss = loss.detach().cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_step_end(self, trainer):
        if _sample_interval_due(trainer, self.every_n_samples):
            self._run_preview(trainer, sample_trigger=True)

    def on_epoch_end(self, trainer):
        if _epoch_interval_due(trainer, self.every_n_epochs):
            self._run_preview(trainer, sample_trigger=False)

    def _preview_output_dir(self, trainer, *, sample_trigger: bool) -> Path:
        output_root = self.output_path or getattr(
            trainer,
            "run_output_dir",
            Path("outputs") / "preview",
        )
        return _event_output_dir(
            Path(output_root),
            trainer,
            sample_trigger=sample_trigger,
        ) / self.subdir

    def _run_preview(self, trainer, *, sample_trigger: bool):
        trainer.accelerator.wait_for_everyone()
        model = trainer.accelerator.unwrap_model(trainer.model)
        self._release_preview_memory(trainer, clear_training_state=True)
        size = trainer.accelerator.num_processes
        if self.sequence_parallel_size is not None:
            size = min(size, self.sequence_parallel_size)
        # Wan splits attention heads evenly across the preview ranks.
        while model.pipe.dit.num_heads % size:
            size -= 1
        sequence_parallel_context = model.enable_sequence_parallel(size)
        try:
            use_sequence_parallel = sequence_parallel_context.enabled
            participates = (
                sequence_parallel_context.active
                if use_sequence_parallel
                else trainer.accelerator.is_main_process
            )

            if not participates:
                return
            if trainer.val_dataloader is None:
                if trainer.accelerator.is_main_process:
                    print("[Preview] No validation dataloader, skipping preview.")
                return

            module_training_states = None
            try:
                task = self.task
                if self.task_name is not None:
                    if task is not None:
                        raise ValueError(
                            "InferencePreviewCallback accepts task or task_name, not both."
                        )
                    task = model.resolve_training_task(self.task_name)
                module_training_states = [
                    (module, module.training)
                    for module in model.modules()
                ]
                model.eval()
                preview_dir = self._preview_output_dir(
                    trainer,
                    sample_trigger=sample_trigger,
                )
                if preview_dir == self._last_preview_dir:
                    return
                if trainer.accelerator.is_main_process:
                    preview_dir.mkdir(parents=True, exist_ok=True)
                for preview_idx, batch in enumerate(self._sample_preview_batches(trainer)):
                    preview_records = None
                    try:
                        if use_sequence_parallel:
                            batch = sequence_parallel_context.broadcast_nested(
                                batch,
                                device=torch.device(model.pipe.device),
                            )
                        sample_dir = preview_dir / f"sample_{preview_idx}"
                        if trainer.accelerator.is_main_process:
                            self._save_preview_prompt(batch, sample_dir)
                        if self.evaluate_all_conditions:
                            preview_records = model.generate_all_previews(
                                batch,
                                output_dir=str(sample_dir),
                                num_inference_steps=self.num_inference_steps,
                                fps=self.fps,
                                show_progress=True,
                                seed=None if self.seed is None else self.seed + preview_idx,
                                negative_prompt=self.negative_prompt,
                                cfg_scale=self.cfg_scale,
                                denoising_strength=self.denoising_strength,
                                sigma_shift=self.sigma_shift,
                                tiled=self.tiled,
                                tile_size=self.tile_size,
                                tile_stride=self.tile_stride,
                                return_videos=self.log_to_tensorboard,
                                inference_solver=self.inference_solver,
                            )
                        else:
                            preview_records = model.generate_preview(
                                batch,
                                output_dir=str(sample_dir),
                                num_inference_steps=self.num_inference_steps,
                                condition_modalities=self.condition_modalities,
                                task=task,
                                fps=self.fps,
                                show_progress=True,
                                seed=None if self.seed is None else self.seed + preview_idx,
                                negative_prompt=self.negative_prompt,
                                cfg_scale=self.cfg_scale,
                                denoising_strength=self.denoising_strength,
                                sigma_shift=self.sigma_shift,
                                tiled=self.tiled,
                                tile_size=self.tile_size,
                                tile_stride=self.tile_stride,
                                return_videos=self.log_to_tensorboard,
                                inference_solver=self.inference_solver,
                            )
                        if trainer.accelerator.is_main_process:
                            self._log_preview_videos(
                                trainer,
                                preview_records,
                                f"sample_{preview_idx}",
                            )
                    finally:
                        preview_records = None
                        batch = None
                        self._release_preview_memory(trainer)
                if trainer.accelerator.is_main_process:
                    print(f"[Preview] Saved inference preview to {preview_dir}")
                self._last_preview_dir = preview_dir
            except Exception as e:
                print(f"[Preview] Failed to save inference preview: {e}")
                import traceback
                traceback.print_exc()
                raise
            finally:
                if module_training_states is not None:
                    for module, was_training in module_training_states:
                        module.training = was_training
        finally:
            model.disable_sequence_parallel()
            self._release_preview_memory(trainer)
            trainer.accelerator.wait_for_everyone()


class _ActionPreview(Callback):
    """Shared rendering helpers for action reconstruction previews."""

    BODY_EDGES = [
        ("hip", "spine1"),
        ("spine1", "spine2"),
        ("spine2", "spine3"),
        ("spine3", "spine4"),
        ("spine4", "spine5"),
        ("spine5", "spine6"),
        ("spine6", "spine7"),
        ("spine7", "neck1"),
        ("neck1", "neck2"),
        ("neck2", "neck3"),
        ("neck3", "neck4"),
        ("spine7", "leftShoulder"),
        ("leftShoulder", "leftArm"),
        ("leftArm", "leftForearm"),
        ("leftForearm", "leftHand"),
        ("spine7", "rightShoulder"),
        ("rightShoulder", "rightArm"),
        ("rightArm", "rightForearm"),
        ("rightForearm", "rightHand"),
    ]
    HAND_CHAINS = [
        ["leftHand", "leftLittleFingerMetacarpal", "leftLittleFingerKnuckle", "leftLittleFingerIntermediateBase", "leftLittleFingerIntermediateTip", "leftLittleFingerTip"],
        ["leftHand", "leftRingFingerMetacarpal", "leftRingFingerKnuckle", "leftRingFingerIntermediateBase", "leftRingFingerIntermediateTip", "leftRingFingerTip"],
        ["leftHand", "leftMiddleFingerMetacarpal", "leftMiddleFingerKnuckle", "leftMiddleFingerIntermediateBase", "leftMiddleFingerIntermediateTip", "leftMiddleFingerTip"],
        ["leftHand", "leftIndexFingerMetacarpal", "leftIndexFingerKnuckle", "leftIndexFingerIntermediateBase", "leftIndexFingerIntermediateTip", "leftIndexFingerTip"],
        ["leftHand", "leftThumbKnuckle", "leftThumbIntermediateBase", "leftThumbIntermediateTip", "leftThumbTip"],
        ["rightHand", "rightLittleFingerMetacarpal", "rightLittleFingerKnuckle", "rightLittleFingerIntermediateBase", "rightLittleFingerIntermediateTip", "rightLittleFingerTip"],
        ["rightHand", "rightRingFingerMetacarpal", "rightRingFingerKnuckle", "rightRingFingerIntermediateBase", "rightRingFingerIntermediateTip", "rightRingFingerTip"],
        ["rightHand", "rightMiddleFingerMetacarpal", "rightMiddleFingerKnuckle", "rightMiddleFingerIntermediateBase", "rightMiddleFingerIntermediateTip", "rightMiddleFingerTip"],
        ["rightHand", "rightIndexFingerMetacarpal", "rightIndexFingerKnuckle", "rightIndexFingerIntermediateBase", "rightIndexFingerIntermediateTip", "rightIndexFingerTip"],
        ["rightHand", "rightThumbKnuckle", "rightThumbIntermediateBase", "rightThumbIntermediateTip", "rightThumbTip"],
    ]

    def __init__(
        self,
        output_path=None,
        subdir: str = "action_recon_preview",
        every_n_epochs: Optional[int] = 1,
        every_n_samples: Optional[int] = None,
        num_preview_samples: int = 2,
        fps: int = 15,
        canvas_size: int = 384,
        view_extent: float = 0.95,
        render_center_camera: tuple[float, float, float] = (0.0, 0.30, 0.17),
        joint_preset: str = "egodex_upper_body_hands",
        log_to_tensorboard: bool = True,
    ):
        self.output_path = Path(output_path) if output_path is not None else None
        self.subdir = subdir
        self.every_n_epochs = _positive_interval(every_n_epochs, "every_n_epochs")
        self.every_n_samples = _positive_interval(every_n_samples, "every_n_samples")
        self.num_preview_samples = num_preview_samples
        self.fps = fps
        self.canvas_size = canvas_size
        self.view_extent = float(view_extent)
        self.render_center_camera = np.asarray(render_center_camera, dtype=np.float32)
        self.log_to_tensorboard = log_to_tensorboard
        if joint_preset not in JOINT_PRESETS:
            raise ValueError(
                f"Unknown joint_preset '{joint_preset}'. "
                f"Available: {sorted(JOINT_PRESETS)}"
            )
        self.joint_preset = str(joint_preset)
        self.joint_names = tuple(JOINT_PRESETS[self.joint_preset])
        self.joint_to_idx = {name: idx for idx, name in enumerate(self.joint_names)}
        edges = list(self.BODY_EDGES)
        for chain in self.HAND_CHAINS:
            edges.extend(zip(chain[:-1], chain[1:]))
        self.edges = [
            (self.joint_to_idx[a], self.joint_to_idx[b])
            for a, b in edges
            if a in self.joint_to_idx and b in self.joint_to_idx
        ]

    def _sample_batches(self, trainer):
        dataset = getattr(trainer, "val_dataset", None)
        collate_fn = getattr(trainer, "val_collate_fn", None)
        if dataset is None or collate_fn is None:
            return []
        sample_count = min(self.num_preview_samples, len(dataset))
        seed = (
            trainer.global_step
            if self.every_n_samples is not None
            else trainer.epoch_id
        )
        rng = random.Random(seed)
        return _sample_valid_preview_batches(
            dataset,
            collate_fn,
            sample_count=sample_count,
            rng=rng,
        )

    def _project(self, points: np.ndarray, view: str) -> np.ndarray:
        # Action is represented in the fixed OpenCV clip-start camera frame:
        # x right, y down, z forward.  Centering is display-only.
        points = points - self.render_center_camera[None]
        if view == "front":
            # Observer at +z looking -z: right=-x, down=+y.
            uv = np.stack([-points[:, 0], -points[:, 1]], axis=-1)
        elif view == "side":
            # Observer at -x looking +x: right=-z, down=+y.
            uv = np.stack([-points[:, 2], -points[:, 1]], axis=-1)
        elif view == "top":
            # Observer at camera -y: right=-x, down=+z.
            uv = np.stack([-points[:, 0], -points[:, 2]], axis=-1)
        else:
            raise ValueError(f"Unknown action preview view: {view}")
        scale = self.canvas_size / self.view_extent
        pixels = np.empty_like(uv)
        pixels[:, 0] = uv[:, 0] * scale + self.canvas_size / 2
        pixels[:, 1] = -uv[:, 1] * scale + self.canvas_size / 2
        return np.round(pixels).astype(np.int32)

    @staticmethod
    def _rotation6d_to_matrix(rot6: np.ndarray) -> np.ndarray | None:
        if rot6.shape[0] < 6 or not np.isfinite(rot6).all():
            return None
        rot2 = rot6.reshape(3, 2)
        x_axis = rot2[:, 0]
        y_axis = rot2[:, 1]
        x_norm = np.linalg.norm(x_axis)
        if x_norm < 1e-8:
            return None
        x_axis = x_axis / x_norm
        y_axis = y_axis - np.dot(x_axis, y_axis) * x_axis
        y_norm = np.linalg.norm(y_axis)
        if y_norm < 1e-8:
            return None
        y_axis = y_axis / y_norm
        z_axis = np.cross(x_axis, y_axis)
        return np.stack([x_axis, y_axis, z_axis], axis=1)

    def _draw_head_orientation(self, canvas: np.ndarray, action_frame: np.ndarray, color: tuple[int, int, int], view: str):
        import cv2

        joint_idx = self.joint_to_idx.get("neck4")
        if joint_idx is None or joint_idx >= len(action_frame) or action_frame.shape[-1] < 9:
            return
        origin = action_frame[joint_idx, :3]
        rot = self._rotation6d_to_matrix(action_frame[joint_idx, 3:9])
        if rot is None or not np.isfinite(origin).all():
            return
        axis_len = self.view_extent * 0.10
        endpoints = np.stack(
            [
                origin,
                origin + rot[:, 0] * axis_len,
                origin + rot[:, 1] * axis_len,
                origin + rot[:, 2] * axis_len,
            ],
            axis=0,
        )
        pts = self._project(endpoints, view)
        axis_specs = [
            (1, (255, 70, 70), "X"),
            (2, (70, 220, 70), "Y"),
            (3, (70, 140, 255), "Z"),
        ]
        cv2.circle(canvas, tuple(pts[0]), 4, color, -1, cv2.LINE_AA)
        for endpoint_idx, axis_color, label in axis_specs:
            cv2.arrowedLine(canvas, tuple(pts[0]), tuple(pts[endpoint_idx]), axis_color, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.putText(
                canvas,
                label,
                (int(pts[endpoint_idx][0]) + 3, int(pts[endpoint_idx][1]) - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                axis_color,
                1,
                cv2.LINE_AA,
            )

    def _draw_skeleton(self, canvas: np.ndarray, points: np.ndarray, color: tuple[int, int, int], view: str):
        import cv2

        pts2d = self._project(points, view)
        for a, b in self.edges:
            pa = pts2d[a]
            pb = pts2d[b]
            if not np.isfinite(points[[a, b]]).all():
                continue
            cv2.line(canvas, tuple(pa), tuple(pb), color, 2, cv2.LINE_AA)
        for pt in pts2d:
            cv2.circle(canvas, tuple(pt), 3, color, -1, cv2.LINE_AA)
        for joint_name, label in (("leftHand", "L"), ("rightHand", "R")):
            joint_idx = self.joint_to_idx.get(joint_name)
            if joint_idx is None or joint_idx >= len(points) or not np.isfinite(points[joint_idx]).all():
                continue
            x, y = pts2d[joint_idx]
            cv2.putText(
                canvas,
                label,
                (int(x) + 5, int(y) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    def _label(self, canvas: np.ndarray, text: str):
        import cv2

        cv2.putText(
            canvas,
            text,
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )

    def _render_video(self, gt: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        gt_action = gt.detach().cpu().float().numpy()
        recon_action = recon.detach().cpu().float().numpy()
        gt_np = gt_action[..., :3]
        recon_np = recon_action[..., :3]
        frames = []
        views = ("front", "side", "top")
        panels = ("gt", "recon", "overlay")
        for t in range(gt_np.shape[0]):
            rows = []
            for view in views:
                cols = []
                for panel in panels:
                    canvas = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
                    if panel == "gt":
                        self._draw_skeleton(canvas, gt_np[t], (80, 220, 80), view)
                        self._draw_head_orientation(canvas, gt_action[t], (80, 220, 80), view)
                        self._label(canvas, f"{view} gt")
                    elif panel == "recon":
                        self._draw_skeleton(canvas, recon_np[t], (80, 120, 255), view)
                        self._draw_head_orientation(canvas, recon_action[t], (80, 120, 255), view)
                        self._label(canvas, f"{view} recon")
                    else:
                        self._draw_skeleton(canvas, gt_np[t], (80, 220, 80), view)
                        self._draw_skeleton(canvas, recon_np[t], (80, 120, 255), view)
                        self._draw_head_orientation(canvas, gt_action[t], (80, 220, 80), view)
                        self._draw_head_orientation(canvas, recon_action[t], (80, 120, 255), view)
                        self._label(canvas, f"{view} overlay")
                    cols.append(canvas)
                rows.append(np.concatenate(cols, axis=1))
            frame = np.concatenate(rows, axis=0)
            frames.append(torch.from_numpy(frame))
        return torch.stack(frames, dim=0)


class SkeletonLatentActionReconstructionCallback(_ActionPreview):
    """Show the model input and a readable, display-only action comparison.

    Action stays in the metric clip-start camera frame for training.  Preview
    actions are transformed into one legacy-style body frame derived from GT
    and shared by GT/reconstruction, so visualization cannot align away model
    error.
    """

    def __init__(self, *args, canonical_view_extent: float = 1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.canonical_view_extent = float(canonical_view_extent)

    def _legacy_display_frame(
        self,
        gt_positions: np.ndarray,
        action_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return legacy_display_frame(
            gt_positions,
            action_mask,
            joint_names=self.joint_names,
        )

    def _transform_action_for_display(
        self,
        action: np.ndarray,
        origin: np.ndarray,
        axes: np.ndarray,
    ) -> np.ndarray:
        return transform_action_for_legacy_display(action, origin, axes)

    def _canonicalize_preview_actions(
        self,
        gt_action: np.ndarray,
        recon_action: np.ndarray,
        action_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        origin, axes = self._legacy_display_frame(gt_action[..., :3], action_mask)
        return (
            self._transform_action_for_display(gt_action, origin, axes),
            self._transform_action_for_display(recon_action, origin, axes),
            origin,
            axes,
        )

    def _project_canonical(self, points: np.ndarray, view: str) -> np.ndarray:
        if view == "front":
            uv = np.stack([-points[:, 0], points[:, 1]], axis=-1)
        elif view == "side":
            uv = points[:, [2, 1]]
        elif view == "top":
            uv = np.stack([-points[:, 0], points[:, 2]], axis=-1)
        else:
            raise ValueError(f"Unknown canonical preview view: {view}")
        scale = self.canvas_size / self.canonical_view_extent
        pixels = np.empty_like(uv)
        pixels[:, 0] = uv[:, 0] * scale + self.canvas_size / 2
        pixels[:, 1] = -uv[:, 1] * scale + self.canvas_size / 2
        return np.rint(pixels).astype(np.int32)

    def _draw_canonical_skeleton(
        self,
        canvas: np.ndarray,
        action_frame: np.ndarray,
        color: tuple[int, int, int],
        view: str,
        valid_joints: np.ndarray,
    ) -> None:
        import cv2

        points = action_frame[:, :3]
        projected = self._project_canonical(points, view)
        for joint_a, joint_b in self.edges:
            if not (valid_joints[joint_a] and valid_joints[joint_b]):
                continue
            if not np.isfinite(points[[joint_a, joint_b]]).all():
                continue
            cv2.line(
                canvas,
                tuple(projected[joint_a]),
                tuple(projected[joint_b]),
                color,
                2,
                cv2.LINE_AA,
            )
        for joint_index, point in enumerate(projected):
            if valid_joints[joint_index] and np.isfinite(points[joint_index]).all():
                cv2.circle(canvas, tuple(point), 3, color, -1, cv2.LINE_AA)

    def _draw_canonical_head_orientation(
        self,
        canvas: np.ndarray,
        action_frame: np.ndarray,
        view: str,
        valid_joints: np.ndarray,
        *,
        origin_color: tuple[int, int, int],
        predicted: bool,
    ) -> None:
        """Draw the legacy neck4 head/camera-orientation proxy.

        The decoder predicts joint rotations rather than a separate camera
        extrinsic.  As in the previous preview, neck4 rotation is therefore
        used as the head-mounted-camera orientation proxy.  ``action_frame``
        is already in the shared GT-derived display frame.
        """
        import cv2

        joint_index = self.joint_to_idx.get("neck4")
        if (
            joint_index is None
            or joint_index >= len(action_frame)
            or not valid_joints[joint_index]
            or action_frame.shape[-1] < 9
        ):
            return
        origin = action_frame[joint_index, :3]
        rotation = self._rotation6d_to_matrix(action_frame[joint_index, 3:9])
        if rotation is None or not np.isfinite(origin).all():
            return

        axis_length = 0.12
        endpoints = np.stack(
            [origin] + [origin + rotation[:, axis] * axis_length for axis in range(3)]
        )
        pixels = self._project_canonical(endpoints, view)
        bright_colors = ((255, 70, 70), (70, 220, 70), (70, 140, 255))
        dark_colors = ((135, 35, 35), (35, 120, 35), (35, 70, 135))
        colors = bright_colors if predicted else dark_colors
        thickness = 2 if predicted else 4
        cv2.circle(canvas, tuple(pixels[0]), 4, origin_color, -1, cv2.LINE_AA)
        for axis_index, (color, label) in enumerate(zip(colors, ("X", "Y", "Z"))):
            endpoint = pixels[axis_index + 1]
            cv2.arrowedLine(
                canvas,
                tuple(pixels[0]),
                tuple(endpoint),
                color,
                thickness,
                cv2.LINE_AA,
                tipLength=0.35,
            )
            if predicted:
                cv2.putText(
                    canvas,
                    label,
                    (int(endpoint[0]) + 3, int(endpoint[1]) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _posegrid_rgb_frames(posegrid: torch.Tensor) -> np.ndarray:
        if posegrid.ndim != 4 or posegrid.shape[0] != 3:
            raise ValueError(
                f"Expected Posegrid [3,T,H,W], got {tuple(posegrid.shape)}"
            )
        frames = posegrid.detach().cpu().float().clamp(-1.0, 1.0)
        frames = ((frames + 1.0) * 127.5).round().to(torch.uint8)
        return frames.permute(1, 2, 3, 0).numpy()

    def _render_canonical_video(
        self,
        gt: torch.Tensor,
        recon: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        gt_camera_pose: torch.Tensor | None = None,
        pred_camera_pose: torch.Tensor | None = None,
        camera_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return render_legacy_canonical_action_preview(
            gt,
            recon,
            action_mask,
            gt_camera_pose=gt_camera_pose,
            pred_camera_pose=pred_camera_pose,
            camera_mask=camera_mask,
            canvas_size=self.canvas_size,
            view_extent=self.canonical_view_extent,
            joint_names=self.joint_names,
        )

    def on_step_end(self, trainer):
        if _sample_interval_due(trainer, self.every_n_samples):
            self._run_preview(
                trainer,
                event_name=f"step_{trainer.global_step:08d}",
            )

    def on_epoch_end(self, trainer):
        if _epoch_interval_due(trainer, self.every_n_epochs):
            self._run_preview(
                trainer,
                event_name=(
                    f"step_{trainer.global_step:08d}_epoch_{trainer.epoch_id}"
                ),
            )

    def _preview_dir(self, trainer, event_name: str) -> Path:
        if self.output_path is not None:
            return self.output_path / event_name
        checkpoint_dir = getattr(trainer, "latest_checkpoint_dir", None)
        if checkpoint_dir is not None:
            return Path(checkpoint_dir) / self.subdir
        return Path("outputs") / "skeleton_latent_action_preview" / event_name

    def _run_preview(self, trainer, *, event_name: str):
        trainer.accelerator.wait_for_everyone()
        if not trainer.accelerator.is_main_process:
            trainer.accelerator.wait_for_everyone()
            return

        model = trainer.accelerator.unwrap_model(trainer.model)
        if not hasattr(model, "reconstruct_from_batch"):
            trainer.accelerator.wait_for_everyone()
            return

        was_training = model.training
        model.eval()
        preview_dir = self._preview_dir(trainer, event_name)
        preview_dir.mkdir(parents=True, exist_ok=True)

        writer = getattr(trainer, "tensorboard_writer", None)
        for preview_idx, batch in enumerate(self._sample_batches(trainer)):
            batch = {
                key: value.to(next(model.parameters()).device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            with torch.no_grad():
                action, camera_pose, recon, recon_camera_pose = (
                    model.reconstruct_all_from_batch(batch)
                )
            skeleton_key = getattr(model, "skeleton_key", "posegrid")
            input_representation = getattr(
                model, "input_representation", skeleton_key
            )
            action_video_input = batch.get(skeleton_key)
            if action_video_input is None:
                raise KeyError(
                    f"Decoder preview requires model input '{skeleton_key}' in the batch"
                )
            action_mask = batch.get(f"{getattr(model, 'action_key', 'action')}_mask")
            if action_mask is None:
                action_mask = batch.get("action_mask")
            input_video = torch.from_numpy(
                self._posegrid_rgb_frames(action_video_input[0])
            )
            action_video = self._render_canonical_video(
                action[0],
                recon[0],
                None if action_mask is None else action_mask[0],
                gt_camera_pose=camera_pose[0],
                pred_camera_pose=recon_camera_pose[0],
                camera_mask=(
                    batch["camera_pose_mask"][0]
                    if batch.get("camera_pose_mask") is not None
                    else None
                ),
            )
            sample_name = batch.get("sample_name", [f"sample_{preview_idx}"])[0]
            input_path = preview_dir / (
                f"{sample_name}_{input_representation}_input.mp4"
            )
            action_path = preview_dir / f"{sample_name}_action_reconstruction.mp4"
            camera_path = preview_dir / f"{sample_name}_camera_pose_reconstruction.pt"
            write_video(
                str(input_path), input_video, fps=self.fps, video_codec="h264"
            )
            write_video(
                str(action_path), action_video, fps=self.fps, video_codec="h264"
            )
            torch.save(
                {
                    "gt": camera_pose[0].detach().cpu(),
                    "pred": recon_camera_pose[0].detach().cpu(),
                    "mask": batch.get("camera_pose_mask", None)[0].detach().cpu()
                    if batch.get("camera_pose_mask", None) is not None
                    else None,
                    "convention": "T_clip_start_camera_from_current_camera",
                },
                camera_path,
            )
            if self.log_to_tensorboard and writer is not None:
                for tag, video in (
                    (f"{input_representation}_input", input_video),
                    ("body_canonical_action", action_video),
                ):
                    tb_video = video.permute(0, 3, 1, 2).unsqueeze(0).float() / 255.0
                    try:
                        writer.add_video(
                            f"skeleton_latent_action_reconstruction/{tag}/{sample_name}",
                            tb_video,
                            global_step=trainer.global_step,
                            fps=self.fps,
                        )
                    except Exception:
                        frame_ids = torch.linspace(
                            0, video.shape[0] - 1, min(8, video.shape[0])
                        ).long()
                        grid = make_grid(
                            video[frame_ids].permute(0, 3, 1, 2).float() / 255.0,
                            nrow=1,
                        )
                        writer.add_image(
                            f"skeleton_latent_action_reconstruction/{tag}/{sample_name}_frames",
                            grid,
                            trainer.global_step,
                        )
        if writer is not None:
            writer.flush()
        if was_training:
            model.train()
        print(f"[SkeletonLatentActionDecoder] Saved reconstruction preview to {preview_dir}")
        trainer.accelerator.wait_for_everyone()


class Trainer:
    def __init__(
            self, 
            model, 
            optimizer, 
            dataloader, 
            scheduler, 
            num_epochs, 
            gradient_accumulation_steps, 
            logger_type=None, 
            callbacks: Optional[list[Callback]] = None,
            resume_from_deepspeed: Optional[str] = None,
            val_dataloader=None,
            num_validation_batches: Optional[int] = None,
            validation_every_n_samples: Optional[int] = None,
            sample_interval_reference_global_batch_size: Optional[int] = None,
            validation_seed: Optional[int] = None,
            max_grad_norm: Optional[float] = None,
            ):
        self.max_grad_norm = (
            float(max_grad_norm) if max_grad_norm is not None else None
        )
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when configured")
        
        local_batch_size = getattr(dataloader, "batch_size", None)
        if local_batch_size is None:
            local_batch_size = getattr(
                getattr(dataloader, "batch_sampler", None),
                "batch_size",
                None,
            )

        if logger_type == "tensorboard":
            logging_dir = None
            for cb in callbacks: # type: ignore
                if hasattr(cb, "logging_dir"):
                    logging_dir = cb.logging_dir # type: ignore
            if logging_dir is None:
                raise ValueError("logger_type='tensorboard' requires a callback with logging_dir.")
            self.accelerator = Accelerator(
                gradient_accumulation_steps=gradient_accumulation_steps,
            )
        else:
            self.accelerator = Accelerator(
                gradient_accumulation_steps=gradient_accumulation_steps,
                log_with=logger_type,
                #deepspeed_plugin=plugin
            )
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        self.uses_deepspeed = deepspeed_plugin is not None
        if deepspeed_plugin is not None and self.max_grad_norm is not None:
            # DeepSpeed performs clipping in optimizer.step(); configure it
            # before Accelerator.prepare constructs the engine.
            deepspeed_plugin.deepspeed_config["gradient_clipping"] = (
                self.max_grad_norm
            )
            if self.accelerator.is_main_process:
                print(
                    "[GradientClipping] DeepSpeed gradient_clipping="
                    f"{self.max_grad_norm}"
                )
        if dataloader.batch_size == None:
            state = AcceleratorState()
            if state.deepspeed_plugin is not None:
                state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = dataloader.batch_sampler.batch_size
                # Optional: print confirmation
                print("DS micro batch size set to:",
                    state.deepspeed_plugin.deepspeed_config.get('train_micro_batch_size_per_gpu'))
        # 2. Prepare all components; this step is the most time-consuming (over 15s for 1.3B)
        self.val_dataset = getattr(val_dataloader, "dataset", None)
        self.val_collate_fn = getattr(val_dataloader, "collate_fn", None)
        refill_episodes = (
            getattr(dataloader.dataset, "sampling_strategy", None) == "episode_cycle"
        )
        if refill_episodes:
            dataloader.dataset.skip_invalid_episodes = True
        if val_dataloader is not None:
            self.model, self.optimizer, self.dataloader, self.scheduler, self.val_dataloader = self.accelerator.prepare(
                model, optimizer, dataloader, scheduler, val_dataloader
            )
        else:
            self.model, self.optimizer, self.dataloader, self.scheduler = self.accelerator.prepare(
                model, optimizer, dataloader, scheduler
            )
            self.val_dataloader = None
        if refill_episodes:
            self.dataloader = ValidEpisodeLoader(
                self.dataloader, local_batch_size, self._all_ranks_true
            )
        self.num_epochs = num_epochs
        self.num_validation_batches = num_validation_batches
        self.validation_every_n_samples = _positive_interval(
            validation_every_n_samples,
            "validation_every_n_samples",
        )
        self.validation_seed = (
            None if validation_seed is None else int(validation_seed)
        )
        self.callbacks = callbacks if callbacks is not None else []
        self._configure_sample_interval_scaling(
            reference_global_batch_size=sample_interval_reference_global_batch_size,
            local_batch_size=local_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        self.global_step = 0
        self.samples_seen = 0
        self.last_step_samples = 0
        self.epoch_id = 0
        self.start_epoch = 0
        self.loss = None
        self.grad_norm = None
        self.mean_loss = None
        self.task_metrics = {}

        if resume_from_deepspeed is not None:
            try:
                state_dir = self._resolve_training_state_dir(resume_from_deepspeed)
                print(f"Resuming full training state from {state_dir}")
                self.accelerator.load_state(str(state_dir))
                self._load_trainer_state(state_dir)
            except Exception as e:
                raise ValueError(f"Failed to resume full training state from {resume_from_deepspeed}: {e}")

    def _configure_sample_interval_scaling(
        self,
        *,
        reference_global_batch_size: Optional[int],
        local_batch_size: Optional[int],
        gradient_accumulation_steps: int,
    ):
        if reference_global_batch_size is None:
            return
        reference_global_batch_size = int(reference_global_batch_size)
        if reference_global_batch_size <= 0:
            raise ValueError(
                "sample_interval_reference_global_batch_size must be positive"
            )
        if local_batch_size is None or int(local_batch_size) <= 0:
            raise ValueError(
                "Sample interval auto-scaling requires a positive dataloader "
                "batch size"
            )
        current_global_batch_size = (
            int(local_batch_size)
            * int(self.accelerator.num_processes)
            * int(gradient_accumulation_steps)
        )
        changes = []

        base_validation_interval = self.validation_every_n_samples
        self.validation_every_n_samples = _scale_sample_interval(
            base_validation_interval,
            reference_global_batch_size=reference_global_batch_size,
            current_global_batch_size=current_global_batch_size,
        )
        if base_validation_interval is not None:
            changes.append(
                ("validation", base_validation_interval, self.validation_every_n_samples)
            )

        for callback in self.callbacks:
            if not hasattr(callback, "every_n_samples"):
                continue
            base_interval = callback.every_n_samples
            callback.every_n_samples = _scale_sample_interval(
                base_interval,
                reference_global_batch_size=reference_global_batch_size,
                current_global_batch_size=current_global_batch_size,
            )
            if base_interval is not None:
                label = type(callback).__name__
                subdir = getattr(callback, "subdir", None)
                if subdir:
                    label = f"{label}[{subdir}]"
                changes.append((label, base_interval, callback.every_n_samples))

        if self.accelerator.is_main_process:
            scale = current_global_batch_size / reference_global_batch_size
            print(
                "[IntervalPolicy] preserve_update_cadence | "
                f"reference_global_batch={reference_global_batch_size} "
                f"current_global_optimizer_batch={current_global_batch_size} "
                f"scale={scale:.3g}",
                flush=True,
            )
            for label, base_interval, resolved_interval in changes:
                print(
                    f"[IntervalPolicy] {label}: "
                    f"{base_interval} -> {resolved_interval} samples",
                    flush=True,
                )

    def _resolve_training_state_dir(self, resume_path: str) -> Path:
        path = Path(resume_path)
        if (path / "training_state").is_dir():
            return path / "training_state"
        return path

    def _load_trainer_state(self, state_dir: Path):
        checkpoint_dir = state_dir.parent if state_dir.name == "training_state" else state_dir
        state_path = checkpoint_dir / "trainer_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                state = json.load(f)
            self.start_epoch = int(state.get("next_epoch_id", state.get("epoch_id", -1) + 1))
            self.epoch_id = self.start_epoch
            self.global_step = int(state.get("global_step", self.global_step))
            self.samples_seen = int(
                state.get(
                    "samples_seen",
                    self.global_step * self._nominal_global_batch_size(),
                )
            )
        else:
            match = re.search(r"epoch_(\d+)", str(checkpoint_dir))
            if match:
                self.start_epoch = int(match.group(1)) + 1
                self.epoch_id = self.start_epoch
                self.global_step = self.start_epoch * len(self.dataloader)
                self.samples_seen = (
                    self.global_step * self._nominal_global_batch_size()
                )
        print(
            f"[ResumeState] Starting from epoch {self.start_epoch}, "
            f"global_step {self.global_step}, samples_seen {self.samples_seen}"
        )

    def _nominal_global_batch_size(self) -> int:
        batch_size = getattr(self.dataloader, "batch_size", None)
        if batch_size is None:
            batch_sampler = getattr(self.dataloader, "batch_sampler", None)
            batch_size = getattr(batch_sampler, "batch_size", None)
        return max(1, int(batch_size or 1)) * int(self.accelerator.num_processes)

    @staticmethod
    def _local_batch_size(data) -> int:
        if isinstance(data, dict):
            sample_names = data.get("sample_name")
            if isinstance(sample_names, (list, tuple)):
                return len(sample_names)
            for value in data.values():
                if torch.is_tensor(value) and value.ndim > 0:
                    return int(value.shape[0])
                if isinstance(value, (list, tuple)):
                    return len(value)
        raise ValueError("Unable to infer local batch size from the training batch")
    
    def _call_callbacks(self, event_name):
        for callback in self.callbacks:
            hook = getattr(callback, event_name, None)
            if hook is not None:
                hook(self)

    def _clip_gradients(self):
        """Clip once per synchronized optimizer step and retain the raw norm."""
        self.grad_norm = None
        if self.max_grad_norm is None or not self.accelerator.sync_gradients:
            return None
        if self.uses_deepspeed:
            # DeepSpeed clips inside optimizer.step() and exposes the cached
            # pre-clipping norm only after that update.
            return None
        self.grad_norm = self.accelerator.clip_grad_norm_(
            self.model.parameters(), self.max_grad_norm
        )
        return self.grad_norm

    def _record_deepspeed_grad_norm(self):
        """Read the current-step norm after DeepSpeed has applied its update."""
        if (
            not self.uses_deepspeed
            or self.max_grad_norm is None
            or not self.accelerator.sync_gradients
        ):
            return self.grad_norm
        wrapper = self.accelerator.deepspeed_engine_wrapped
        self.grad_norm = (
            wrapper.get_global_grad_norm() if wrapper is not None else None
        )
        return self.grad_norm

    def _all_ranks_true(self, local_value: bool) -> bool:
        """Return true only when every distributed rank reports true."""
        if self.accelerator.num_processes <= 1:
            return bool(local_value)

        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "Accelerator reports multiple processes, but torch.distributed "
                "is not initialized."
            )
        flag = torch.tensor(
            int(bool(local_value)),
            dtype=torch.int32,
            device=self.accelerator.device,
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _report_rank_failure(
        self,
        *,
        stage: str,
        batch_idx: int,
        data,
        message: str,
        include_traceback: bool = False,
    ):
        """Report failures from every rank before the shared skip decision."""
        rank = getattr(
            self.accelerator,
            "process_index",
            os.environ.get("RANK", "?"),
        )
        sample = data.get("sample_name") if isinstance(data, dict) else None
        context = f" sample={sample}" if sample is not None else ""
        sys.stderr.write(
            f"[rank {rank}] {stage} batch {batch_idx + 1}{context}: {message}\n"
        )
        if include_traceback:
            traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()

    def _unwrapped_model(self):
        unwrap_model = getattr(self.accelerator, "unwrap_model", None)
        return unwrap_model(self.model) if callable(unwrap_model) else self.model

    def _reduce_training_task_metrics(self):
        """Reduce local task losses into one fixed-size cross-rank payload."""

        self.task_metrics = {}
        self.mean_loss = None
        read_state = getattr(self._unwrapped_model(), "task_metric_state", None)
        state = read_state() if callable(read_state) else None
        if state is None:
            return self.task_metrics

        names = tuple(state["names"])
        component_names = tuple(state.get("component_names", ()))
        components = dict(state.get("components", {}))
        task_index = int(state["index"])
        if not names or task_index < 0 or task_index >= len(names):
            raise RuntimeError(f"Invalid task metric state: {state!r}")

        payload = torch.zeros(
            2 * (len(names) + len(component_names)),
            dtype=torch.float64,
            device=self.accelerator.device,
        )
        payload[task_index] = float(state["loss"])
        payload[len(names) + task_index] = 1.0
        component_offset = 2 * len(names)
        for index, name in enumerate(component_names):
            if name not in components:
                continue
            payload[component_offset + index] = float(components[name])
            payload[component_offset + len(component_names) + index] = 1.0

        if self.accelerator.num_processes > 1:
            import torch.distributed as dist

            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "Cannot reduce task metrics because torch.distributed is not initialized."
                )
            dist.all_reduce(payload, op=dist.ReduceOp.SUM)

        loss_sums = payload[: len(names)]
        counts = payload[len(names) : 2 * len(names)]
        total_count = float(counts.sum().item())
        self.mean_loss = (
            float(loss_sums.sum().item()) / total_count
            if total_count > 0
            else None
        )
        for index, name in enumerate(names):
            count = float(counts[index].item())
            self.task_metrics[f"task_count/{name}"] = count
            if count > 0:
                self.task_metrics[f"task_loss/{name}"] = float(
                    loss_sums[index].item() / count
                )
        component_sums = payload[
            component_offset : component_offset + len(component_names)
        ]
        component_counts = payload[component_offset + len(component_names) :]
        for index, name in enumerate(component_names):
            count = float(component_counts[index].item())
            if count > 0:
                self.task_metrics[f"task_component_loss/{name}"] = float(
                    component_sums[index].item() / count
                )
        return self.task_metrics

    def _forward_or_skip(self, data, *, stage: str, batch_idx: int):
        """Run forward and make one shared keep/skip decision across ranks."""
        loss = None
        local_ready = False
        try:
            model = self._unwrapped_model()
            set_step_context = getattr(model, "set_training_step_context", None)
            if callable(set_step_context):
                set_step_context(self.global_step if stage == "training" else None)
            loss = self.model(data)
            local_ready = bool(torch.isfinite(loss.detach()).all().item())
            if not local_ready:
                self._report_rank_failure(
                    stage=stage,
                    batch_idx=batch_idx,
                    data=data,
                    message="non-finite loss detected",
                )
        except Exception as error:
            self._report_rank_failure(
                stage=stage,
                batch_idx=batch_idx,
                data=data,
                message=str(error),
                include_traceback=True,
            )

        if not self._all_ranks_true(local_ready):
            if self.accelerator.is_main_process:
                print(
                    f"⚠️ {stage.capitalize()} batch {batch_idx + 1}: "
                    "forward failed or produced a non-finite loss on at least "
                    "one rank; skipping on all ranks."
                )
            return None
        return loss

    def validate(self):
        seed = getattr(self, "validation_seed", None)
        if seed is None or self.val_dataloader is None:
            return self._validate()
        device = self.accelerator.device
        cuda_devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda" else []
        )
        # Include DataLoader iterator creation, which consumes the CPU RNG.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            return self._validate()

    def _validate(self):
        if self.val_dataloader is None:
            return 0.0

        module_training_states = [
            (module, module.training)
            for module in self.model.modules()
        ]
        self.model.eval()
        total_loss = 0.0
        total_count = 0

        try:
            iterator = enumerate(self.val_dataloader)
            pbar = tqdm(
                iterator,
                disable=not self.accelerator.is_main_process,
                desc=f"Epoch {self.epoch_id + 1}: Validating",
                total=self.num_validation_batches,
            )
            with torch.no_grad():
                for batch_idx, data in pbar:
                    if self.num_validation_batches is not None and batch_idx >= self.num_validation_batches:
                        break
                    validation_seed = getattr(self, "validation_seed", None)
                    if validation_seed is None:
                        loss = self._forward_or_skip(
                            data,
                            stage="validation",
                            batch_idx=batch_idx,
                        )
                    else:
                        device = self.accelerator.device
                        cuda_devices = (
                            [device.index if device.index is not None else torch.cuda.current_device()]
                            if device.type == "cuda"
                            else []
                        )
                        with torch.random.fork_rng(devices=cuda_devices):
                            torch.random.default_generator.manual_seed(validation_seed + batch_idx)
                            if device.type == "cuda":
                                torch.cuda.manual_seed(validation_seed + batch_idx)
                            loss = self._forward_or_skip(
                                data,
                                stage="validation",
                                batch_idx=batch_idx,
                            )
                    if loss is None:
                        continue
                    gathered = self.accelerator.gather_for_metrics(
                        loss.detach().float().reshape(1)
                    )
                    total_loss += gathered.sum().item()
                    total_count += gathered.numel()
                    if self.accelerator.is_main_process:
                        pbar.set_postfix(
                            {"val_loss": total_loss / max(total_count, 1)}
                        )
        finally:
            for module, was_training in module_training_states:
                module.training = was_training

        return total_loss / max(total_count, 1)

    def _run_validation(self):
        self.val_loss = self.validate()
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            print(
                "[Validation] Completed at "
                f"samples={self.samples_seen} global_step={self.global_step} "
                f"val_loss={self.val_loss:.6f}",
                flush=True,
            )
        self._call_callbacks("on_validation_end")
        return self.val_loss
       
    def train(self):
        self._call_callbacks("on_train_begin")

        for epoch_id in range(self.start_epoch, self.num_epochs):
            self.epoch_id = epoch_id
            self._call_callbacks("on_epoch_begin")
            # Accelerate normally advances DataLoaderShard.iteration from zero.
            # Explicitly use the trainer epoch so deterministic datasets remain
            # aligned after resuming from a later checkpoint.
            set_epoch = getattr(self.dataloader, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(epoch_id)
            else:
                dataset = getattr(self.dataloader, "dataset", None)
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(epoch_id)
            
            # Wrap tqdm with accelerator.main_process_* to ensure the progress bar is only shown on the main process
            pbar = tqdm(
                self.dataloader,
                disable=not self.accelerator.is_main_process,
                desc=f"Epoch {epoch_id+1}/{self.num_epochs}",
            )
            
            for batch_idx, data in enumerate(pbar):
                self.is_epoch_end_step = (
                    self.dataloader.end_of_dataloader
                    if isinstance(self.dataloader, ValidEpisodeLoader)
                    else batch_idx + 1 == len(self.dataloader)
                )
                if self.is_epoch_end_step:
                    pbar.total = batch_idx + 1
                local_batch_size = self._local_batch_size(data)
                self._call_callbacks("on_step_begin")
                with self.accelerator.accumulate(self.model):
                    self.optimizer.zero_grad()
                    self.loss = self._forward_or_skip(
                        data,
                        stage="training",
                        batch_idx=batch_idx,
                    )
                    if self.loss is None:
                        self.optimizer.zero_grad()
                        continue

                    self._reduce_training_task_metrics()

                    # Errors after backward starts cannot be skipped locally:
                    # distributed collectives may already be in flight.
                    self.accelerator.backward(self.loss)
                    self._clip_gradients()
                    self.optimizer.step()
                    self._record_deepspeed_grad_norm()
                    self.scheduler.step()

                self.global_step += 1
                self.last_step_samples = (
                    local_batch_size * int(self.accelerator.num_processes)
                )
                self.samples_seen = (
                    int(getattr(self, "samples_seen", 0))
                    + self.last_step_samples
                )
                if self.accelerator.is_main_process:
                    pbar.set_postfix(
                        {
                            "loss": (
                                self.mean_loss
                                if self.mean_loss is not None
                                else float(self.loss.detach().cpu().item())
                            ),
                            "samples": self.samples_seen,
                        }
                    )
                if _sample_interval_due(
                    self,
                    self.validation_every_n_samples,
                ):
                    if self.accelerator.is_main_process:
                        print(
                            "[Validation] Running at "
                            f"samples={self.samples_seen}",
                            flush=True,
                        )
                    self._run_validation()
                self._call_callbacks("on_step_end")
            if self.validation_every_n_samples is None:
                self._run_validation()
            self._call_callbacks("on_epoch_end")
    
        self._call_callbacks("on_train_end")
