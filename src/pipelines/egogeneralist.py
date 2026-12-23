from numpy import vdot
import os
import torch, types, copy,json,random
from typing import Optional, Union
from einops import reduce
from tqdm import tqdm
import torch.nn as nn
from collections.abc import Mapping, Sequence
from safetensors.torch import load_file
from ..trainers.util import DiffusionTrainingModule
from .util import BasePipeline, PipelineUnit, PipelineUnitRunner, ModelConfig, TeaCache, TemporalTiler_BCTHW
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit_intrinsic import (
    WanModel,
    RMSNorm,
    sinusoidal_embedding_1d,
)
from ..models.wan22_expert_router import Wan22ExpertRouter, load_wan22_a14b
from ..models.wan_video_text_encoder import WanTextEncoder, T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample 
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vace import VaceWanModel
from ..models.wan_video_motion_controller import WanMotionControllerModel
from ..models.skeleton_latent_action_decoder import WanSkeletonLatentActionDecoder
from ..distributed.task_sampling import (
    attach_zero_grad_dependencies,
    normalize_task_sampling_strategy,
    rank_balanced_task_index,
    validate_equal_task_weights,
)
from ..action_preview import (
    align_prediction_to_reference_camera,
    render_hand_camera_overlay,
    render_legacy_canonical_action_preview,
)
from ..task_config import compile_task, load_task_catalog, resolve_task, validate_task_catalog
from ..i2v_conditioning import assemble_i2v_condition, build_first_frame_video
from ..schedulers.flow_match import FlowMatchScheduler
from ..schedulers.flow_match_unipc import FlowUniPCMultistepScheduler
from ..prompters import WanPrompter
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..lora import GeneralLoRALoader
from PIL import Image
from torchvision.io import write_video

DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

WAN22_CHECKPOINT_SCHEMA_VERSIONS = frozenset({1, 2, 3, 4, 5, 6, 7})


def normalize_wan22_base(
    wan22_model_dir: Optional[str],
    wan22_model_type: Optional[str],
    wan22_i2v_model_dir: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Resolve the generic Wan2.2 selector while preserving the I2V alias."""
    if wan22_model_dir is not None and wan22_i2v_model_dir is not None:
        raise ValueError("Set only one of wan22_model_dir or wan22_i2v_model_dir.")
    if wan22_i2v_model_dir is not None:
        wan22_model_dir = wan22_i2v_model_dir
        if wan22_model_type not in (None, "i2v"):
            raise ValueError("wan22_i2v_model_dir can only be used with model type 'i2v'.")
        wan22_model_type = "i2v"
    if wan22_model_dir is not None and wan22_model_type not in {"i2v", "t2v"}:
        raise ValueError(
            "wan22_model_type must be 'i2v' or 't2v' when wan22_model_dir is set."
        )
    if wan22_model_dir is None and wan22_model_type is not None:
        raise ValueError("wan22_model_type requires wan22_model_dir.")
    return wan22_model_dir, wan22_model_type


def normalize_lora_adapter_targets(value) -> dict[str, tuple[str, ...]] | None:
    """Normalize optional per-adapter target modules without changing legacy LoRA."""
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping) or not value:
        raise TypeError("lora_adapter_target_modules must be a non-empty mapping.")
    normalized = {}
    for adapter_name, targets in value.items():
        if not isinstance(adapter_name, str) or not adapter_name.strip():
            raise TypeError("LoRA adapter names must be non-empty strings.")
        if isinstance(targets, str):
            targets = [item.strip() for item in targets.split(",") if item.strip()]
        elif isinstance(targets, Sequence):
            targets = list(targets)
        else:
            raise TypeError(
                f"LoRA targets for {adapter_name!r} must be a string or sequence."
            )
        if not targets or not all(isinstance(item, str) and item.strip() for item in targets):
            raise TypeError(f"LoRA adapter {adapter_name!r} has invalid target modules.")
        normalized[adapter_name] = tuple(targets)
    return normalized


def activate_lora_adapter_set(model, adapter_names) -> None:
    """Make adapter availability independent of PEFT injection order.

    Attention layers still select one adapter per packed row via
    ``adapter_names``. A layer such as the shared FFN, which owns only one of
    these adapters, therefore applies only that adapter in its normal forward.
    """
    adapter_names = list(adapter_names)
    for module in model.modules():
        if hasattr(module, "adapter_layer_names") and callable(
            getattr(module, "set_adapter", None)
        ):
            module.set_adapter(adapter_names)


def task_representation_contract(tasks) -> list[dict] | None:
    """Return the checkpoint-critical part of a task catalog."""
    if tasks is None:
        return None
    fields = (
        "name",
        "full_conditions",
        "targets",
        "first_frame_masks",
        "text",
        "video_sources",
        "adapter_overrides",
    )
    return [{field: task.get(field) for field in fields} for task in tasks]


def task_contracts_match(expected, actual, *, allow_text_override=False) -> bool:
    """Compare checkpoint task contracts, optionally ignoring prompt usage."""
    if not allow_text_override:
        return expected == actual

    def without_text(contract):
        if contract is None:
            return None
        return [
            {key: value for key, value in task.items() if key != "text"}
            for task in contract
        ]

    return without_text(expected) == without_text(actual)


def validate_wan22_task_mode(model_type, modalities, mode) -> None:
    """Reject task contracts that are undefined for the selected Wan2.2 base."""
    if model_type is None:
        return
    expected_rows = set(range(len(modalities)))
    if model_type == "i2v":
        covered_rows = set(mode["condition_indices"]) | set(
            mode.get("first_frame_mask_indices", [])
        )
        if covered_rows != expected_rows:
            missing = [modalities[idx] for idx in sorted(expected_rows - covered_rows)]
            raise ValueError(
                f"Wan2.2 I2V task {mode['name']!r} has no real first-image "
                f"source for {missing}. Pure text2all is unsupported by this base model."
            )
        return

    first_frame_rows = set(mode.get("first_frame_mask_indices", []))
    if first_frame_rows:
        names = [modalities[idx] for idx in sorted(first_frame_rows)]
        raise ValueError(
            f"Wan2.2 T2V task {mode['name']!r} must not use first-frame "
            f"conditions; found {names}."
        )
    covered_rows = set(mode["condition_indices"]) | set(mode["target_indices"])
    if covered_rows != expected_rows:
        missing = [modalities[idx] for idx in sorted(expected_rows - covered_rows)]
        raise ValueError(
            f"Wan2.2 T2V task {mode['name']!r} leaves modality rows undefined: "
            f"{missing}."
        )


def _posegrid_geometry_weighted_mse(
    error,
    valid_mask,
    geometry_masks,
    posegrid_target_position,
    geometry_weight,
):
    """Preserve global MSE while increasing visible action-geometry gradients."""
    if geometry_masks.ndim == 4:
        geometry_masks = geometry_masks.unsqueeze(0)
    if (
        geometry_masks.ndim != 5
        or geometry_masks.shape[0] != 1
        or geometry_masks.shape[1] != 2
    ):
        raise ValueError(
            "posegrid_geometry_masks must have shape [1,2,T,H,W], "
            f"got {tuple(geometry_masks.shape)}"
        )
    geometry_masks = geometry_masks.to(device=error.device, dtype=torch.float32)
    latent_frames, latent_height, latent_width = error.shape[-3:]
    source_frames = geometry_masks.shape[2]
    if source_frames != latent_frames:
        expected_source_frames = 4 * (latent_frames - 1) + 1
        if source_frames != expected_source_frames:
            raise ValueError(
                "Posegrid geometry-mask length does not match Wan VAE temporal "
                f"groups: expected {expected_source_frames} or {latent_frames}, "
                f"got {source_frames}"
            )
        first = geometry_masks[:, :, :1]
        remaining = geometry_masks[:, :, 1:].reshape(
            geometry_masks.shape[0],
            geometry_masks.shape[1],
            latent_frames - 1,
            4,
            geometry_masks.shape[3],
            geometry_masks.shape[4],
        )
        geometry_masks = torch.cat((first, remaining.amax(dim=3)), dim=2)
    if geometry_masks.shape[-2:] != (latent_height, latent_width):
        batch, channels, frames, height, width = geometry_masks.shape
        geometry_masks = torch.nn.functional.adaptive_max_pool2d(
            geometry_masks.reshape(batch * channels * frames, 1, height, width),
            output_size=(latent_height, latent_width),
        ).reshape(batch, channels, frames, latent_height, latent_width)
    geometry_union = geometry_masks.amax(dim=1, keepdim=True)
    spatial_weight = torch.ones_like(valid_mask)
    spatial_weight[posegrid_target_position] = (
        1.0 + (float(geometry_weight) - 1.0) * geometry_union[0]
    )
    denominator = valid_mask.sum() * error.shape[1] + 1e-6
    base_loss = (error * valid_mask).sum() / denominator
    weighted_loss = (error * valid_mask * spatial_weight).sum() / denominator
    return weighted_loss, base_loss, geometry_masks, geometry_union


class WanVideoPipeline(BasePipeline):

    def __init__(self, 
                 device="cuda", 
                 torch_dtype=torch.bfloat16, 
                 tokenizer_path=None,
                #  unit_names: list[str] = None
                 ):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter(tokenizer_path=tokenizer_path)
        self.text_encoder: WanTextEncoder = None # type: ignore
        self.image_encoder: WanImageEncoder = None # type: ignore
        self.dit: WanModel = None # type: ignore
        self.vae: WanVideoVAE = None # type: ignore
        self.skeleton_action_decoder: WanSkeletonLatentActionDecoder = None # type: ignore
        self.skeleton_action_decoder_modalities = set()
        self.first_frame_condition_latent_frames = 1
        self.wan22_model_type: Optional[str] = None
        self.is_wan22_i2v = False
        self.wan22_expert_router: Optional[Wan22ExpertRouter] = None
        self.sequence_parallel_context = None
        self.last_training_metrics = {}
        self.posegrid_geometry_loss_weight = 1.0
        self.motion_controller: WanMotionControllerModel = None # type: ignore
        self.vace: VaceWanModel = None # type: ignore
        self.in_iteration_models = ("dit", "motion_controller", "vace")
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_PromptEmbedder(),
        ]
       
        self.model_fn = model_fn_wan_video
        
    
    def load_lora(self, module, path, alpha=1):
        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device) # type: ignore
        lora = load_state_dict(path, torch_dtype=self.torch_dtype, device=self.device) # type: ignore
        loader.load(module, lora, alpha=alpha)

    def encode_multimodal_inputs(
        self,
        input_videos,
        modality_names=None,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        if isinstance(input_videos, list) and (
            modality_names is None or len(input_videos) == len(modality_names)
        ):
            video = torch.cat(input_videos, dim=0)
        else:
            video = input_videos[0] if isinstance(input_videos, list) else input_videos
        self.load_models_to_device(["vae"])
        video = self.preprocess_video(video)
        return self.vae.encode(
            video,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        ).to(dtype=self.torch_dtype, device=self.device)

    def encode_first_frame_conditions(
        self,
        input_videos,
        modality_names,
        first_frame_mask_indices,
        reference_latents,
        num_frames,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        first_frame_mask_indices = set(first_frame_mask_indices or [])
        if not first_frame_mask_indices:
            return {}
        if not (isinstance(input_videos, list) and len(input_videos) == len(modality_names)):
            return {}

        videos_to_encode = []
        output_slices = []
        offset = 0
        for idx, value in enumerate(input_videos):
            batch = value.shape[0]
            if idx in first_frame_mask_indices:
                first = value[:, :, :1].repeat(1, 1, num_frames, 1, 1).contiguous()
                videos_to_encode.append(first)
                output_slices.append(slice(offset, offset + batch))
            offset += batch

        if not videos_to_encode:
            return {}

        self.load_models_to_device(["vae"])
        video = torch.cat(videos_to_encode, dim=0)
        video = self.preprocess_video(video)
        encoded = self.vae.encode(
            video,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        ).to(dtype=self.torch_dtype, device=self.device)

        values = torch.zeros_like(reference_latents)
        mask = torch.zeros(
            reference_latents.shape[0],
            1,
            reference_latents.shape[2],
            reference_latents.shape[3],
            reference_latents.shape[4],
            dtype=reference_latents.dtype,
            device=reference_latents.device,
        )
        latent_frames = min(
            int(self.first_frame_condition_latent_frames),
            reference_latents.shape[2],
            encoded.shape[2],
        )
        encoded_offset = 0
        for out_slice in output_slices:
            batch = out_slice.stop - out_slice.start
            values[out_slice, :, :latent_frames] = encoded[encoded_offset: encoded_offset + batch, :, :latent_frames]
            mask[out_slice, :, :latent_frames] = 1.0
            encoded_offset += batch

        return {
            "latent_condition_values": values,
            "latent_condition_mask": mask,
        }

    def encode_wan22_i2v_conditions(
        self,
        input_videos,
        modality_names,
        reference_latents,
        num_frames,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        """Encode the official Wan2.2 native I2V condition for every packed row."""

        if not self.is_wan22_i2v:
            raise RuntimeError("Native Wan2.2 I2V conditioning requested on a non-Wan2.2 pipeline.")
        if not isinstance(input_videos, list) or len(input_videos) != len(modality_names):
            raise ValueError("Wan2.2 I2V requires one source video per packed modality row.")

        first_frame_videos = []
        for modality, video in zip(modality_names, input_videos):
            if video.ndim != 5 or video.shape[1] != 3:
                raise ValueError(
                    f"Wan2.2 I2V expects {modality!r} as [B,3,F,H,W], got {tuple(video.shape)}."
                )
            if video.shape[2] != num_frames:
                raise ValueError(
                    f"Wan2.2 I2V frame mismatch for {modality!r}: "
                    f"video={video.shape[2]}, requested={num_frames}."
                )
            first_frame_videos.append(build_first_frame_video(video))

        self.load_models_to_device(["vae"])
        condition_video = self.preprocess_video(torch.cat(first_frame_videos, dim=0))
        image_latents = self.vae.encode(
            condition_video,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        ).to(dtype=self.torch_dtype, device=self.device)
        y = assemble_i2v_condition(image_latents, num_frames=num_frames)
        expected = (
            reference_latents.shape[0],
            20,
            reference_latents.shape[2],
            reference_latents.shape[3],
            reference_latents.shape[4],
        )
        if tuple(y.shape) != expected:
            raise ValueError(
                f"Wan2.2 I2V condition shape mismatch: expected {expected}, got {tuple(y.shape)}."
            )
        return y

    def activate_wan22_expert(self, target_timestep) -> Optional[str]:
        if self.wan22_expert_router is None:
            return None
        return self.wan22_expert_router.activate_for_timestep(target_timestep)

    def training_loss(self, **inputs):
        timestep_id = torch.randint(0, self.scheduler.num_train_timesteps, (1,))
        timestep_weight = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        selected_expert = self.activate_wan22_expert(timestep_weight)

        training_mode = inputs["training_mode"]
        if isinstance(training_mode, dict):
            fixed_timestep = self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device)
            target_indices = training_mode["target_indices"]
            condition_indices = set(training_mode["condition_indices"])
            first_frame_mask_indices = set(training_mode.get("first_frame_mask_indices", []))
            first_frame_only_indices = first_frame_mask_indices - set(target_indices)
            timestep = [
                fixed_timestep if idx in condition_indices or idx in first_frame_only_indices else timestep_weight
                for idx in range(inputs["input_latents"].shape[0])
            ]
            inputs["latents"], sigmas = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
            training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)
            latent_condition_values = inputs.pop("latent_condition_values", None)
            latent_condition_mask = inputs.pop("latent_condition_mask", None)
            posegrid_geometry_masks = inputs.pop("posegrid_geometry_masks", None)
            effective_condition_mask = None
            if latent_condition_values is not None and latent_condition_mask is not None:
                effective_condition_mask = latent_condition_mask
                inputs["latents"] = (
                    inputs["latents"] * (1.0 - effective_condition_mask)
                    + latent_condition_values * effective_condition_mask
                )
            noise_pred = self.model_fn(**inputs, timestep=timestep)
            geometry_metrics = {}
            target_loss_metrics = {}
            modality_names = inputs.get("modality_names", ())
            posegrid_target_indices = [
                idx
                for idx in target_indices
                if idx < len(modality_names) and modality_names[idx] == "posegrid"
            ]
            use_geometry_loss = (
                self.posegrid_geometry_loss_weight > 1.0
                and bool(posegrid_target_indices)
            )
            if use_geometry_loss and posegrid_geometry_masks is None:
                raise KeyError(
                    "Posegrid geometry loss is enabled, but the dataset did not "
                    "return 'posegrid_geometry_masks'."
                )
            error = (
                noise_pred.float()[target_indices]
                - training_target.float()[target_indices]
            ).pow(2)
            loss_mask = (
                1.0 - effective_condition_mask.float()[target_indices]
                if effective_condition_mask is not None
                else torch.ones_like(error[:, :1])
            )
            geometry_union = None
            posegrid_target_position = None
            if effective_condition_mask is not None or use_geometry_loss:
                if use_geometry_loss:
                    posegrid_target_position = target_indices.index(
                        posegrid_target_indices[0]
                    )
                    loss, base_loss, geometry_masks, geometry_union = (
                        _posegrid_geometry_weighted_mse(
                            error,
                            loss_mask,
                            posegrid_geometry_masks,
                            posegrid_target_position,
                            self.posegrid_geometry_loss_weight,
                        )
                    )
                    pose_valid = loss_mask[posegrid_target_position]
                    valid_count = pose_valid.sum().clamp_min(1.0)
                    geometry_metrics = {
                        "posegrid_geometry/upper_limb_fraction": float(
                            (geometry_masks[0, 0:1] * pose_valid).sum().detach()
                            / valid_count
                        ),
                        "posegrid_geometry/camera_fraction": float(
                            (geometry_masks[0, 1:2] * pose_valid).sum().detach()
                            / valid_count
                        ),
                        "posegrid_geometry/union_fraction": float(
                            (geometry_union[0] * pose_valid).sum().detach()
                            / valid_count
                        ),
                    }
                    geometry_metrics.update(
                        {
                            "posegrid_geometry/base_loss": float(base_loss.detach()),
                            "posegrid_geometry/extra_loss": float(
                                (loss - base_loss).detach()
                            ),
                            "posegrid_geometry/loss_scale": float(
                                (loss / base_loss.clamp_min(1e-8)).detach()
                            ),
                            "posegrid_geometry/weighted_loss": float(loss.detach()),
                        }
                    )
                else:
                    loss = (error * loss_mask).sum() / (
                        loss_mask.sum() * error.shape[1] + 1e-6
                    )
            else:
                loss = torch.nn.functional.mse_loss(
                    noise_pred.float()[target_indices],
                    training_target.float()[target_indices],
                )
            if len(target_indices) > 1:
                for target_position, modality_index in enumerate(target_indices):
                    target_error = error[target_position : target_position + 1]
                    target_mask = loss_mask[target_position : target_position + 1]
                    if (
                        geometry_union is not None
                        and target_position == posegrid_target_position
                    ):
                        target_weight = 1.0 + (
                            self.posegrid_geometry_loss_weight - 1.0
                        ) * geometry_union
                        target_error = target_error * target_weight
                    target_loss = (target_error * target_mask).sum() / (
                        target_mask.sum() * target_error.shape[1] + 1e-6
                    )
                    if modality_index < len(modality_names):
                        target_loss_metrics[
                            f"target_loss/{modality_names[modality_index]}"
                        ] = float(target_loss.detach())
            if selected_expert is not None:
                self.last_training_metrics = {
                    "wan22/timestep": float(timestep_weight.detach().float().item()),
                    "wan22/high_noise": float(selected_expert == "high_noise"),
                    f"wan22/{selected_expert}_raw_loss": float(loss.detach().float().item()),
                    **geometry_metrics,
                    **target_loss_metrics,
                }
            elif geometry_metrics:
                self.last_training_metrics = {
                    **geometry_metrics,
                    **target_loss_metrics,
                }
            else:
                loss = loss * self.scheduler.training_weight(timestep_weight)
                self.last_training_metrics = target_loss_metrics
            return loss

        if training_mode == "t2RAIN":
                timestep = [
                    timestep_weight,
                    timestep_weight,
                    timestep_weight,
                    timestep_weight,
                ]
        elif training_mode == "R2AIN":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                timestep_weight,
                timestep_weight,
            ]
        elif training_mode == "A2RIN":
            timestep = [
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                timestep_weight,
            ]
        elif training_mode == "I2RAN":
            timestep = [
                timestep_weight,
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
            ]
        elif training_mode == "N2RAI":
            timestep = [
                timestep_weight,
                timestep_weight,
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "RA2IN":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                timestep_weight,
            ]
        elif training_mode == "RI2AN":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
            ]
        elif training_mode == "RN2AI":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "AI2RN":
            timestep = [
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
            ]
        elif training_mode == "AN2RI":
            timestep = [
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "IN2RA":
            timestep = [
                timestep_weight,
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "AIN2R":
            timestep = [
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "RIN2A":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "RAN2I":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
            ]
        elif training_mode == "RAI2N":
            timestep = [
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                timestep_weight,
            ]
        inputs["latents"], sigmas = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        noise_pred = self.model_fn(**inputs, timestep=timestep) # model_fn are used to predict noise
        if training_mode == "t2RAIN":
            loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float()) 
        elif training_mode == "R2AIN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[1,2,3]], training_target.float()[[1,2,3]])
        elif training_mode == "A2RIN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,2,3]], training_target.float()[[0,2,3]])
        elif training_mode == "I2RAN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,1,3]], training_target.float()[[0,1,3]])
        elif training_mode == "N2RAI":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,1,2]], training_target.float()[[0,1,2]])
        elif training_mode == "N2RAI":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,1,2]], training_target.float()[[0,1,2]])
        elif training_mode == "RA2IN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[2,3]], training_target.float()[[2,3]])
        elif training_mode == "RI2AN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[1,3]], training_target.float()[[1,3]])
        elif training_mode == "RN2AI":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[1,2]], training_target.float()[[1,2]])
        elif training_mode == "AI2RN":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,3]], training_target.float()[[0,3]])
        elif training_mode == "AN2RI":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,2]], training_target.float()[[0,2]])
        elif training_mode == "IN2RA":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0,1]], training_target.float()[[0,1]])
        elif training_mode == "AIN2R":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[0]], training_target.float()[[0]])
        elif training_mode == "RIN2A":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[1]], training_target.float()[[1]])
        elif training_mode == "RAN2I":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[2]], training_target.float()[[2]])
        elif training_mode == "RAI2N":
            loss = torch.nn.functional.mse_loss(noise_pred.float()[[3]], training_target.float()[[3]])
        loss = loss * self.scheduler.training_weight(timestep_weight)
        return loss
    
    def enable_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        self.vram_management_enabled = True
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.text_encoder is not None:
            dtype = next(iter(self.text_encoder.parameters())).dtype
            enable_vram_management(
                self.text_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Embedding: AutoWrappedModule,
                    T5RelativeEmbedding: AutoWrappedModule,
                    T5LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit is not None:
            dtype = next(iter(self.dit.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.motion_controller is not None:
            dtype = next(iter(self.motion_controller.parameters())).dtype
            enable_vram_management(
                self.motion_controller,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.vace is not None:
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.vace,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                    RMSNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
                        
    def initialize_usp(self):
        import torch.distributed as dist
        from xfuser.core.distributed import initialize_model_parallel, init_distributed_environment
        dist.init_process_group(backend="nccl", init_method="env://")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1,
            ulysses_degree=dist.get_world_size(),
        )
        torch.cuda.set_device(dist.get_rank())
            

    def enable_usp(self):
        from xfuser.core.distributed import get_sequence_parallel_world_size
        from ..distributed.xdit_context_parallel import usp_attn_forward, usp_dit_forward

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn) # type: ignore
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True

    def vae_normal_output_to_image(self, vae_output, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a torch.Tensor to PIL.Image
        if pattern != "H W C":
            vae_output = reduce(vae_output, f"{pattern} -> H W C", reduction="mean") # H W C
        normal_unit = vae_output / (torch.norm(vae_output, dim=-1, keepdim=True) + 1e-6) # [-1,1] unit
        return normal_unit.permute(2,0,1) # C H W

    def vae_normal_output_to_video(self, vae_output, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a torch.Tensor to list of PIL.Image
        if pattern != "T H W C":
            vae_output = reduce(vae_output, f"{pattern} -> T H W C", reduction="mean")
        video_normal_unit = []
        for image in vae_output:
            normal_unit= self.vae_normal_output_to_image(image, pattern="H W C", min_value=min_value, max_value=max_value)
            video_normal_unit.append(normal_unit)
        return torch.stack(video_normal_unit, dim=1)
    
    def vae_output_to_image(self, vae_output, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a torch.Tensor to PIL.Image
        if pattern != "H W C":
            vae_output = reduce(vae_output, f"{pattern} -> H W C", reduction="mean") # H W C
        return vae_output.permute(2,0,1) # C H W

    def vae_output_to_video(self, vae_output, pattern="B C T H W", min_value=-1, max_value=1):
        if pattern != "T H W C":
            vae_output = reduce(vae_output, f"{pattern} -> T H W C", reduction="mean")
        video_output = []
        for image in vae_output:
            image = self.vae_output_to_image(image, pattern="H W C", min_value=min_value, max_value=max_value)
            video_output.append(image)
        return torch.stack(video_output, dim=1) # C T H W

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-14B", origin_file_pattern="google/*"),
        local_model_path: str = "./models",
        skip_download: bool = False,
        redirect_common_files: bool = True,
        use_usp=False,
        wan22_model_dir: Optional[str] = None,
        wan22_model_type: Optional[str] = None,
        wan22_i2v_model_dir: Optional[str] = None,
        wan22_expert_boundary: float = 900.0,
        wan22_expert_storage: str = "cpu_swap",
    ):
        wan22_model_dir, wan22_model_type = normalize_wan22_base(
            wan22_model_dir,
            wan22_model_type,
            wan22_i2v_model_dir,
        )
        if wan22_model_dir is not None and use_usp:
            raise NotImplementedError(
                "The legacy USP patch does not preserve EgoGeneralist CMSA or Wan2.2 conditioning; "
                "leave use_usp disabled until the CMSA parity implementation is available."
            )
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-14B",
                "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-14B",
                # "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if model_config.origin_file_pattern in redirect_dict and model_config.model_id != redirect_dict[model_config.origin_file_pattern]:
                    print(f"To avoid repeatedly downloading model files, ({model_config.model_id}, {model_config.origin_file_pattern}) is redirected to ({redirect_dict[model_config.origin_file_pattern]}, {model_config.origin_file_pattern}). You can use `redirect_common_files=False` to disable file redirection.")
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern]
        
        # Initialize pipeline
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype) # type: ignore
        if use_usp: pipe.initialize_usp()
        
        # Download and load models
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.download_if_necessary(local_model_path, skip_download=skip_download, use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )
        
        # Load models
        pipe.text_encoder = model_manager.fetch_model("wan_video_text_encoder") # type: ignore
        if wan22_model_dir is not None:
            pipe.dit, pipe.wan22_expert_router = load_wan22_a14b(
                wan22_model_dir,
                device=device,
                dtype=torch_dtype,
                boundary=wan22_expert_boundary,
                storage_mode=wan22_expert_storage,
                model_type=wan22_model_type,
            )
            pipe.wan22_model_type = wan22_model_type
            pipe.is_wan22_i2v = wan22_model_type == "i2v"
            print(
                f"[Wan2.2 {wan22_model_type.upper()}-A14B] Loaded low/high base banks; "
                f"whole-forward boundary={wan22_expert_boundary:g}, "
                f"storage={wan22_expert_storage}."
            )
        else:
            config_path = "configs/wan2_1_14b_t2v_dit_config.json"
            with open(config_path, "r") as f:
                dit_kwargs = json.load(f)
            pipe.dit = WanModel(**dit_kwargs)
            pipe.dit.to(dtype=torch_dtype, device=device)
            state_dict = {}
            for i in range(1,7):
                ckpt_path = f"models/Wan-AI/Wan2.1-T2V-14B/diffusion_pytorch_model-0000{i}-of-00006.safetensors"
                state_dict.update(load_file(ckpt_path))
            incompatible = pipe.dit.load_state_dict(state_dict, strict=False)
            missing_keys = list(getattr(incompatible, "missing_keys", []))
            unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
            loaded_keys = [k for k in state_dict.keys() if k not in unexpected_keys]
            print(f"Loaded keys ({len(loaded_keys)}):")
            for k in loaded_keys:
                print(f"- {k}")
            print(f"Missing keys ({len(missing_keys)}):")
            for k in missing_keys:
                print(f"- {k}")
            print(f"Unexpected keys ({len(unexpected_keys)}):")
            for k in unexpected_keys:
                print(f"- {k}")
        pipe.vae = model_manager.fetch_model("wan_video_vae") # type: ignore
        pipe.image_encoder = model_manager.fetch_model("wan_video_image_encoder") # type: ignore
        pipe.motion_controller = model_manager.fetch_model("wan_video_motion_controller") # type: ignore
        pipe.vace = model_manager.fetch_model("wan_video_vace") # type: ignore

        # Initialize tokenizer
        tokenizer_config.download_if_necessary(local_model_path, skip_download=skip_download)
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(tokenizer_config.path)
        
        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        **kwargs 
    ):
        inputs_shared = kwargs.copy()
        num_inference_steps = inputs_shared.pop("num_inference_steps", 50)
        denoising_strength = inputs_shared.get("denoising_strength", 1.0)
        sigma_shift = inputs_shared.get("sigma_shift", 5.0)
        prompt = inputs_shared.pop("prompt", "")
        tea_cache_l1_thresh = inputs_shared.pop("tea_cache_l1_thresh", None)
        tea_cache_model_id = inputs_shared.pop("tea_cache_model_id", "")
        negative_prompt = inputs_shared.pop("negative_prompt", "")
        vace_reference_image = inputs_shared.get("vace_reference_image", None)
        cfg_scale = inputs_shared.get("cfg_scale", 5.0)
        cfg_merge = inputs_shared.get("cfg_merge", False)
        tiled = inputs_shared.get("tiled", True)
        tile_size = inputs_shared.get("tile_size", (30,52))
        tile_stride = inputs_shared.get("tile_stride", (15,26))
        # Scheduler, here is the flow matching scheduler
        scheduler_copy = copy.deepcopy(self.scheduler)
        scheduler_copy.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        training_mode = inputs_shared.get("training_mode")
        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        

        for unit in self.units: # type: ignore
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega) # type: ignore

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}

        B, C, T, H, W = inputs_shared["latents"].shape
        noise_0 = inputs_shared["latents"][ [0] ]
        if training_mode == "R2AIN":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "A2RIN":
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "I2RAN":
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "N2RAI":
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RA2IN":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RI2AN":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RN2AI":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "AI2RN":
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "AN2RI":
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "IN2RA":
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "AIN2R":
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RIN2A":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RAN2I":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][3], sigmas = self.scheduler.add_noise(inputs_shared["inference_normal_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
        elif training_mode == "RAI2N":
            inputs_shared["latents"][0], sigmas = self.scheduler.add_noise(inputs_shared["inference_rgb_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][1], sigmas = self.scheduler.add_noise(inputs_shared["inference_albedo_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))
            inputs_shared["latents"][2], sigmas = self.scheduler.add_noise(inputs_shared["inference_irradiance_latents"], noise_0, self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device))

        for progress_id, timestep in enumerate(tqdm(scheduler_copy.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            if training_mode == "t2RAIN":
                timestep = [
                    timestep,
                    timestep,
                    timestep,
                    timestep,
                ]
            elif training_mode == "R2AIN":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    timestep,
                    timestep,
                ]
            elif training_mode == "A2RIN":
                timestep = [
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    timestep,
                ]
            elif training_mode == "I2RAN":
                timestep = [
                    timestep,
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                ]
            elif training_mode == "N2RAI":
                timestep = [
                    timestep,
                    timestep,
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "RA2IN":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    timestep,
                ]
            elif training_mode == "RI2AN":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                ]
            elif training_mode == "RN2AI":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "AI2RN":
                timestep = [
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                ]
            elif training_mode == "AN2RI":
                timestep = [
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "IN2RA":
                timestep = [
                    timestep,
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "AIN2R":
                timestep = [
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "RIN2A":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "RAN2I":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                ]
            elif training_mode == "RAI2N":
                timestep = [
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    self.scheduler.timesteps[torch.tensor([999])].to(dtype=self.torch_dtype, device=self.device),
                    timestep,
                ]
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep) 
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega) 
            else:
                noise_pred = noise_pred_posi

            # Scheduler
            if training_mode == "t2RAIN":
                inputs_shared["latents"] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"]) 
            elif training_mode == "R2AIN":
                inputs_shared["latents"][[1,2,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[1,2,3]] 
            elif training_mode == "A2RIN":
                inputs_shared["latents"][[0,2,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,2,3]] 
            elif training_mode == "I2RAN":
                inputs_shared["latents"][[0,1,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,1,3]] 
            elif training_mode == "N2RAI":
                inputs_shared["latents"][[0,1,2]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,1,2]]
            elif training_mode == "RA2IN":
                inputs_shared["latents"][[2,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[2,3]] 
            elif training_mode == "RI2AN":
                inputs_shared["latents"][[1,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[1,3]] 
            elif training_mode == "RN2AI":
                inputs_shared["latents"][[1,2]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[1,2]] 
            elif training_mode == "AI2RN":
                inputs_shared["latents"][[0,3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,3]] 
            elif training_mode == "AN2RI":
                inputs_shared["latents"][[0,2]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,2]] 
            elif training_mode == "IN2RA":
                inputs_shared["latents"][[0,1]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0,1]] 
            elif training_mode == "AIN2R":
                inputs_shared["latents"][[0]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[0]]   
            elif training_mode == "RIN2A":
                inputs_shared["latents"][[1]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[1]] 
            elif training_mode == "RAN2I":
                inputs_shared["latents"][[2]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[2]] 
            elif training_mode == "RAI2N":
                inputs_shared["latents"][[3]] = scheduler_copy.step(noise_pred, scheduler_copy.timesteps[progress_id], inputs_shared["latents"])[[3]] 

       
        
        if vace_reference_image is not None:
            inputs_shared["latents"] = inputs_shared["latents"][:, :, 1:]

        # Decode
        self.load_models_to_device(['vae'])
        video_dict = {}
        if training_mode == "t2RAIN":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        elif training_mode == "R2AIN":
            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        elif training_mode == "A2RIN":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_albedo = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["irradiance"] = video_albedo # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        elif training_mode == "I2RAN":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        elif training_mode == "N2RAI":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]
        elif training_mode == "RA2IN":
            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]

        elif training_mode == "RI2AN":
            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]

        elif training_mode == "RN2AI":
            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]

            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]

        
        elif training_mode == "AI2RN":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        
        elif training_mode == "AN2RI":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]
        
        elif training_mode == "IN2RA":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]

            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]
        
        elif training_mode == "AIN2R":
            video_rgb = self.vae.decode(inputs_shared["latents"][[0]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_rgb = self.vae_output_to_video(video_rgb, pattern="B C T H W")
            video_dict["rgb"] = video_rgb # torch.tensor[c,t,h,w]
        
        elif training_mode == "RIN2A":
            video_albedo = self.vae.decode(inputs_shared["latents"][[1]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_albedo = self.vae_output_to_video(video_albedo, pattern="B C T H W")
            video_dict["albedo"] = video_albedo # torch.tensor[c,t,h,w]
        
        elif training_mode == "RAN2I":
            video_irradiance = self.vae.decode(inputs_shared["latents"][[2]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_irradiance = self.vae_output_to_video(video_irradiance, pattern="B C T H W")
            video_dict["irradiance"] = video_irradiance # torch.tensor[c,t,h,w]
        
        elif training_mode == "RAI2N":
            video_normal = self.vae.decode(inputs_shared["latents"][[3]], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            video_normal_unit= self.vae_normal_output_to_video(video_normal)
            video_dict["normal_unit"] = video_normal_unit # torch.tensor[c,t,h,w]
        


 
        return video_dict

class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        if isinstance(height, torch.Tensor):
            height = height[0].item()
        if isinstance(width, torch.Tensor):
            width = width[0].item()
        if isinstance(num_frames, torch.Tensor):
            num_frames = num_frames[0].item()
        result = pipe.check_resize_height_width(height, width, num_frames)
        if len(result) == 2:
            height, width = result
        else:
            height, width, num_frames = result
        return {"height": height, "width": width, "num_frames": num_frames}

class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device", "num_modalities"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, num_modalities=None):
        length = (num_frames - 1) // 4 + 1 
        num_modalities = 4 if num_modalities is None else int(num_modalities)
        noise = pipe.generate_noise((num_modalities, 16, length, height//8, width//8), seed=seed, rand_device=rand_device) 
        return {"noise": noise}

class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
   
    def __init__(self):
        super().__init__(
            input_params=("input_videos", "noise", "tiled", "tile_size", "tile_stride", "is_inference", "modality_index", "inference_rgb", "inference_albedo", "inference_irradiance", "inference_normal", "height", "width", "num_frames", "training_mode", "modality_names"),
            onload_model_names=("vae",)
        )
    def process(self, pipe: WanVideoPipeline, input_videos, noise, tiled, tile_size, tile_stride, is_inference, modality_index, inference_rgb, inference_albedo, inference_irradiance, inference_normal, height, width, num_frames, training_mode, modality_names):
        if is_inference:
       
            if training_mode == "t2RAIN":
                return {"latents": noise}
            elif training_mode == "R2AIN":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_rgb_latents": inference_rgb_latents}
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_rgb_latents": inference_rgb_latents}
            elif training_mode == "A2RIN":
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_albedo_latents": inference_albedo_latents}
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_albedo_latents": inference_albedo_latents}
            elif training_mode == "I2RAN":
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_irradiance_latents": inference_irradiance_latents}
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_irradiance_latents": inference_irradiance_latents}
            elif training_mode == "N2RAI":
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_normal_latents": inference_normal_latents}
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                    return {"latents": noise, "inference_normal_latents": inference_normal_latents}
            elif training_mode == "RA2IN":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_albedo_latents": inference_albedo_latents}
            elif training_mode == "RI2AN":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_irradiance_latents": inference_irradiance_latents}
   
            elif training_mode == "RN2AI":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_normal_latents": inference_normal_latents}

            elif training_mode == "AI2RN":
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_albedo_latents": inference_albedo_latents, "inference_irradiance_latents": inference_irradiance_latents}
            # AN2RI: Albedo, Normal to RGB, Irradiance - 需要 Albedo 和 Normal 条件
            elif training_mode == "AN2RI":
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_albedo_latents": inference_albedo_latents, "inference_normal_latents": inference_normal_latents}

            elif training_mode == "IN2RA":
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_irradiance_latents": inference_irradiance_latents, "inference_normal_latents": inference_normal_latents}
   
            elif training_mode == "AIN2R":
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_albedo_latents": inference_albedo_latents, "inference_irradiance_latents": inference_irradiance_latents, "inference_normal_latents": inference_normal_latents}

            elif training_mode == "RIN2A":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_irradiance_latents": inference_irradiance_latents, "inference_normal_latents": inference_normal_latents}

            elif training_mode == "RAN2I":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_normal is not None and isinstance(inference_normal, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_image(inference_normal.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_normal is not None and isinstance(inference_normal, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_normal = pipe.preprocess_video(inference_normal)
                    inference_normal_latents = pipe.vae.encode(inference_normal, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_albedo_latents": inference_albedo_latents, "inference_normal_latents": inference_normal_latents}

            elif training_mode == "RAI2N":
                if inference_rgb is not None and isinstance(inference_rgb, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_image(inference_rgb.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_rgb is not None and isinstance(inference_rgb, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_rgb = pipe.preprocess_video(inference_rgb)
                    inference_rgb_latents = pipe.vae.encode(inference_rgb, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_albedo is not None and isinstance(inference_albedo, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_image(inference_albedo.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_albedo is not None and isinstance(inference_albedo, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_albedo = pipe.preprocess_video(inference_albedo)
                    inference_albedo_latents = pipe.vae.encode(inference_albedo, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                if inference_irradiance is not None and isinstance(inference_irradiance, Image.Image):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_image(inference_irradiance.resize((width, height))).to(pipe.device).to(pipe.torch_dtype)[:,:,None]
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                elif inference_irradiance is not None and isinstance(inference_irradiance, torch.Tensor):
                    pipe.load_models_to_device(["vae"])
                    inference_irradiance = pipe.preprocess_video(inference_irradiance)
                    inference_irradiance_latents = pipe.vae.encode(inference_irradiance, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
                return {"latents": noise, "inference_rgb_latents": inference_rgb_latents, "inference_albedo_latents": inference_albedo_latents, "inference_irradiance_latents": inference_irradiance_latents}
            return {"latents": noise}
        input_latents = pipe.encode_multimodal_inputs(
            input_videos=input_videos,
            modality_names=modality_names,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        assert input_latents.shape[1] == noise.shape[1], "input_latents.shape[1] != noise.shape[1]"
        if pipe.scheduler.training:
            outputs = {"latents": noise, "input_latents": input_latents}
            if isinstance(training_mode, dict):
                if pipe.is_wan22_i2v:
                    outputs["y"] = pipe.encode_wan22_i2v_conditions(
                        input_videos=input_videos,
                        modality_names=modality_names,
                        reference_latents=input_latents,
                        num_frames=num_frames,
                        tiled=tiled,
                        tile_size=tile_size,
                        tile_stride=tile_stride,
                    )
                else:
                    outputs.update(
                        pipe.encode_first_frame_conditions(
                            input_videos=input_videos,
                            modality_names=modality_names,
                            first_frame_mask_indices=training_mode.get("first_frame_mask_indices", []),
                            reference_latents=input_latents,
                            num_frames=num_frames,
                            tiled=tiled,
                            tile_size=tile_size,
                            tile_stride=tile_stride,
                        )
                    )
            return outputs
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}

class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True, # 
            input_params_posi={"prompt": "prompt", "positive": "positive"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
            onload_model_names=("text_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, prompt, positive) -> dict:
        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = pipe.prompter.encode_prompt(prompt, positive=positive, device=str(pipe.device)) 
        return {"context": prompt_emb}
        
def model_fn_wan_video(
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None, # type: ignore
    vace: VaceWanModel = None, # type: ignore
    latents: torch.Tensor = None, # type: ignore
    timestep: torch.Tensor = None, # type: ignore
    context: torch.Tensor = None, # type: ignore
    clip_feature: Optional[torch.Tensor] = None, # type: ignore
    y: Optional[torch.Tensor] = None, # type: ignore
    reference_latents = None, # type: ignore
    vace_context = None, # type: ignore
    vace_scale = 1.0, # type: ignore
    tea_cache: TeaCache = None, # type: ignore
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None, # type: ignore
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = True,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None, # type: ignore
    training_mode: str = None,
    sequence_parallel_context = None,
    **kwargs,
):
    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(
            dit=dit,
            motion_controller=motion_controller,
            vace=vace,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            vace_context=vace_context,
            vace_scale=vace_scale,
            tea_cache=tea_cache,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            motion_bucket_id=motion_bucket_id,
        )
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video,
            sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1
        )
    
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)
    
    t = torch.cat([dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep[i])) for i in range(len(timestep))], dim=0) # 4 1536(d)
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim)) 
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
    context = dit.text_embedding(context) 

    x = latents # noise
    B = x.shape[0]
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)


    if dit.has_vae_input:
        if y is None:
            raise ValueError("Wan I2V forward requires the native VAE/mask condition `y`.")
        if y.shape[0] != x.shape[0] or y.shape[2:] != x.shape[2:]:
            raise ValueError(
                f"Wan I2V x/y mismatch: x={tuple(x.shape)}, y={tuple(y.shape)}."
            )
        x = torch.cat([x, y], dim=1)
    if dit.has_clip_input:
        if clip_feature is None:
            raise ValueError("This Wan model requires CLIP image features.")
        clip_embdding = dit.img_emb(clip_feature).repeat(B, 1, 1)
        context = torch.cat([clip_embdding, context], dim=1)

    x, (f, h, w) = dit.patchify(x, control_camera_latents_input) # type: ignore

    # Reference image 
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1) 
        f += 1
    
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device) 

    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False
        
    if vace_context is not None:
        vace_hints = vace(x, vace_context, context, t_mod, freqs)
    
    sequence_shard = None
    sequence_parallel_enabled = (
        sequence_parallel_context is not None
        and sequence_parallel_context.enabled
    )
    if sequence_parallel_enabled and use_unified_sequence_parallel:
        raise ValueError("Use either EgoGeneralist sequence parallelism or legacy USP, not both.")
    if sequence_parallel_enabled:
        if tea_cache is not None or vace_context is not None:
            raise NotImplementedError(
                "EgoGeneralist sequence-parallel preview does not support TeaCache or VACE."
            )
        x, sequence_shard = sequence_parallel_context.split_sequence(x, dim=1)

    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward(module, training_mode):
            def custom_forward(*inputs):
                return module(*inputs, training_mode=training_mode)
            return custom_forward
        
        for block_id, block in enumerate(dit.blocks):
            if use_gradient_checkpointing_offload:
                with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint( # type: ignore
                        create_custom_forward(block, training_mode),
                        x, context, t_mod, freqs,
                        use_reentrant=False,
                    )
            elif use_gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint( # type: ignore
                    create_custom_forward(block, training_mode),
                    x, context, t_mod, freqs,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    context.to(x.dtype),
                    t_mod,
                    freqs,
                    training_mode=training_mode,
                    sequence_parallel_context=sequence_parallel_context,
                    sequence_shard=sequence_shard,
                )
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[get_sequence_parallel_rank()]
                x = x + current_vace_hint * vace_scale
        if tea_cache is not None:
            tea_cache.store(x)
            
    x = dit.head(x, t)
    if sequence_parallel_enabled:
        x = sequence_parallel_context.gather_sequence(x, sequence_shard, dim=1)
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1]:] # type: ignore
        f -= 1
    x = dit.unpatchify(x, (f, h, w)) # type: ignore just a rearrangement
    return x

class EgoGeneralist(DiffusionTrainingModule): 
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32, lora_modalities:list[str]=None,
        lora_adapter_target_modules: Optional[dict] = None,
        use_gradient_checkpointing=True, 
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        resume_from_checkpoint: Optional[str] = None,
        modalities: Optional[list[str]] = None,
        condition_adapter_modalities: Optional[list[str]] = None,
        training_tasks: Optional[list[dict]] = None,
        training_task_catalog: Optional[str] = None,
        task_sampling_strategy: str = "broadcast_random",
        task_text_dropout: Optional[dict[str, float]] = None,
        allow_task_text_override: bool = False,
        first_frame_condition_latent_frames: int = 1,
        skeleton_action_decoder_checkpoint: Optional[str] = None,
        skeleton_action_decoder_params: Optional[dict] = None,
        skeleton_action_decoder_modalities: Optional[list[str]] = None,
        skeleton_action_decoder_gt_key: str = "action",
        wan22_model_dir: Optional[str] = None,
        wan22_model_type: Optional[str] = None,
        wan22_i2v_model_dir: Optional[str] = None,
        wan22_expert_boundary: float = 900.0,
        wan22_expert_storage: str = "cpu_swap",
        posegrid_geometry_loss_weight: float = 1.0,
    ):
        super().__init__()
        # Task contracts are compiled before the heavyweight pipeline is
        # constructed, so resolve the base profile first and never depend on
        # ``self.pipe`` during task parsing.
        wan22_model_dir, wan22_model_type = normalize_wan22_base(
            wan22_model_dir,
            wan22_model_type,
            wan22_i2v_model_dir,
        )
        self.wan22_model_dir = wan22_model_dir
        self.wan22_model_type = wan22_model_type
        self.wan22_i2v_model_dir = (
            wan22_model_dir if wan22_model_type == "i2v" else None
        )
        self.wan22_base_model = (
            f"Wan2.2-{wan22_model_type.upper()}-A14B"
            if wan22_model_type is not None
            else None
        )
        if isinstance(modalities, str):
            try:
                modalities = json.loads(modalities)
            except json.JSONDecodeError:
                modalities = [item.strip() for item in modalities.split(",") if item.strip()]
        self.modalities = tuple(modalities) if modalities is not None else ("rgb", "albedo", "irradiance", "normal")
        self.use_generic_modalities = modalities is not None
        self.checkpoint_task_representation_contract = None
        self.lora_adapter_target_modules = normalize_lora_adapter_targets(
            lora_adapter_target_modules
        )
        if isinstance(condition_adapter_modalities, str):
            try:
                condition_adapter_modalities = json.loads(condition_adapter_modalities)
            except json.JSONDecodeError:
                condition_adapter_modalities = [
                    item.strip()
                    for item in condition_adapter_modalities.split(",")
                    if item.strip()
                ]
        self.condition_adapter_modalities = set(condition_adapter_modalities or [])
        if training_tasks is not None and training_task_catalog is not None:
            raise ValueError("Set only one of training_tasks or training_task_catalog.")
        if training_task_catalog is not None:
            training_tasks = load_task_catalog(training_task_catalog, modalities=self.modalities)
        self.training_task_definitions = self._normalize_training_tasks(training_tasks)
        self.training_tasks = self._parse_training_tasks(self.training_task_definitions)
        if isinstance(task_text_dropout, str):
            task_text_dropout = json.loads(task_text_dropout)
        if task_text_dropout is not None and not isinstance(task_text_dropout, Mapping):
            raise TypeError("task_text_dropout must be a task-to-probability mapping.")
        self.task_text_dropout = {
            str(name): float(probability)
            for name, probability in (task_text_dropout or {}).items()
        }
        invalid_text_dropout = {
            name: probability
            for name, probability in self.task_text_dropout.items()
            if not 0.0 <= probability <= 1.0
        }
        if invalid_text_dropout:
            raise ValueError(
                "task_text_dropout probabilities must be in [0, 1], got "
                f"{invalid_text_dropout}."
            )
        self.allow_task_text_override = bool(allow_task_text_override)
        self.task_sampling_strategy = normalize_task_sampling_strategy(
            task_sampling_strategy
        )
        self._training_optimizer_step: int | None = None
        self._last_training_task_index: int | None = None
        self._last_training_task_loss: float | None = None
        self._last_training_task_components: dict[str, float] = {}
        self._training_task_component_names = tuple(
            f"{mode['name']}/{source_names[target_index]}"
            for mode in (self.training_tasks or ())
            if len(mode["target_indices"]) > 1
            for source_names in (self._mode_source_names(mode),)
            for target_index in mode["target_indices"]
        )
        if self.task_sampling_strategy == "rank_balanced":
            if not self.training_tasks:
                raise ValueError(
                    "rank_balanced task sampling requires an explicit training task catalog."
                )
            validate_equal_task_weights(
                [mode.get("sampling_weight", 1.0) for mode in self.training_tasks]
            )
        print(
            "[TaskSampling] "
            f"strategy={self.task_sampling_strategy} "
            f"tasks={[mode['name'] for mode in self.training_tasks or []]}"
        )
        if isinstance(skeleton_action_decoder_modalities, str):
            try:
                skeleton_action_decoder_modalities = json.loads(skeleton_action_decoder_modalities)
            except json.JSONDecodeError:
                skeleton_action_decoder_modalities = [
                    item.strip()
                    for item in skeleton_action_decoder_modalities.split(",")
                    if item.strip()
                ]
        self.skeleton_action_decoder_modalities = set(skeleton_action_decoder_modalities or [])
        self.skeleton_action_decoder_gt_key = skeleton_action_decoder_gt_key
        self.wan22_expert_boundary = float(wan22_expert_boundary)
        self.wan22_expert_storage = wan22_expert_storage
        self.posegrid_geometry_loss_weight = float(posegrid_geometry_loss_weight)
        if self.posegrid_geometry_loss_weight < 1.0:
            raise ValueError("posegrid_geometry_loss_weight must be at least 1.0")
        # Load models
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            model_configs += [ModelConfig(path=path) for path in model_paths]
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1]) for i in model_id_with_origin_paths]
        tokenizer_root = wan22_model_dir or "models/Wan-AI/Wan2.1-T2V-14B"
        tokenizer_config = ModelConfig(path=os.path.join(tokenizer_root, "google", "umt5-xxl"))
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        self.device = device
        print(f"Using device: {device}")
        self.torch_dtype = torch.bfloat16
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            tokenizer_config=tokenizer_config,
            model_configs=model_configs,
            redirect_common_files=False,
            wan22_model_dir=wan22_model_dir,
            wan22_model_type=wan22_model_type,
            wan22_expert_boundary=wan22_expert_boundary,
            wan22_expert_storage=wan22_expert_storage,
        ) # Load pretrained weights
        self.pipe.posegrid_geometry_loss_weight = self.posegrid_geometry_loss_weight
        checkpoint_metadata = None
        if resume_from_checkpoint is not None and self.pipe.wan22_model_type is not None:
            metadata_path = os.path.join(
                os.path.dirname(resume_from_checkpoint),
                "checkpoint_metadata.json",
            )
            if not os.path.isfile(metadata_path):
                raise ValueError(
                    "Wan2.2 checkpoints require checkpoint_metadata.json; "
                    "refusing to load an untyped Wan2.1/legacy LoRA checkpoint."
                )
            with open(metadata_path, "r", encoding="utf-8") as handle:
                checkpoint_metadata = json.load(handle)
            if not isinstance(checkpoint_metadata, dict):
                raise TypeError("checkpoint_metadata.json must contain a JSON object.")
            schema_version = checkpoint_metadata.get("schema_version", 1)
            if (
                not isinstance(schema_version, int)
                or isinstance(schema_version, bool)
                or schema_version not in WAN22_CHECKPOINT_SCHEMA_VERSIONS
            ):
                raise ValueError(
                    "Unsupported Wan2.2 checkpoint metadata schema_version: "
                    f"{schema_version!r}."
                )
            retired_gate_mode = checkpoint_metadata.get(
                "rgb_cross_modal_gate_mode", "legacy_shared"
            )
            retired_token_routing = checkpoint_metadata.get(
                "rgb_condition_token_routing",
                checkpoint_metadata.get("rgb_posegrid_token_routing", "off"),
            )
            if retired_gate_mode != "legacy_shared" or retired_token_routing != "off":
                raise ValueError(
                    "Unsupported cross-modal routing configuration in checkpoint."
                )
            if checkpoint_metadata.get("base_model") != self.wan22_base_model:
                raise ValueError(
                    f"Incompatible LoRA base model: {checkpoint_metadata.get('base_model')!r}."
                )
            checkpoint_model_type = checkpoint_metadata.get("model_type")
            if schema_version >= 7 and checkpoint_model_type != self.wan22_model_type:
                raise ValueError(
                    "Checkpoint Wan2.2 model type does not match the current configuration: "
                    f"checkpoint={checkpoint_model_type!r}, current={self.wan22_model_type!r}."
                )
            if (
                self.wan22_model_type == "t2v"
                and checkpoint_metadata.get("first_frame_condition") != "none"
            ):
                raise ValueError(
                    "Wan2.2 T2V checkpoint does not declare the expected "
                    "no-first-frame task contract."
                )
            if checkpoint_metadata.get("shared_across_noise_experts") is not True:
                raise ValueError(
                    "Checkpoint does not declare one LoRA set shared across both experts."
                )
            if float(checkpoint_metadata.get("expert_boundary", -1)) != self.wan22_expert_boundary:
                raise ValueError(
                    "Checkpoint expert boundary does not match the current Wan2.2 configuration."
                )
            if tuple(checkpoint_metadata.get("modalities", ())) != self.modalities:
                raise ValueError(
                    "Checkpoint modality order does not match the current configuration."
                )
            if checkpoint_metadata.get("schema_version", 1) >= 5:
                raw_checkpoint_targets = checkpoint_metadata.get(
                    "lora_adapter_target_modules"
                )
                if not isinstance(raw_checkpoint_targets, Mapping):
                    raise ValueError(
                        "Schema-5+ checkpoint metadata requires a LoRA adapter "
                        "target mapping."
                    )
                checkpoint_targets = {
                    name: tuple(targets)
                    for name, targets in raw_checkpoint_targets.items()
                }
                if checkpoint_targets != (self.lora_adapter_target_modules or {}):
                    raise ValueError(
                        "Checkpoint LoRA adapter target mapping does not match the "
                        "current configuration."
                    )
                checkpoint_task_contract = checkpoint_metadata.get(
                    "task_representation_contract"
                )
                if (
                    checkpoint_task_contract is not None
                    and not isinstance(checkpoint_task_contract, list)
                ):
                    raise ValueError(
                        "Checkpoint task representation contract must be a list or null."
                    )
                self.checkpoint_task_representation_contract = checkpoint_task_contract
                current_task_contract = task_representation_contract(
                    self.training_task_definitions
                )
                if (
                    current_task_contract is not None
                    and not task_contracts_match(
                        checkpoint_task_contract,
                        current_task_contract,
                        allow_text_override=self.allow_task_text_override,
                    )
                ):
                    raise ValueError(
                        "Checkpoint task representation contract does not match the "
                        "current training catalog."
                    )

        for mode in self.training_tasks or []:
            validate_wan22_task_mode(
                self.pipe.wan22_model_type,
                self.modalities,
                mode,
            )
        self.pipe.skeleton_action_decoder_modalities = set(self.skeleton_action_decoder_modalities)
        self.pipe.first_frame_condition_latent_frames = int(first_frame_condition_latent_frames)
        if self.skeleton_action_decoder_modalities:
            if skeleton_action_decoder_checkpoint is None:
                raise ValueError(
                    "skeleton_action_decoder_modalities is set, but skeleton_action_decoder_checkpoint is None."
                )
            skeleton_action_decoder_params = skeleton_action_decoder_params or {}
            self.pipe.skeleton_action_decoder = WanSkeletonLatentActionDecoder(**skeleton_action_decoder_params)
            state_dict = load_file(skeleton_action_decoder_checkpoint, device="cpu")
            missing_keys, unexpected_keys = self.pipe.skeleton_action_decoder.load_state_dict(state_dict, strict=False)
            missing_keys = [key for key in missing_keys if not key.startswith("wan_vae.")]
            if missing_keys or unexpected_keys:
                raise ValueError(
                    "Skeleton action decoder checkpoint is incompatible with the current "
                    f"action+camera architecture. Missing: {missing_keys}; "
                    f"unexpected: {unexpected_keys}."
                )
            self.pipe.skeleton_action_decoder.to(device)
            self.pipe.skeleton_action_decoder.eval()
            for param in self.pipe.skeleton_action_decoder.parameters():
                param.requires_grad = False
            print(
                f"[SkeletonActionDecoder] Loaded {skeleton_action_decoder_checkpoint} "
                f"for modalities: {sorted(self.skeleton_action_decoder_modalities)}"
            )

        if self.lora_adapter_target_modules is not None and lora_modalities is not None:
            raise ValueError(
                "Set either lora_modalities or lora_adapter_target_modules, not both."
            )
        if (
            self.lora_adapter_target_modules is None
            and lora_modalities is None
            and self.use_generic_modalities
        ):
            lora_modalities = list(self.modalities)
        if isinstance(lora_modalities, str):
            try:
                lora_modalities = json.loads(lora_modalities)
            except json.JSONDecodeError:
                lora_modalities = [item.strip() for item in lora_modalities.split(",") if item.strip()]
        self.lora_modalities = set(
            self.lora_adapter_target_modules or lora_modalities or []
        )
        missing_condition_adapters = self.condition_adapter_modalities - self.lora_modalities
        if missing_condition_adapters:
            raise ValueError(
                "condition_adapter_modalities must be included in lora_modalities. "
                f"Missing: {sorted(missing_condition_adapters)}"
            )

        referenced_adapters = {
            adapter_name
            for mode in self.training_tasks or []
            for adapter_name in mode["adapter_names"]
            if adapter_name is not None
        }
        missing_task_adapters = referenced_adapters - self.lora_modalities
        if missing_task_adapters:
            raise ValueError(
                "Training tasks reference LoRA adapters that are not configured: "
                f"{sorted(missing_task_adapters)}"
            )

        if self.lora_adapter_target_modules is not None:
            lora_configs = [
                {
                    "target_modules": ",".join(targets),
                    "lora_rank": lora_rank,
                    "adapter_name": adapter_name,
                }
                for adapter_name, targets in self.lora_adapter_target_modules.items()
            ]
            self.pipe.dit = self.add_multiple_loras_to_model(
                model=getattr(self.pipe, lora_base_model),
                lora_configs=lora_configs,
            )
            activate_lora_adapter_set(
                self.pipe.dit,
                self.lora_adapter_target_modules,
            )
        elif lora_modalities is not None:
            lora_configs = []
            for modality in lora_modalities:
                lora_configs.append({
                    "target_modules": lora_target_modules,
                    "lora_rank": lora_rank,
                    "adapter_name": modality
                })
            self.pipe.dit = self.add_multiple_loras_to_model(
                model = getattr(self.pipe, lora_base_model),
                lora_configs = lora_configs
                )


        if lora_modalities is None and self.lora_adapter_target_modules is None:
            if lora_base_model is not None:
                model = self.add_lora_to_model(
                    getattr(self.pipe, lora_base_model), 
                    target_modules=lora_target_modules.split(","),
                    lora_rank=lora_rank
                )
                setattr(self.pipe, lora_base_model, model)
                print(f"[LoRA] has been added to: {lora_base_model}")

        if self.pipe.wan22_expert_router is not None:
            self.pipe.wan22_expert_router.bind_model(self.pipe.dit)
        

        if lora_base_model is not None:
            hit_names = []
            configured_targets = {
                target
                for targets in (self.lora_adapter_target_modules or {}).values()
                for target in targets
            } or set(lora_target_modules.split(","))
            for name, module in self.pipe.dit.named_modules():
                if any(x in name for x in configured_targets):
                    has_lora = any(subname.lower().startswith("lora") for subname, _ in module.named_modules())
                    has_lora_param = any("lora" in pname.lower() for pname, _ in module.named_parameters(recurse=True))
                    if has_lora or has_lora_param:
                        hit_names.append(name)

        if resume_from_checkpoint is not None:
            state_dict = load_file(resume_from_checkpoint) 
            prefix = "dit."
            state_dict = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}
            try:
                missing_keys, unexpected_keys = self.pipe.dit.load_state_dict(state_dict, strict=False)
            except Exception as exc:
                raise ValueError(
                    f"Failed to load checkpoint {resume_from_checkpoint}: {exc}"
                ) from exc
            if unexpected_keys:
                raise ValueError(
                    "Checkpoint contains unexpected model keys: "
                    f"{list(unexpected_keys)[:10]}"
                )
            if missing_keys:
                print(f"⚠️ missing keys: {len(missing_keys)} ")
                for key in list(missing_keys)[:5]:
                    print(f"  - {key}")

        self.pipe.units = [ 
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_PromptEmbedder(),
        ]

        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.pipe.freeze_except([] if trainable_models is None else trainable_models.split(","))

        if lora_base_model is not None:
            lora_trainable_params = 0
            processed_lora_modules = set()  
            for name, param in self.pipe.dit.named_parameters():
                if "lora" in name.lower(): 
                    param.requires_grad = True
                    lora_trainable_params += param.numel()
                    module_name = name.rsplit('.', 2)[0] 
                    if module_name not in processed_lora_modules:
                        processed_lora_modules.add(module_name)
                        print(f"Trainable LoRA: {module_name} ({param.numel() /1024/1024:.2f} MB)")
            
            print(f"LoRA trainable params: {lora_trainable_params /1024/1024:.2f} MB")

        trainable_params = 0
        unexpected_wan22_trainable = []
        for name, p in self.pipe.dit.named_parameters():
            if p.requires_grad:
                trainable_params += p.numel()
                print(f"Trainable: {name} ({p.numel() /1024/1024:.2f} MB)")
                if self.pipe.wan22_model_type is not None and "lora" not in name.lower():
                    unexpected_wan22_trainable.append(name)
        if unexpected_wan22_trainable:
            raise RuntimeError(
                "Wan2.2 base prior is not frozen; unexpected trainable parameters: "
                f"{unexpected_wan22_trainable[:10]}"
            )
        if self.pipe.wan22_model_type is not None and trainable_params == 0:
            raise RuntimeError("Wan2.2 migration has no trainable LoRA parameters.")
        print(f"Total Trainable: {trainable_params /1024/1024:.2f} MB")
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []

    def set_training_step_context(self, optimizer_step: int | None) -> None:
        if optimizer_step is not None and (
            not isinstance(optimizer_step, int)
            or isinstance(optimizer_step, bool)
            or optimizer_step < 0
        ):
            raise ValueError(
                f"optimizer_step must be a non-negative integer or None, got {optimizer_step!r}."
            )
        self._training_optimizer_step = optimizer_step

    def _rank_balanced_mode_index(self, modes) -> int:
        if self._training_optimizer_step is None:
            raise RuntimeError(
                "rank_balanced task sampling requires the Trainer to provide "
                "the current optimizer step."
            )
        sequence_parallel_context = getattr(
            self.pipe,
            "sequence_parallel_context",
            None,
        )
        if (
            sequence_parallel_context is not None
            and sequence_parallel_context.enabled
        ):
            raise RuntimeError(
                "rank_balanced task sampling currently supports independent data-"
                "parallel replicas only; sequence-parallel ranks must share a task."
            )
        import torch.distributed as dist

        replica_rank = (
            dist.get_rank()
            if dist.is_available() and dist.is_initialized()
            else 0
        )
        return rank_balanced_task_index(
            self._training_optimizer_step,
            replica_rank,
            len(modes),
        )

    def training_mode(self) -> dict | str:
        import torch.distributed as dist
        if self.use_generic_modalities:
            modes = self.training_tasks or self._generic_training_modes()
            weights = torch.tensor(
                [float(mode.get("sampling_weight", 1.0)) for mode in modes],
                dtype=torch.float32,
            )
            if self.training and self.task_sampling_strategy == "rank_balanced":
                mode_idx = self._rank_balanced_mode_index(modes)
            elif dist.is_available() and dist.is_initialized():
                if dist.get_rank() == 0:
                    mode_idx = torch.multinomial(weights, 1).item()
                else:
                    mode_idx = 0
                device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
                mode_tensor = torch.tensor([mode_idx], dtype=torch.long, device=device)
                dist.broadcast(mode_tensor, src=0)
                mode_idx = mode_tensor.item()
            else:
                mode_idx = torch.multinomial(weights, 1).item()
            self._last_training_task_index = int(mode_idx)
            return modes[mode_idx]
        modes = [
                "t2RAIN", "R2AIN", "A2RIN", "I2RAN", "N2RAI", 
                "RA2IN", "RI2AN", "RN2AI", "AI2RN", "AN2RI",
                "IN2RA", "AIN2R", "RIN2A", "RAN2I", "RAI2N"
                ]
        if dist.is_available() and dist.is_initialized():
            if dist.get_rank() == 0:
                flag = torch.rand(1).item()
                mode_idx = int(flag * 15)
            else:
                mode_idx = 0

            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

            mode_tensor = torch.tensor([mode_idx], dtype=torch.long, device=device)
            dist.broadcast(mode_tensor, src=0)
            mode_idx = mode_tensor.item()

            return modes[mode_idx]  # type: ignore[index]

        else:
            flag = torch.rand(1).item()
            mode_idx = int(flag * 15)
            return modes[mode_idx]  # type: ignore[index]

    def enable_sequence_parallel(self, sequence_parallel_size: int):
        from ..distributed.sequence_parallel import get_sequence_parallel_context

        context = get_sequence_parallel_context(
            sequence_parallel_size,
            num_heads=self.pipe.dit.num_heads,
        )
        self.pipe.sequence_parallel_context = context if context.active else None
        return context

    def disable_sequence_parallel(self):
        self.pipe.sequence_parallel_context = None


    def _generic_training_modes(self):
        n = len(self.modalities)
        modes = []
        for mask in range(0, 2 ** n - 1):
            condition_indices = [idx for idx in range(n) if mask & (1 << idx)]
            target_indices = [idx for idx in range(n) if idx not in condition_indices]
            adapter_names = self._generic_adapter_names(condition_indices)
            if condition_indices:
                name = "+".join(self.modalities[idx] for idx in condition_indices)
            else:
                name = "text"
            name = f"{name}2" + "+".join(self.modalities[idx] for idx in target_indices)
            modes.append({
                "name": name,
                "condition_indices": condition_indices,
                "target_indices": target_indices,
                "adapter_names": adapter_names,
            })
        return modes


    def _normalize_training_tasks(self, training_tasks):
        if training_tasks is None:
            return None
        if isinstance(training_tasks, str):
            training_tasks = json.loads(training_tasks)
        return validate_task_catalog(training_tasks, modalities=self.modalities)


    def _parse_training_tasks(self, training_tasks):
        if training_tasks is None:
            return None
        return [self._task_config_to_mode(task) for task in training_tasks]


    def resolve_training_task(self, name: str) -> dict:
        if self.training_task_definitions is None:
            raise ValueError("No training task catalog is configured on this model.")
        return resolve_task(self.training_task_definitions, name)


    def _task_config_to_mode(self, raw_task):
        normalized_task = validate_task_catalog(
            [raw_task], modalities=self.modalities
        )[0]
        if self.checkpoint_task_representation_contract is not None:
            expected = next(
                (
                    task
                    for task in self.checkpoint_task_representation_contract
                    if task.get("name") == normalized_task["name"]
                ),
                None,
            )
            actual = task_representation_contract([normalized_task])[0]
            if expected is None or not task_contracts_match(
                [expected],
                [actual],
                allow_text_override=self.allow_task_text_override,
            ):
                raise ValueError(
                    f"Task {normalized_task['name']!r} does not match the checkpoint's "
                    "representation contract."
                )
        mode = compile_task(
            normalized_task,
            modalities=self.modalities,
            condition_adapter_modalities=self.condition_adapter_modalities,
        )
        validate_wan22_task_mode(
            self.wan22_model_type,
            self.modalities,
            mode,
        )
        return mode


    def _mode_source_names(self, mode):
        video_sources = mode.get("video_sources", {})
        return [video_sources.get(modality, modality) for modality in self.modalities]


    def _mode_input_videos(self, data, mode):
        source_names = self._mode_source_names(mode)
        missing = [name for name in source_names if name not in data]
        if missing:
            raise KeyError(
                f"Task {mode.get('name', '<unknown>')!r} requires missing video "
                f"sources: {sorted(set(missing))}."
            )
        return [data[name] for name in source_names], source_names


    def _generic_adapter_names(self, condition_indices):
        condition_indices = set(condition_indices)
        adapter_names = []
        for idx, modality in enumerate(self.modalities):
            if idx not in condition_indices:
                adapter_names.append(modality)
            elif modality in self.condition_adapter_modalities:
                adapter_names.append(modality)
            else:
                adapter_names.append(None)
        return adapter_names


    def forward_preprocess(self, data):
        if self.use_generic_modalities:
            return self._forward_preprocess_generic(data)

        # CFG-sensitive parameters

        inputs_nega = {}
        
        # CFG-unsensitive parameters
        inputs_shared = {
            "height": data["height"],
            "width": data["width"],
            "num_frames": data["num_frames"],
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "clip_feature": None,
            "y": None,
            "training_mode": self.training_mode(),
            "modality_names": ("rgb", "albedo", "irradiance", "normal"),
        }
        if inputs_shared["training_mode"] in ["t2RAIN", "A2RIN", "I2RAN", "N2RAI", "AI2RN", "AN2RI", "IN2RA"]: 
            prompt_list = [
                data["prompt"][0],
                data["prompt"][0],
                data["prompt"][0],
                data["prompt"][0]
            ]
            inputs_posi = {"prompt": prompt_list}
        else:
            prompt_list = [
                "",
                "",
                "",
                ""
            ]
            inputs_posi = {"prompt": prompt_list}
        input_videos = torch.cat((data["rgb"], data["albedo"], data["irradiance"], data["normal"]), dim=0) # 4b c t h w
        inputs_shared["input_videos"] = [input_videos]
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "control_video" and "control_video" not in data and "rgb" in data:
                inputs_shared[extra_input] = torch.cat((data["rgb"], data["rgb"], data["rgb"], data["rgb"]), dim=0) # 4b c t h w
            else:
                inputs_shared[extra_input] = data[extra_input]
        
        if self.pipe.units is not None:
            for unit in self.pipe.units:
                inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega) # type: ignore
        return {**inputs_shared, **inputs_posi}

    def _forward_preprocess_generic(self, data):
        inputs_nega = {}
        training_mode = self.training_mode()
        input_videos, source_names = self._mode_input_videos(data, training_mode)
        prompt = data["prompt"][0]
        use_text = bool(training_mode.get("use_text", not training_mode["condition_indices"]))
        text_dropout_probability = self.task_text_dropout.get(
            training_mode["name"], 0.0
        )
        if (
            self.training
            and use_text
            and text_dropout_probability > 0.0
            and torch.rand(()).item()
            < text_dropout_probability
        ):
            use_text = False
        prompt_list = [prompt if use_text else "" for _ in self.modalities]
        inputs_posi = {"prompt": prompt_list}

        inputs_shared = {
            "height": data["height"],
            "width": data["width"],
            "num_frames": data["num_frames"],
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "clip_feature": None,
            "y": None,
            "training_mode": training_mode,
            "num_modalities": len(self.modalities),
            "input_videos": input_videos,
            "modality_names": source_names,
        }
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        if (
            self.posegrid_geometry_loss_weight > 1.0
            and "posegrid_geometry_masks" in data
        ):
            inputs_shared["posegrid_geometry_masks"] = data[
                "posegrid_geometry_masks"
            ]
        return {**inputs_shared, **inputs_posi}

    @torch.no_grad()
    def generate_preview(
        self,
        data,
        output_dir: str,
        num_inference_steps: int = 50,
        condition_modalities: Optional[list[str]] = None,
        task: Optional[dict] = None,
        fps: int = 15,
        show_progress: bool = True,
        seed: Optional[int] = None,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        cfg_scale: float = 5.0,
        denoising_strength: float = 1.0,
        sigma_shift: float = 5.0,
        tiled: bool = True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        return_videos: bool = False,
        inference_solver: str = "euler",
        save_latents: bool = False,
    ):
        if not self.use_generic_modalities:
            print("[Preview] Skipped: preview is implemented for generic modalities.")
            return [] if return_videos else None

        sequence_parallel_context = getattr(self.pipe, "sequence_parallel_context", None)
        sequence_parallel_enabled = (
            sequence_parallel_context is not None
            and sequence_parallel_context.enabled
        )
        is_output_rank = (
            not sequence_parallel_enabled
            or sequence_parallel_context.is_root
        )
        if is_output_rank:
            os.makedirs(output_dir, exist_ok=True)
        if sequence_parallel_enabled:
            sequence_parallel_context.barrier()
        preview_videos = []
        generated_target_videos = {}
        decoded_skeletons = {}
        if task is not None:
            mode = self._task_config_to_mode(task)
            condition_indices = mode["condition_indices"]
            target_indices = mode["target_indices"]
            condition_modalities = [self.modalities[idx] for idx in condition_indices]
        else:
            if condition_modalities is None:
                condition_modalities = [self.modalities[0]]
            condition_indices = [self.modalities.index(name) for name in condition_modalities]
            target_indices = [idx for idx in range(len(self.modalities)) if idx not in condition_indices]
            condition_name = "+".join(condition_modalities) if condition_modalities else "text"
            mode = {
                "name": condition_name + "2" + "+".join(self.modalities[idx] for idx in target_indices),
                "condition_indices": condition_indices,
                "target_indices": target_indices,
                "first_frame_mask_indices": [],
                "adapter_names": self._generic_adapter_names(condition_indices),
                "use_text": not condition_indices,
            }
        if not target_indices:
            print("[Preview] Skipped: at least one target modality is required.")
            return [] if return_videos else None
        if self.pipe.is_wan22_i2v:
            covered_rows = set(condition_indices) | set(mode.get("first_frame_mask_indices", []))
            expected_rows = set(range(len(self.modalities)))
            if covered_rows != expected_rows:
                missing = [self.modalities[idx] for idx in sorted(expected_rows - covered_rows)]
                raise ValueError(
                    f"Wan2.2 I2V task {mode['name']!r} has no declared first image for {missing}; "
                    "pure text2all is unsupported."
                )

        source_names = self._mode_source_names(mode)

        height = data["height"][0].item() if isinstance(data["height"], torch.Tensor) else data["height"]
        width = data["width"][0].item() if isinstance(data["width"], torch.Tensor) else data["width"]
        num_frames = data["num_frames"][0].item() if isinstance(data["num_frames"], torch.Tensor) else data["num_frames"]
        length = (num_frames - 1) // 4 + 1
        latents = self.pipe.generate_noise(
            (len(self.modalities), 16, length, height // 8, width // 8),
            rand_device=self.pipe.device,
            seed=seed,
        )
        if sequence_parallel_enabled:
            latents = sequence_parallel_context.broadcast_tensor(latents)

        fixed_timestep = self.pipe.scheduler.timesteps[torch.tensor([999])].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        cond_latents = None
        if condition_indices:
            condition_inputs = [
                data[source_names[idx]].to(device=self.pipe.device)
                for idx in condition_indices
            ]
            condition_latents = self.pipe.encode_multimodal_inputs(
                input_videos=condition_inputs,
                modality_names=[source_names[idx] for idx in condition_indices],
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            if sequence_parallel_enabled:
                condition_latents = sequence_parallel_context.broadcast_tensor(condition_latents)
            cond_noise = latents[condition_indices]
            cond_latents, _ = self.pipe.scheduler.add_noise(condition_latents, cond_noise, fixed_timestep)
            latents[condition_indices] = cond_latents

        all_input_videos = [
            data[source_name].to(device=self.pipe.device)
            for source_name in source_names
        ]
        native_i2v_y = None
        latent_condition_values = None
        latent_condition_mask = None
        if self.pipe.is_wan22_i2v:
            native_i2v_y = self.pipe.encode_wan22_i2v_conditions(
                input_videos=all_input_videos,
                modality_names=source_names,
                reference_latents=latents,
                num_frames=num_frames,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            if sequence_parallel_enabled:
                native_i2v_y = sequence_parallel_context.broadcast_tensor(native_i2v_y)
        else:
            first_frame_conditions = self.pipe.encode_first_frame_conditions(
                input_videos=all_input_videos,
                modality_names=source_names,
                first_frame_mask_indices=mode.get("first_frame_mask_indices", []),
                reference_latents=latents,
                num_frames=num_frames,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            latent_condition_values = first_frame_conditions.get("latent_condition_values")
            latent_condition_mask = first_frame_conditions.get("latent_condition_mask")
            if sequence_parallel_enabled:
                if latent_condition_values is not None:
                    latent_condition_values = sequence_parallel_context.broadcast_tensor(
                        latent_condition_values
                    )
                if latent_condition_mask is not None:
                    latent_condition_mask = sequence_parallel_context.broadcast_tensor(
                        latent_condition_mask
                    )
            if latent_condition_values is not None and latent_condition_mask is not None:
                latents = (
                    latents * (1.0 - latent_condition_mask)
                    + latent_condition_values * latent_condition_mask
                )

        if inference_solver == "unipc":
            if denoising_strength != 1.0:
                raise ValueError("Wan2.2 official UniPC preview currently requires denoising_strength=1.0.")
            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.pipe.scheduler.num_train_timesteps,
                shift=1.0,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps(
                num_inference_steps,
                device=self.pipe.device,
                shift=sigma_shift,
            )
        elif inference_solver == "euler":
            scheduler = copy.deepcopy(self.pipe.scheduler)
            scheduler.set_timesteps(
                num_inference_steps,
                denoising_strength=denoising_strength,
                shift=sigma_shift,
            )
        else:
            raise ValueError(f"Unknown inference_solver={inference_solver!r}; use 'unipc' or 'euler'.")
        prompt = data["prompt"][0]
        if prompt == "" or not mode.get("use_text", not condition_indices):
            cfg_scale = 1.0
        if isinstance(cfg_scale, (list, tuple)):
            if len(cfg_scale) != 2:
                raise ValueError("Wan2.2 expert CFG must be [low_noise, high_noise].")
            cfg_pair = (float(cfg_scale[0]), float(cfg_scale[1]))
            use_cfg = any(value != 1.0 for value in cfg_pair)
        else:
            cfg_pair = None
            use_cfg = float(cfg_scale) != 1.0
        prompt_list = ["" for _ in self.modalities]
        inputs_posi = {
            "prompt": prompt_list,
            "positive": True,
        }
        if mode.get("use_text", not condition_indices):
            inputs_posi["prompt"] = [prompt for _ in self.modalities]
        prompt_outputs = WanVideoUnit_PromptEmbedder().process(self.pipe, **inputs_posi)
        context = prompt_outputs["context"]
        if sequence_parallel_enabled:
            context = sequence_parallel_context.broadcast_tensor(context)
        negative_context = None
        if use_cfg:
            inputs_nega = {
                "prompt": [negative_prompt for _ in self.modalities],
                "positive": False,
            }
            negative_context = WanVideoUnit_PromptEmbedder().process(self.pipe, **inputs_nega)["context"]
            if sequence_parallel_enabled:
                negative_context = sequence_parallel_context.broadcast_tensor(negative_context)

        self.pipe.load_models_to_device(self.pipe.in_iteration_models)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        timesteps = tqdm(
            scheduler.timesteps,
            desc=f"Preview {mode['name']}",
            leave=False,
            disable=not show_progress or not is_output_rank,
        )
        for scheduler_timestep in timesteps:
            timestep = scheduler_timestep.to(
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device
            ).view(1)
            selected_expert = self.pipe.activate_wan22_expert(scheduler_timestep)
            effective_cfg_scale = (
                cfg_pair[1 if selected_expert == "high_noise" else 0]
                if cfg_pair is not None
                else float(cfg_scale)
            )
            timestep_list = [
                fixed_timestep if idx in condition_indices else timestep
                for idx in range(len(self.modalities))
            ]
            noise_pred = self.pipe.model_fn(
                **models,
                latents=latents,
                timestep=timestep_list,
                context=context,
                y=native_i2v_y,
                training_mode=mode,
                sequence_parallel_context=sequence_parallel_context,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
            )
            if effective_cfg_scale != 1.0:
                noise_pred_nega = self.pipe.model_fn(
                    **models,
                    latents=latents,
                    timestep=timestep_list,
                    context=negative_context,
                    y=native_i2v_y,
                    training_mode=mode,
                    sequence_parallel_context=sequence_parallel_context,
                    use_gradient_checkpointing=False,
                    use_gradient_checkpointing_offload=False,
                )
                noise_pred = noise_pred_nega + effective_cfg_scale * (noise_pred - noise_pred_nega)
            if is_output_rank:
                step_output = scheduler.step(noise_pred, scheduler_timestep, latents)
                stepped = step_output.prev_sample if hasattr(step_output, "prev_sample") else step_output
                latents[target_indices] = stepped[target_indices]
                if latent_condition_values is not None and latent_condition_mask is not None:
                    latents = (
                        latents * (1.0 - latent_condition_mask)
                        + latent_condition_values * latent_condition_mask
                    )
                if condition_indices:
                    latents[condition_indices] = cond_latents
            if sequence_parallel_enabled:
                latents = sequence_parallel_context.broadcast_tensor(latents)

        if sequence_parallel_enabled:
            sequence_parallel_context.barrier()
            if not is_output_rank:
                return [] if return_videos else None
        if save_latents:
            torch.save(
                latents.detach().cpu(),
                os.path.join(output_dir, f"{mode['name']}_latents.pt"),
            )
        self.pipe.load_models_to_device(["vae"])
        for idx, modality in enumerate(self.modalities):
            source_name = source_names[idx]
            if idx in target_indices:
                decoded = self.pipe.vae.decode(
                    latents[[idx]],
                    device=self.pipe.device,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                )
                video = self.pipe.vae_output_to_video(decoded, pattern="B C T H W")
                self._save_preview_video(video, os.path.join(output_dir, f"{mode['name']}_{source_name}.mp4"), fps=fps)
                if modality == "rgb":
                    generated_target_videos[modality] = video.detach().cpu()
                if return_videos:
                    preview_videos.append({
                        "tag": f"preview/{mode['name']}/{source_name}_gen",
                        "video": video.detach().cpu(),
                    })
                if source_name in getattr(self.pipe, "skeleton_action_decoder_modalities", set()):
                    if self.pipe.skeleton_action_decoder is None:
                        raise ValueError(
                            f"Video source '{source_name}' requires skeleton_action_decoder, but it is not loaded."
                        )
                    action_dtype = next(self.pipe.skeleton_action_decoder.parameters()).dtype
                    decoded_action, decoded_camera_pose = (
                        self.pipe.skeleton_action_decoder.decode_with_camera(
                            latents[[idx]].to(dtype=action_dtype),
                            num_frames=num_frames,
                        )
                    )
                    decoded_action = decoded_action[0].detach().cpu()
                    decoded_camera_pose = decoded_camera_pose[0].detach().cpu()
                    gt_key = getattr(self, "skeleton_action_decoder_gt_key", "action")
                    has_gt_action = gt_key in data
                    if has_gt_action:
                        gt_action = data[gt_key][0].detach().cpu()
                        gt_action_mask = data.get(f"{gt_key}_mask")
                        if gt_action_mask is None and gt_key == "action":
                            gt_action_mask = data.get("action_mask")
                        if gt_action_mask is not None:
                            gt_action_mask = gt_action_mask[0].detach().cpu()
                    else:
                        gt_action = decoded_action
                        gt_action_mask = None
                    decoded_skeletons[source_name] = (
                        decoded_action,
                        decoded_camera_pose,
                        gt_action_mask,
                    )
                    torch.save(
                        decoded_action,
                        os.path.join(output_dir, f"{mode['name']}_{source_name}_decoded_action.pt"),
                    )
                    torch.save(
                        decoded_camera_pose,
                        os.path.join(
                            output_dir,
                            f"{mode['name']}_{source_name}_decoded_camera_pose.pt",
                        ),
                    )
                    camera_key = getattr(
                        self.pipe.skeleton_action_decoder,
                        "camera_key",
                        "camera_pose",
                    )
                    gt_camera_pose = None
                    gt_camera_pose_mask = None
                    if camera_key in data:
                        gt_camera_pose = data[camera_key][0].detach().cpu()
                        gt_camera_pose_mask = data.get(f"{camera_key}_mask")
                        if gt_camera_pose_mask is not None:
                            gt_camera_pose_mask = gt_camera_pose_mask[0].detach().cpu()
                        torch.save(
                            gt_camera_pose,
                            os.path.join(
                                output_dir,
                                f"{mode['name']}_{source_name}_gt_camera_pose.pt",
                            ),
                        )
                    if has_gt_action:
                        self._save_action_preview_video(
                            gt_action,
                            decoded_action,
                            os.path.join(output_dir, f"{mode['name']}_{source_name}_decoded_action.mp4"),
                            fps=fps,
                            action_mask=gt_action_mask,
                            gt_camera_pose=gt_camera_pose,
                            pred_camera_pose=(
                                decoded_camera_pose if gt_camera_pose is not None else None
                            ),
                            camera_mask=gt_camera_pose_mask,
                        )
                    if return_videos and has_gt_action:
                        preview_videos.append({
                            "tag": f"preview/{mode['name']}/{source_name}_decoded_action",
                            "video": self._action_preview_tensor(
                                gt_action,
                                decoded_action,
                                action_mask=gt_action_mask,
                                gt_camera_pose=gt_camera_pose,
                                pred_camera_pose=(
                                    decoded_camera_pose
                                    if gt_camera_pose is not None
                                    else None
                                ),
                                camera_mask=gt_camera_pose_mask,
                            ),
                        })

            reference_sources = data.get("reference_video_sources")
            has_reference = (
                reference_sources is None or source_name in reference_sources
            )
            if has_reference:
                gt = data[source_name][0].detach().cpu()
                self._save_preview_video(gt, os.path.join(output_dir, f"gt_{source_name}.mp4"), fps=fps)
                if return_videos:
                    preview_videos.append({
                        "tag": f"preview/{mode['name']}/{source_name}_gt",
                        "video": gt,
                    })

        task_name = mode["name"]
        gt_action = data.get("action")
        gt_camera_pose = data.get("camera_pose")
        camera_intrinsic = data.get("camera_intrinsic")
        if torch.is_tensor(gt_action) and gt_action.ndim == 4:
            gt_action = gt_action[0].detach().cpu()
        if torch.is_tensor(gt_camera_pose) and gt_camera_pose.ndim == 3:
            gt_camera_pose = gt_camera_pose[0].detach().cpu()
        if (
            torch.is_tensor(camera_intrinsic)
            and camera_intrinsic.ndim in (3, 4)
            and camera_intrinsic.shape[0] == 1
        ):
            camera_intrinsic = camera_intrinsic[0]
        gt_action_mask = data.get("action_mask")
        if torch.is_tensor(gt_action_mask) and gt_action_mask.ndim == 3:
            gt_action_mask = gt_action_mask[0].detach().cpu()

        overlay_video = None
        overlay_filename = None
        overlay_tag = None
        if (
            task_name.startswith("idm")
            and "posegrid" in decoded_skeletons
            and camera_intrinsic is not None
            and "rgb" in data
        ):
            decoded_action, decoded_camera_pose, decoded_action_mask = (
                decoded_skeletons["posegrid"]
            )
            overlay_action, overlay_camera_pose = decoded_action, decoded_camera_pose
            if gt_camera_pose is not None:
                overlay_action, _ = align_prediction_to_reference_camera(
                    decoded_action, decoded_camera_pose, gt_camera_pose
                )
                overlay_camera_pose = gt_camera_pose
            overlay_video = render_hand_camera_overlay(
                data["rgb"][0].detach().cpu(),
                overlay_action,
                overlay_camera_pose,
                camera_intrinsic,
                action_mask=decoded_action_mask,
            )
            overlay_filename = f"{task_name}_rgb_decoded_hand_overlay.mp4"
            overlay_tag = f"preview/{task_name}/rgb_decoded_hand_overlay"
        elif (
            task_name == "wm"
            and "rgb" in generated_target_videos
            and gt_action is not None
            and gt_camera_pose is not None
            and camera_intrinsic is not None
        ):
            overlay_video = render_hand_camera_overlay(
                generated_target_videos["rgb"],
                gt_action,
                gt_camera_pose,
                camera_intrinsic,
                action_mask=gt_action_mask,
            )
            overlay_filename = "wm_rgb_gt_hand_overlay.mp4"
            overlay_tag = "preview/wm/rgb_gt_hand_overlay"
        elif (
            task_name.startswith("wam")
            and "rgb" in generated_target_videos
            and "posegrid" in decoded_skeletons
            and camera_intrinsic is not None
        ):
            decoded_action, decoded_camera_pose, decoded_action_mask = (
                decoded_skeletons["posegrid"]
            )
            if gt_camera_pose is not None:
                overlay_action, overlay_camera_pose = align_prediction_to_reference_camera(
                    decoded_action,
                    decoded_camera_pose,
                    gt_camera_pose,
                )
            else:
                overlay_action = decoded_action
                overlay_camera_pose = decoded_camera_pose
            overlay_video = render_hand_camera_overlay(
                generated_target_videos["rgb"],
                overlay_action,
                overlay_camera_pose,
                camera_intrinsic,
                action_mask=decoded_action_mask,
            )
            overlay_filename = f"{task_name}_rgb_decoded_hand_overlay.mp4"
            overlay_tag = f"preview/{task_name}/rgb_decoded_hand_overlay"

        if overlay_video is not None:
            self._save_preview_video(
                overlay_video,
                os.path.join(output_dir, overlay_filename),
                fps=fps,
            )
            if return_videos:
                preview_videos.append({"tag": overlay_tag, "video": overlay_video})

        return preview_videos if return_videos else None

    @torch.no_grad()
    def generate_all_previews(
        self,
        data,
        output_dir: str,
        num_inference_steps: int = 50,
        fps: int = 15,
        show_progress: bool = True,
        seed: Optional[int] = None,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        cfg_scale: float = 5.0,
        denoising_strength: float = 1.0,
        sigma_shift: float = 5.0,
        tiled: bool = True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        return_videos: bool = False,
        inference_solver: str = "euler",
        save_latents: bool = False,
    ):
        if not self.use_generic_modalities:
            print("[Preview] Skipped: preview is implemented for generic modalities.")
            return [] if return_videos else None

        n = len(self.modalities)
        preview_videos = []
        if self.training_tasks:
            for mode in self.training_tasks:
                combo_dir = os.path.join(output_dir, mode["name"])
                task = self.resolve_training_task(mode["name"])
                records = self.generate_preview(
                    data,
                    output_dir=combo_dir,
                    num_inference_steps=num_inference_steps,
                    task=task,
                    fps=fps,
                    show_progress=show_progress,
                    seed=seed,
                    negative_prompt=negative_prompt,
                    cfg_scale=cfg_scale,
                    denoising_strength=denoising_strength,
                    sigma_shift=sigma_shift,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                    return_videos=return_videos,
                    inference_solver=inference_solver,
                    save_latents=save_latents,
                )
                if return_videos and records:
                    preview_videos.extend(records)
            return preview_videos if return_videos else None

        for mask in range(0, 2 ** n - 1):
            condition_modalities = [
                self.modalities[idx]
                for idx in range(n)
                if mask & (1 << idx)
            ]
            combo_dir = os.path.join(output_dir, "+".join(condition_modalities) if condition_modalities else "text")
            records = self.generate_preview(
                data,
                output_dir=combo_dir,
                num_inference_steps=num_inference_steps,
                condition_modalities=condition_modalities,
                fps=fps,
                show_progress=show_progress,
                seed=seed,
                negative_prompt=negative_prompt,
                cfg_scale=cfg_scale,
                denoising_strength=denoising_strength,
                sigma_shift=sigma_shift,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
                return_videos=return_videos,
                inference_solver=inference_solver,
                save_latents=save_latents,
            )
            if return_videos and records:
                preview_videos.extend(records)

        return preview_videos if return_videos else None

    def _save_preview_video(self, tensor: torch.Tensor, file_path: str, fps: int = 15):
        tensor = (tensor.detach().cpu().float() * 0.5 + 0.5).clamp(0, 1)
        video_tensor = (tensor.permute(1, 2, 3, 0) * 255).to(torch.uint8)
        write_video(file_path, video_tensor, fps=fps, video_codec="h264")

    def _render_action_preview(
        self,
        gt: torch.Tensor,
        pred: torch.Tensor,
        canvas_size: int = 384,
        action_mask: torch.Tensor | None = None,
        *,
        gt_camera_pose: torch.Tensor | None = None,
        pred_camera_pose: torch.Tensor | None = None,
        camera_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return render_legacy_canonical_action_preview(
            gt,
            pred,
            action_mask,
            gt_camera_pose=gt_camera_pose,
            pred_camera_pose=pred_camera_pose,
            camera_mask=camera_mask,
            canvas_size=canvas_size,
            view_extent=1.5,
        )

    def _save_action_preview_video(
        self,
        gt: torch.Tensor,
        pred: torch.Tensor,
        file_path: str,
        fps: int = 15,
        action_mask: torch.Tensor | None = None,
        *,
        gt_camera_pose: torch.Tensor | None = None,
        pred_camera_pose: torch.Tensor | None = None,
        camera_mask: torch.Tensor | None = None,
    ):
        video = self._render_action_preview(
            gt,
            pred,
            action_mask=action_mask,
            gt_camera_pose=gt_camera_pose,
            pred_camera_pose=pred_camera_pose,
            camera_mask=camera_mask,
        )
        write_video(file_path, video, fps=fps, video_codec="h264")

    def _action_preview_tensor(
        self,
        gt: torch.Tensor,
        pred: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        gt_camera_pose: torch.Tensor | None = None,
        pred_camera_pose: torch.Tensor | None = None,
        camera_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        video = self._render_action_preview(
            gt,
            pred,
            action_mask=action_mask,
            gt_camera_pose=gt_camera_pose,
            pred_camera_pose=pred_camera_pose,
            camera_mask=camera_mask,
        )
        video = video.permute(3, 0, 1, 2).float() / 127.5 - 1.0
        return video
    
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.forward_preprocess(data)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        loss = self.pipe.training_loss(**models, **inputs)
        if self.training and self.task_sampling_strategy == "rank_balanced":
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                loss = attach_zero_grad_dependencies(loss, self.trainable_modules())
        self.last_metrics = dict(self.pipe.last_training_metrics)
        self._last_training_task_components = {}
        training_mode = inputs.get("training_mode")
        if isinstance(training_mode, dict) and training_mode.get("name"):
            task_name = training_mode["name"]
            task_loss = float(loss.detach().float().item())
            self._last_training_task_loss = task_loss
            self.last_metrics[f"task_loss/{task_name}"] = task_loss
            if len(training_mode["target_indices"]) > 1:
                for target_index in training_mode["target_indices"]:
                    source_name = inputs["modality_names"][target_index]
                    metric_key = f"target_loss/{source_name}"
                    if metric_key in self.pipe.last_training_metrics:
                        self._last_training_task_components[
                            f"{task_name}/{source_name}"
                        ] = self.pipe.last_training_metrics[metric_key]
        return loss

    def task_metric_state(self):
        if (
            self._last_training_task_index is None
            or self._last_training_task_loss is None
            or not self.training_tasks
        ):
            return None
        return {
            "names": tuple(mode["name"] for mode in self.training_tasks),
            "index": self._last_training_task_index,
            "loss": self._last_training_task_loss,
            "component_names": self._training_task_component_names,
            "components": dict(self._last_training_task_components),
        }

    def checkpoint_metadata(self):
        model_type = getattr(self.pipe, "wan22_model_type", None)
        if model_type is None and getattr(self.pipe, "is_wan22_i2v", False):
            model_type = "i2v"
        if model_type is None:
            return None
        model_dir = getattr(
            self,
            "wan22_model_dir",
            getattr(self, "wan22_i2v_model_dir", None),
        )
        metadata = {
            "schema_version": (
                7
                if model_type == "t2v"
                else 6 if self.lora_adapter_target_modules is not None else 4
            ),
            "base_model": f"Wan2.2-{model_type.upper()}-A14B",
            "model_dir": model_dir,
            "expert_boundary": self.wan22_expert_boundary,
            "shared_across_noise_experts": True,
            "modalities": list(self.modalities),
            "lora_modalities": sorted(self.lora_modalities),
            "lora_adapter_target_modules": (
                {
                    name: list(targets)
                    for name, targets in self.lora_adapter_target_modules.items()
                }
                if self.lora_adapter_target_modules is not None
                else None
            ),
            "task_representation_contract": task_representation_contract(
                self.training_task_definitions
            ),
        }
        if model_type == "i2v":
            metadata.update(
                native_i2v_condition_channels=20,
                clip_image_condition=False,
            )
        else:
            metadata.update(
                model_type="t2v",
                first_frame_condition="none",
            )
        return metadata
