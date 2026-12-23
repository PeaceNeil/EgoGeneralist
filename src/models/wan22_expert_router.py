"""Wan2.2 A14B checkpoint loading and whole-forward expert routing.

Wan2.2 A14B is not a token-level MoE.  It provides two complete, isomorphic
DiT weight sets and selects exactly one of them from the denoising timestep.
EgoGeneralist keeps one logical DiT (and therefore one shared LoRA set) while the
frozen base Parameters point at either resident weight bank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, Mapping, Tuple

import torch
from safetensors import safe_open

from .util import init_weights_on_device
from .wan_video_dit_intrinsic import WanModel


_A14B_COMMON_CONFIG = {
    "patch_size": (1, 2, 2),
    "out_dim": 16,
    "dim": 5120,
    "ffn_dim": 13824,
    "text_dim": 4096,
    "num_heads": 40,
    "num_layers": 40,
}

_A14B_VARIANT_CONFIG = {
    "i2v": {"model_type": "i2v", "in_dim": 36},
    "t2v": {"model_type": "t2v", "in_dim": 16},
}

# Wan's Diffusers model deliberately omits these constructor defaults from
# config.json via WanModel.ignore_for_config.  Materialize them before schema
# validation so the official ModelScope/Hugging Face layout loads unchanged.
_WAN_MODEL_CONFIG_DEFAULTS = {
    "patch_size": (1, 2, 2),
    "text_dim": 4096,
}


class IndexedSafetensorsCheckpoint:
    """A strict, shard-streaming view of a Diffusers safetensors directory."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Wan2.2 expert directory does not exist: {self.directory}")

        index_files = sorted(self.directory.glob("*.safetensors.index.json"))
        if len(index_files) > 1:
            raise ValueError(f"Expected at most one safetensors index in {self.directory}")

        if index_files:
            with index_files[0].open("r", encoding="utf-8") as handle:
                index = json.load(handle)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid weight_map in {index_files[0]}")
            self.weight_map = {str(key): str(value) for key, value in weight_map.items()}
            self.shard_names = tuple(sorted(set(self.weight_map.values())))
        else:
            shards = sorted(self.directory.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No safetensors checkpoint found in {self.directory}")
            if len(shards) != 1:
                raise ValueError(
                    f"Multiple safetensors files in {self.directory} require an index file."
                )
            with safe_open(str(shards[0]), framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
            self.weight_map = {key: shards[0].name for key in keys}
            self.shard_names = (shards[0].name,)

        missing_shards = [
            name for name in self.shard_names if not (self.directory / name).is_file()
        ]
        if missing_shards:
            raise FileNotFoundError(
                f"Missing Wan2.2 checkpoint shards in {self.directory}: {missing_shards}"
            )

    @property
    def keys(self) -> set[str]:
        return set(self.weight_map)

    def iter_tensors(self) -> Iterator[Tuple[str, torch.Tensor]]:
        """Yield tensors one shard at a time without assembling a CPU state dict."""

        for shard_name in self.shard_names:
            expected = {
                key for key, mapped_shard in self.weight_map.items() if mapped_shard == shard_name
            }
            shard_path = self.directory / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                actual = set(handle.keys())
                if actual != expected:
                    missing = sorted(expected - actual)
                    unexpected = sorted(actual - expected)
                    raise ValueError(
                        f"Checkpoint index mismatch for {shard_path}: "
                        f"missing={missing[:5]}, unexpected={unexpected[:5]}"
                    )
                for key in sorted(actual):
                    yield key, handle.get_tensor(key)


def _canonical_base_parameters(model: torch.nn.Module) -> Dict[str, torch.nn.Parameter]:
    """Map official checkpoint keys to frozen Parameters, through PEFT wrappers."""

    result: Dict[str, torch.nn.Parameter] = {}
    for name, parameter in model.named_parameters():
        parts = name.split(".")
        if any(part.startswith("lora_") for part in parts):
            continue
        canonical_parts = [part for part in parts if part != "base_layer"]
        canonical = ".".join(canonical_parts)
        if canonical in result:
            raise ValueError(f"Duplicate canonical base parameter: {canonical}")
        result[canonical] = parameter
    return result


def _replace_parameter(model: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    leaf = parts[-1]
    old = getattr(parent, leaf)
    if not isinstance(old, torch.nn.Parameter):
        raise TypeError(f"Checkpoint key is not a model Parameter: {name}")
    setattr(parent, leaf, torch.nn.Parameter(value, requires_grad=False))


def _read_model_config(directory: Path) -> dict:
    path = directory / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Wan2.2 expert config: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid Wan2.2 expert config: {path}")
    return config


def _wan_model_kwargs(
    config: Mapping[str, object],
    strict_a14b: bool,
    expected_model_type: str = "i2v",
) -> dict:
    if expected_model_type not in _A14B_VARIANT_CONFIG:
        raise ValueError(f"Unsupported Wan2.2 A14B model type: {expected_model_type!r}")
    normalized = dict(config)
    for key, value in _WAN_MODEL_CONFIG_DEFAULTS.items():
        normalized.setdefault(key, value)
    if "patch_size" in normalized:
        try:
            normalized["patch_size"] = tuple(normalized["patch_size"])
        except TypeError as exc:
            raise ValueError(
                f"Invalid Wan2.2 patch_size: {normalized['patch_size']!r}"
            ) from exc

    if strict_a14b:
        expected_config = {
            **_A14B_COMMON_CONFIG,
            **_A14B_VARIANT_CONFIG[expected_model_type],
        }
        mismatches = {
            key: (normalized.get(key), expected)
            for key, expected in expected_config.items()
            if normalized.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f"Checkpoint is not Wan2.2 {expected_model_type.upper()}-A14B: {mismatches}"
            )
    elif normalized.get("model_type") != expected_model_type:
        raise ValueError(
            f"Expected a {expected_model_type.upper()} expert, "
            f"got model_type={normalized.get('model_type')!r}"
        )

    required = (
        "patch_size", "in_dim", "dim", "ffn_dim", "freq_dim", "text_dim",
        "out_dim", "num_heads", "num_layers", "eps",
    )
    missing = [key for key in required if key not in normalized]
    if missing:
        raise ValueError(f"Wan2.2 expert config is missing: {missing}")
    uses_native_i2v_condition = expected_model_type == "i2v"
    return {
        key: normalized[key] for key in required
    } | {
        "has_image_input": False,
        "has_vae_input": uses_native_i2v_condition,
        "require_vae_embedding": uses_native_i2v_condition,
        "require_clip_embedding": False,
        "model_type": expected_model_type,
    }


def _load_initial_model(
    checkpoint: IndexedSafetensorsCheckpoint,
    model_kwargs: Mapping[str, object],
    device: torch.device,
    dtype: torch.dtype,
) -> WanModel:
    with init_weights_on_device(torch.device("meta")):
        model = WanModel(**model_kwargs)

    expected = _canonical_base_parameters(model)
    if checkpoint.keys != set(expected):
        missing = sorted(set(expected) - checkpoint.keys)
        unexpected = sorted(checkpoint.keys - set(expected))
        raise ValueError(
            "Wan2.2 checkpoint/model schema mismatch: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )

    for key, tensor in checkpoint.iter_tensors():
        parameter = expected[key]
        if tuple(tensor.shape) != tuple(parameter.shape):
            raise ValueError(
                f"Shape mismatch for {key}: checkpoint={tuple(tensor.shape)}, "
                f"model={tuple(parameter.shape)}"
            )
        _replace_parameter(model, key, tensor.to(device=device, dtype=dtype))

    model.requires_grad_(False)
    model.eval()
    return model


def _load_resident_bank(
    checkpoint: IndexedSafetensorsCheckpoint,
    reference: Mapping[str, torch.nn.Parameter],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    if checkpoint.keys != set(reference):
        missing = sorted(set(reference) - checkpoint.keys)
        unexpected = sorted(checkpoint.keys - set(reference))
        raise ValueError(
            "Wan2.2 high/low expert schemas differ: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    bank: Dict[str, torch.Tensor] = {}
    for key, tensor in checkpoint.iter_tensors():
        if tuple(tensor.shape) != tuple(reference[key].shape):
            raise ValueError(
                f"Expert shape mismatch for {key}: checkpoint={tuple(tensor.shape)}, "
                f"model={tuple(reference[key].shape)}"
            )
        bank[key] = tensor.to(device=device, dtype=dtype)
    return bank


class Wan22ExpertRouter:
    """Select one complete frozen base bank for each packed multimodal forward."""

    def __init__(
        self,
        model: WanModel,
        low_noise_bank: Mapping[str, torch.Tensor],
        high_noise_bank: Mapping[str, torch.Tensor],
        boundary: float = 900.0,
        active_expert: str = "low_noise",
        storage_mode: str = "resident",
    ):
        if boundary <= 0:
            raise ValueError("Wan2.2 expert boundary must be positive.")
        if storage_mode not in {"resident", "cpu_swap"}:
            raise ValueError("storage_mode must be 'resident' or 'cpu_swap'.")
        self.model = model
        self.banks = {
            "low_noise": dict(low_noise_bank),
            "high_noise": dict(high_noise_bank),
        }
        self.boundary = float(boundary)
        self.active_expert = active_expert
        self.storage_mode = storage_mode
        self.selection_counts = {"low_noise": 0, "high_noise": 0}
        self.bind_model(model)

    def bind_model(self, model: WanModel) -> None:
        """Rebind after PEFT injection and prove both banks still match exactly."""

        self.model = model
        parameters = _canonical_base_parameters(model)
        expected = set(parameters)
        for expert, bank in self.banks.items():
            if set(bank) != expected:
                missing = sorted(expected - set(bank))
                unexpected = sorted(set(bank) - expected)
                raise ValueError(
                    f"{expert} bank no longer matches the PEFT-wrapped model: "
                    f"missing={missing[:10]}, unexpected={unexpected[:10]}"
                )
            for key, parameter in parameters.items():
                tensor = bank[key]
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{expert} bank shape mismatch for {key}")
        self._parameters = parameters
        self.activate_expert(self.active_expert, count=False)

    def expert_for_timestep(self, timestep: torch.Tensor | float | int) -> str:
        if isinstance(timestep, torch.Tensor):
            if timestep.numel() != 1:
                raise ValueError(
                    "Expert routing requires the single shared target timestep, "
                    f"not a packed per-modality tensor of shape {tuple(timestep.shape)}."
                )
            value = float(timestep.detach().item())
        else:
            value = float(timestep)
        return "high_noise" if value >= self.boundary else "low_noise"

    def activate_for_timestep(self, timestep: torch.Tensor | float | int) -> str:
        expert = self.expert_for_timestep(timestep)
        self.activate_expert(expert)
        return expert

    def activate_expert(self, expert: str, count: bool = True) -> None:
        if expert not in self.banks:
            raise ValueError(f"Unknown Wan2.2 expert: {expert}")
        if self.storage_mode == "cpu_swap" and expert != self.active_expert:
            self._swap_cpu_bank(expert)
            if count:
                self.selection_counts[expert] += 1
            return

        bank = self.banks[expert]
        with torch.no_grad():
            for key, parameter in self._parameters.items():
                value = bank[key]
                if value.device != parameter.device or value.dtype != parameter.dtype:
                    raise RuntimeError(
                        "Wan2.2 resident banks must stay on the same device/dtype as the DiT; "
                        f"{key} is {value.device}/{value.dtype}, model is "
                        f"{parameter.device}/{parameter.dtype}."
                    )
                parameter.data = value
                parameter.requires_grad_(False)
        self.active_expert = expert
        if count:
            self.selection_counts[expert] += 1

    def _swap_cpu_bank(self, expert: str) -> None:
        """Swap banks tensor-by-tensor, limiting peak GPU memory to one base model."""

        previous = self.active_expert
        incoming_bank = self.banks[expert]
        outgoing_bank = self.banks[previous]
        with torch.no_grad():
            for key, parameter in self._parameters.items():
                cpu_buffer = incoming_bank[key]
                if cpu_buffer.device.type != "cpu":
                    raise RuntimeError(
                        f"Inactive cpu_swap tensor {key} is unexpectedly on {cpu_buffer.device}."
                    )
                active = cpu_buffer.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                    copy=True,
                )
                cpu_buffer.copy_(parameter.detach(), non_blocking=False)
                outgoing_bank[key] = cpu_buffer
                incoming_bank[key] = active
                parameter.data = active
                parameter.requires_grad_(False)
        self.active_expert = expert


def load_wan22_a14b(
    model_root: str | Path,
    device: str | torch.device,
    dtype: torch.dtype = torch.bfloat16,
    boundary: float = 900.0,
    strict_a14b: bool = True,
    storage_mode: str = "cpu_swap",
    model_type: str = "i2v",
) -> tuple[WanModel, Wan22ExpertRouter]:
    """Load either official A14B variant without assembling a CPU state dict."""

    root = Path(model_root)
    low_dir = root / "low_noise_model"
    high_dir = root / "high_noise_model"
    low_config = _read_model_config(low_dir)
    high_config = _read_model_config(high_dir)
    low_kwargs = _wan_model_kwargs(
        low_config,
        strict_a14b=strict_a14b,
        expected_model_type=model_type,
    )
    high_kwargs = _wan_model_kwargs(
        high_config,
        strict_a14b=strict_a14b,
        expected_model_type=model_type,
    )
    if low_kwargs != high_kwargs:
        raise ValueError("Wan2.2 high- and low-noise expert configs are not isomorphic.")

    low_checkpoint = IndexedSafetensorsCheckpoint(low_dir)
    high_checkpoint = IndexedSafetensorsCheckpoint(high_dir)
    target_device = torch.device(device)
    model = _load_initial_model(low_checkpoint, low_kwargs, target_device, dtype)
    low_bank = {
        key: parameter.detach()
        for key, parameter in _canonical_base_parameters(model).items()
    }
    high_bank = _load_resident_bank(
        high_checkpoint,
        _canonical_base_parameters(model),
        target_device if storage_mode == "resident" else torch.device("cpu"),
        dtype,
    )
    router = Wan22ExpertRouter(
        model,
        low_noise_bank=low_bank,
        high_noise_bank=high_bank,
        boundary=boundary,
        active_expert="low_noise",
        storage_mode=storage_mode,
    )
    return model, router
