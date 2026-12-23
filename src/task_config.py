from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml


TASK_LIST_FIELDS = ("full_conditions", "targets", "first_frame_masks")
TASK_MAPPING_FIELDS = ("video_sources", "adapter_overrides")


def validate_task_catalog(
    tasks: Iterable[Mapping],
    modalities: Sequence[str] | None = None,
) -> list[dict]:
    """Validate and normalize an EgoGeneralist task catalog."""
    normalized = []
    seen_names = set()
    known_modalities = set(modalities) if modalities is not None else None

    for index, raw_task in enumerate(tasks):
        if not isinstance(raw_task, Mapping):
            raise TypeError(f"Task at index {index} must be a mapping, got {type(raw_task).__name__}.")
        task = dict(raw_task)
        if "full_conditions" not in task and "condition_modalities" in task:
            task["full_conditions"] = task["condition_modalities"]
        if "targets" not in task and "target_modalities" in task:
            task["targets"] = task["target_modalities"]
        name = task.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Task at index {index} must define a non-empty string name.")
        if name in seen_names:
            raise ValueError(f"Duplicate task name: {name}")
        seen_names.add(name)

        for field in TASK_LIST_FIELDS:
            value = task.get(field, [])
            if value is None:
                value = []
            if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
                raise TypeError(f"Task '{name}' field '{field}' must be a list of modality names.")
            task[field] = list(value)

        if not task["targets"]:
            raise ValueError(f"Task '{name}' must define non-empty targets.")
        overlap = set(task["full_conditions"]) & set(task["targets"])
        if overlap:
            raise ValueError(
                f"Task '{name}' cannot use the same modality as a full condition and target: {sorted(overlap)}"
            )
        if known_modalities is not None:
            used = set().union(*(set(task[field]) for field in TASK_LIST_FIELDS))
            unknown = used - known_modalities
            if unknown:
                raise ValueError(f"Unknown modality in task '{name}': {sorted(unknown)}")

        for field in TASK_MAPPING_FIELDS:
            value = task.get(field, {})
            if value is None:
                value = {}
            if not isinstance(value, Mapping):
                raise TypeError(f"Task '{name}' field '{field}' must be a modality-to-name mapping.")
            value = dict(value)
            if not all(
                isinstance(key, str)
                and isinstance(mapped_name, str)
                and mapped_name.strip()
                for key, mapped_name in value.items()
            ):
                raise TypeError(
                    f"Task '{name}' field '{field}' must map modality names to non-empty strings."
                )
            if known_modalities is not None:
                unknown = set(value) - known_modalities
                if unknown:
                    raise ValueError(
                        f"Unknown modality key in task '{name}' field '{field}': {sorted(unknown)}"
                    )
            task[field] = value

        text = task.get("text", task.get("use_text", False))
        if not isinstance(text, bool):
            raise TypeError(f"Task '{name}' field 'text' must be boolean.")
        task["text"] = text

        prompt = task.get("prompt")
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise TypeError(f"Task '{name}' field 'prompt' must be a non-empty string.")
        qualitative_only = task.get("qualitative_only", False)
        if not isinstance(qualitative_only, bool):
            raise TypeError(f"Task '{name}' field 'qualitative_only' must be boolean.")
        task["qualitative_only"] = qualitative_only
        max_samples = task.get("max_samples")
        if max_samples is not None and (not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 1):
            raise TypeError(f"Task '{name}' field 'max_samples' must be a positive integer.")
        sampling_weight = task.get("sampling_weight", 1.0)
        if (
            not isinstance(sampling_weight, (int, float))
            or isinstance(sampling_weight, bool)
            or sampling_weight <= 0
        ):
            raise TypeError(
                f"Task '{name}' field 'sampling_weight' must be a positive number."
            )
        task["sampling_weight"] = float(sampling_weight)
        normalized.append(task)

    if not normalized:
        raise ValueError("Task catalog must contain at least one task.")
    return normalized


def load_task_catalog(path: str | Path, modalities: Sequence[str] | None = None) -> list[dict]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            payload = json.load(handle)
        else:
            payload = yaml.safe_load(handle)
    tasks = payload.get("tasks") if isinstance(payload, Mapping) else payload
    if not isinstance(tasks, list):
        raise TypeError(f"Task catalog {path} must contain a list or a top-level 'tasks' list.")
    return validate_task_catalog(tasks, modalities=modalities)


def resolve_task(tasks: Iterable[Mapping], name: str) -> dict:
    tasks = list(tasks)
    matches = [dict(task) for task in tasks if task.get("name") == name]
    if not matches:
        available = sorted(task.get("name", "") for task in tasks)
        raise KeyError(f"Unknown task '{name}'. Available tasks: {available}")
    return matches[0]


def compile_task(
    raw_task: Mapping,
    modalities: Sequence[str],
    condition_adapter_modalities: Iterable[str] = (),
) -> dict:
    """Compile a validated external task definition into pipeline indices."""
    task = validate_task_catalog([raw_task], modalities=modalities)[0]
    condition_modalities = task["full_conditions"]
    target_modalities = task["targets"]
    first_frame_masks = task["first_frame_masks"]
    condition_indices = [modalities.index(name) for name in condition_modalities]
    target_indices = [modalities.index(name) for name in target_modalities]
    first_frame_mask_indices = [modalities.index(name) for name in first_frame_masks]
    first_frame_only_indices = [idx for idx in first_frame_mask_indices if idx not in target_indices]
    adapter_condition_indices = set(condition_indices + first_frame_only_indices)
    adapter_modalities = set(condition_adapter_modalities)
    adapter_overrides = task["adapter_overrides"]
    adapter_names = [
        adapter_overrides.get(
            modality,
            modality if idx not in adapter_condition_indices or modality in adapter_modalities else None,
        )
        for idx, modality in enumerate(modalities)
    ]
    video_sources = {
        modality: task["video_sources"].get(modality, modality)
        for modality in modalities
    }
    return {
        "name": task["name"],
        "condition_indices": condition_indices,
        "target_indices": target_indices,
        "first_frame_mask_indices": first_frame_mask_indices,
        "adapter_names": adapter_names,
        "video_sources": video_sources,
        "adapter_overrides": dict(adapter_overrides),
        "use_text": task["text"],
        "sampling_weight": task["sampling_weight"],
    }
