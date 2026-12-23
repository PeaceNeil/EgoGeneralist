"""Deterministic task assignment for data-parallel multi-task training."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


TASK_SAMPLING_STRATEGIES = frozenset({"broadcast_random", "rank_balanced"})


def normalize_task_sampling_strategy(value: str | None) -> str:
    strategy = "broadcast_random" if value is None else value
    if not isinstance(strategy, str) or strategy not in TASK_SAMPLING_STRATEGIES:
        choices = ", ".join(sorted(TASK_SAMPLING_STRATEGIES))
        raise ValueError(
            f"task_sampling_strategy must be one of {{{choices}}}, got {value!r}."
        )
    return strategy


def validate_equal_task_weights(weights: Sequence[float]) -> None:
    if not weights:
        raise ValueError("rank_balanced task sampling requires at least one task.")
    reference = float(weights[0])
    if any(
        not math.isclose(float(weight), reference, rel_tol=1e-7, abs_tol=1e-12)
        for weight in weights[1:]
    ):
        raise ValueError(
            "rank_balanced task sampling currently requires equal sampling_weight "
            f"values, got {[float(weight) for weight in weights]}."
        )


def rank_balanced_task_index(
    optimizer_step: int,
    replica_rank: int,
    num_tasks: int,
) -> int:
    """Rotate every data-parallel replica through every equally weighted task."""

    values = {
        "optimizer_step": optimizer_step,
        "replica_rank": replica_rank,
        "num_tasks": num_tasks,
    }
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer, got {value!r}.")
    if optimizer_step < 0:
        raise ValueError("optimizer_step must be non-negative.")
    if replica_rank < 0:
        raise ValueError("replica_rank must be non-negative.")
    if num_tasks <= 0:
        raise ValueError("num_tasks must be positive.")
    return (optimizer_step + replica_rank) % num_tasks


def attach_zero_grad_dependencies(
    loss: torch.Tensor,
    parameters,
) -> torch.Tensor:
    """Give every trainable parameter a zero local gradient dependency.

    Rank-balanced tasks may activate different adapters on different ranks.
    Distributed reducers still require every rank to participate in the same
    parameter collectives; inactive local adapters therefore contribute an
    explicit zero while active ranks contribute their real gradient.
    """

    dependency = None
    for parameter in parameters:
        if not parameter.requires_grad or parameter.numel() == 0:
            continue
        if parameter.device != loss.device:
            raise RuntimeError(
                "Rank-balanced trainable parameters must share the loss device: "
                f"parameter={parameter.device}, loss={loss.device}."
            )
        term = parameter.reshape(-1)[0] * 0.0
        dependency = term if dependency is None else dependency + term
    if dependency is None:
        return loss
    return loss + dependency.to(dtype=loss.dtype)
