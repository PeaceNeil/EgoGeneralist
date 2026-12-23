"""Deterministic episode-level subset selection."""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class EpisodeRecord:
    index: int
    episode_id: str
    task: str


@dataclass(frozen=True)
class EpisodeSubset:
    indices: tuple[int, ...]
    episode_ids: tuple[str, ...]
    task_counts: Mapping[str, int]
    digest: str

    @property
    def tasks(self) -> frozenset[str]:
        return frozenset(self.task_counts)


def stable_episode_key(seed: int, episode_id: str) -> tuple[int, str]:
    payload = f"{int(seed)}:episode:{episode_id}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value, episode_id



def select_episode_subset(
    records: Sequence[EpisodeRecord] | Iterable[EpisodeRecord],
    *,
    size: int,
    seed: int,
    min_per_task: int = 0,
) -> EpisodeSubset:
    records = tuple(records)
    size = int(size)
    min_per_task = int(min_per_task)
    if size <= 0:
        raise ValueError("episode subset size must be positive")
    if size > len(records):
        raise ValueError(
            f"episode subset size {size} exceeds the available {len(records)} episodes"
        )
    if min_per_task < 0:
        raise ValueError("min_per_task must be non-negative")

    episode_ids = [record.episode_id for record in records]
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Episode IDs must be unique before subset selection")
    indices = [record.index for record in records]
    if len(set(indices)) != len(indices):
        raise ValueError("Episode indices must be unique before subset selection")

    by_task: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for record in records:
        if not record.task:
            raise ValueError(f"Episode '{record.episode_id}' has no task label")
        by_task[record.task].append(record)

    required = min_per_task * len(by_task)
    if required > size:
        raise ValueError(
            f"subset size {size} cannot provide {min_per_task} episodes for each "
            f"of {len(by_task)} tasks (requires {required})"
        )

    selected: list[EpisodeRecord] = []
    selected_indices: set[int] = set()
    if min_per_task:
        for task in sorted(by_task):
            task_records = by_task[task]
            if len(task_records) < min_per_task:
                raise ValueError(
                    f"Task '{task}' has only {len(task_records)} episodes; "
                    f"cannot provide the requested minimum {min_per_task}"
                )
            chosen = heapq.nsmallest(
                min_per_task,
                task_records,
                key=lambda record: stable_episode_key(seed, record.episode_id),
            )
            selected.extend(chosen)
            selected_indices.update(record.index for record in chosen)

    remaining = size - len(selected)
    if remaining:
        selected.extend(
            heapq.nsmallest(
                remaining,
                (
                    record
                    for record in records
                    if record.index not in selected_indices
                ),
                key=lambda record: stable_episode_key(seed, record.episode_id),
            )
        )

    selected.sort(key=lambda record: stable_episode_key(seed, record.episode_id))
    selected_ids = tuple(record.episode_id for record in selected)
    digest = hashlib.sha256("\n".join(sorted(selected_ids)).encode("utf-8")).hexdigest()
    task_counts = dict(sorted(Counter(record.task for record in selected).items()))
    return EpisodeSubset(
        indices=tuple(record.index for record in selected),
        episode_ids=selected_ids,
        task_counts=task_counts,
        digest=digest,
    )
