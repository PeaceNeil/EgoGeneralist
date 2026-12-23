from dataclasses import dataclass

import torch
from torch.utils.data._utils.collate import default_collate


@dataclass(frozen=True)
class SkippedEpisode:
    """An ineligible scheduled episode, not a replacement training sample."""

    name: str


def collate_fn(batch):
    """Collate dict samples while keeping string fields as Python lists."""
    if not batch:
        return batch

    skipped = sum(isinstance(sample, SkippedEpisode) for sample in batch)
    if skipped:
        batch = [sample for sample in batch if not isinstance(sample, SkippedEpisode)]
        output = collate_fn(batch) if batch else {}
        # A tensor keeps even an entirely invalid batch compatible with
        # Accelerate's device transfer. Removed before the model sees the batch.
        output["_skipped_episode_count"] = torch.tensor([skipped])
        return output

    output = {}
    for key in batch[0]:
        values = [sample[key] for sample in batch]
        if key == "training_mode" and isinstance(values[0], str):
            output[key] = values[0]
        elif isinstance(values[0], str):
            output[key] = values
        elif values[0] is None:
            output[key] = values
        else:
            output[key] = default_collate(values)
    return output
