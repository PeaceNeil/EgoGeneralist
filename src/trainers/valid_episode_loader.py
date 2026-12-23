"""Refill rank-local training batches without reusing scheduled episodes."""

import torch
from accelerate.data_loader import DataLoaderStateMixin
from accelerate.state import GradientState
from accelerate.utils import send_to_device


class ValidEpisodeLoader(DataLoaderStateMixin):
    """Compact an already-sharded loader and end the epoch on all ranks together.

    Length is an upper bound until online eligibility checks finish. Each source
    index is consumed once; uneven distributed tails are dropped, never padded
    with another episode. One batch is held ahead to synchronize the final
    accumulation step as well as the number of backward calls.
    """

    def __init__(self, loader, batch_size, all_ranks_true):
        self.loader = loader
        self.batch_size = int(batch_size)
        self.all_ranks_true = all_ranks_true
        self.gradient_state = GradientState()
        self._drop_last = True
        self.skipped_episodes = 0
        # Keep refill/lookahead on CPU; do not hold an extra video batch on GPU.
        self.device = getattr(loader, "device", None)
        if self.device is not None:
            loader.device = None

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        return len(self.loader)

    @staticmethod
    def _slice(batch, start, end):
        return {
            key: (
                value[start:end]
                if isinstance(value, (torch.Tensor, list, tuple))
                else value
            )
            for key, value in batch.items()
        }

    @staticmethod
    def _join(parts):
        if len(parts) == 1:
            return parts[0]
        result = {}
        for key, value in parts[0].items():
            values = [part[key] for part in parts]
            if torch.is_tensor(value):
                result[key] = torch.cat(values, dim=0)
            elif isinstance(value, (list, tuple)):
                result[key] = [item for part in values for item in part]
            else:
                if any(item != value for item in values):
                    raise ValueError(f"Cannot refill batches with different {key}")
                result[key] = value
        return result

    def _batches(self, source):
        parts, count = [], 0
        for batch in source:
            skipped = batch.pop("_skipped_episode_count", None)
            if skipped is not None:
                self.skipped_episodes += int(skipped.item())
            size = len(batch["sample_name"]) if batch else 0
            offset = 0
            while offset < size:
                take = min(self.batch_size - count, size - offset)
                parts.append(self._slice(batch, offset, offset + take))
                count += take
                offset += take
                if count == self.batch_size:
                    yield self._join(parts)
                    parts, count = [], 0

    def _next_on_all_ranks(self, batches):
        error = None
        batch = None
        try:
            batch = next(batches, None)
        except Exception as exc:
            error = exc
        if not self.all_ranks_true(error is None):
            raise RuntimeError(
                "Training data loading failed on at least one rank; "
                "Read errors are not skipped as invalid episodes."
            ) from error
        return batch if self.all_ranks_true(batch is not None) else None

    def __iter__(self):
        self.skipped_episodes = 0
        source = iter(self.loader)
        batches = self._batches(source)
        try:
            current = self._next_on_all_ranks(batches)
            if current is None:
                raise RuntimeError(
                    "No full valid training batch is available on every rank."
                )
            # The source loader registers itself on its first next(). Register
            # this wrapper afterwards so Accelerate observes the GLOBAL end.
            self.begin()
            while current is not None:
                following = self._next_on_all_ranks(batches)
                self.end_of_dataloader = following is None
                if self.device is not None:
                    yield send_to_device(current, self.device)
                else:
                    yield current
                current = following
        finally:
            batches.close()
            close = getattr(source, "close", None)
            if close is not None:
                close()
            # Closing a suspended DataLoaderShard generator does not call end().
            end = getattr(self.loader, "end", None)
            if end is not None:
                end()
            self.end()
