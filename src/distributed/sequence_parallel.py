"""Sequence-parallel helpers for EgoGeneralist inference and training previews.

The packed modalities remain separate batch rows for their modality-specific
LoRA projections.  Only the video-token dimension is sharded.  Inside
self-attention, Ulysses all-to-all gathers the complete token sequence while
sharding attention heads, and every modality still attends the same shared
cross-modal K/V bank.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SequenceShard:
    sequence_length: int
    padded_length: int
    local_length: int
    start: int


class SequenceParallelContext:
    def __init__(
        self,
        *,
        group=None,
        ranks: tuple[int, ...] = (0,),
        global_rank: int = 0,
    ):
        self.group = group
        self.ranks = ranks
        self.global_rank = global_rank
        self.active = global_rank in ranks
        self.size = len(ranks) if self.active else 0
        self.rank = ranks.index(global_rank) if self.active else -1

    @property
    def enabled(self) -> bool:
        return self.active and self.size > 1

    @property
    def is_root(self) -> bool:
        return self.active and self.rank == 0

    @property
    def root_global_rank(self) -> int:
        return self.ranks[0]

    def split_sequence(self, tensor: torch.Tensor, dim: int = 1):
        if not self.enabled:
            length = tensor.shape[dim]
            return tensor, SequenceShard(length, length, length, 0)

        sequence_length = tensor.shape[dim]
        local_length = math.ceil(sequence_length / self.size)
        padded_length = local_length * self.size
        if padded_length != sequence_length:
            pad_shape = list(tensor.shape)
            pad_shape[dim] = padded_length - sequence_length
            tensor = torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=dim)
        local = tensor.chunk(self.size, dim=dim)[self.rank].contiguous()
        return local, SequenceShard(
            sequence_length=sequence_length,
            padded_length=padded_length,
            local_length=local_length,
            start=self.rank * local_length,
        )

    def local_freqs(self, freqs: torch.Tensor, shard: SequenceShard) -> torch.Tensor:
        if not self.enabled:
            return freqs
        if freqs.shape[0] != shard.sequence_length:
            raise ValueError(
                f"RoPE/token mismatch: freqs={freqs.shape[0]}, tokens={shard.sequence_length}."
            )
        if shard.padded_length != shard.sequence_length:
            padding = torch.ones(
                (shard.padded_length - shard.sequence_length, *freqs.shape[1:]),
                dtype=freqs.dtype,
                device=freqs.device,
            )
            freqs = torch.cat([freqs, padding], dim=0)
        return freqs[shard.start:shard.start + shard.local_length]

    def _all_to_all(self, tensor: torch.Tensor, scatter_dim: int, gather_dim: int):
        if not self.enabled:
            return tensor
        if tensor.shape[scatter_dim] % self.size != 0:
            raise ValueError(
                f"Dimension {scatter_dim}={tensor.shape[scatter_dim]} is not divisible "
                f"by sequence_parallel_size={self.size}."
            )
        if dist.get_backend(self.group) == "gloo":
            # Gloo has no list all-to-all. This equivalent path keeps the CPU
            # parity test useful; production NCCL uses the real collective.
            gathered = [torch.empty_like(tensor) for _ in range(self.size)]
            dist.all_gather(gathered, tensor.contiguous(), group=self.group)
            outputs = [
                source.chunk(self.size, dim=scatter_dim)[self.rank].contiguous()
                for source in gathered
            ]
            return torch.cat(outputs, dim=gather_dim).contiguous()

        inputs = [chunk.contiguous() for chunk in tensor.chunk(self.size, dim=scatter_dim)]
        outputs = [torch.empty_like(chunk) for chunk in inputs]
        dist.all_to_all(outputs, inputs, group=self.group)
        return torch.cat(outputs, dim=gather_dim).contiguous()

    def shared_kv_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        num_heads: int,
        shard: SequenceShard,
        attention_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    ) -> torch.Tensor:
        """Run CMSA with sharded sequence and sharded heads.

        q/k/v enter as ``[modalities, local_tokens, hidden_dim]``.  The
        callback receives full valid sequences for a subset of heads and uses
        the same single-GPU shared-K/V attention implementation.
        """

        if not self.enabled:
            return attention_fn(q, k, v, num_heads)
        if num_heads % self.size != 0:
            raise ValueError(
                f"num_heads={num_heads} must be divisible by "
                f"sequence_parallel_size={self.size}."
            )

        query_modalities, local_tokens, hidden_dim = q.shape
        head_dim = hidden_dim // num_heads
        local_heads = num_heads // self.size

        def into_head_shards(tensor: torch.Tensor) -> torch.Tensor:
            modalities, tensor_tokens, tensor_hidden_dim = tensor.shape
            if tensor_tokens != local_tokens or tensor_hidden_dim != hidden_dim:
                raise ValueError(
                    "Sequence-parallel Q/K/V must share local token and hidden sizes; "
                    f"q={tuple(q.shape)}, tensor={tuple(tensor.shape)}."
                )
            tensor = tensor.view(modalities, local_tokens, num_heads, head_dim)
            tensor = self._all_to_all(tensor, scatter_dim=2, gather_dim=1)
            return tensor[:, :shard.sequence_length]

        q_heads = into_head_shards(q)
        k_heads = into_head_shards(k)
        v_heads = into_head_shards(v)

        q_flat = q_heads.reshape(query_modalities, shard.sequence_length, -1)
        k_flat = k_heads.reshape(k_heads.shape[0], shard.sequence_length, -1)
        v_flat = v_heads.reshape(v_heads.shape[0], shard.sequence_length, -1)
        output = attention_fn(q_flat, k_flat, v_flat, local_heads)
        output = output.view(
            query_modalities, shard.sequence_length, local_heads, head_dim
        )

        if shard.padded_length != shard.sequence_length:
            padding = output.new_zeros(
                query_modalities,
                shard.padded_length - shard.sequence_length,
                local_heads,
                head_dim,
            )
            output = torch.cat([output, padding], dim=1)
        output = self._all_to_all(output, scatter_dim=1, gather_dim=2)
        return output.flatten(2)

    def gather_sequence(
        self,
        tensor: torch.Tensor,
        shard: SequenceShard,
        dim: int = 1,
    ) -> torch.Tensor:
        if not self.enabled:
            return tensor
        gathered = [torch.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(gathered, tensor.contiguous(), group=self.group)
        tensor = torch.cat(gathered, dim=dim).contiguous()
        slices = [slice(None)] * tensor.ndim
        slices[dim] = slice(0, shard.sequence_length)
        return tensor[tuple(slices)].contiguous()

    def broadcast_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            dist.broadcast(tensor, src=self.root_global_rank, group=self.group)
        return tensor

    def broadcast_nested(self, value: Any, device: torch.device):
        """Broadcast a preview batch while keeping large values as tensors."""

        if not self.enabled:
            return value
        if isinstance(value, torch.Tensor):
            value = value.to(device=device)
            return self.broadcast_tensor(value)
        if isinstance(value, dict):
            return {key: self.broadcast_nested(item, device) for key, item in value.items()}
        if isinstance(value, list):
            return [self.broadcast_nested(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(self.broadcast_nested(item, device) for item in value)
        objects = [value if self.is_root else None]
        dist.broadcast_object_list(
            objects,
            src=self.root_global_rank,
            group=self.group,
            device=device,
        )
        return objects[0]

    def barrier(self):
        if self.enabled:
            dist.barrier(group=self.group)


_CONTEXT_CACHE: dict[tuple[int, int], SequenceParallelContext] = {}


def initialize_distributed_from_env() -> bool:
    """Initialize torchrun's default group. Returns True when created here."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False
    if not torch.cuda.is_available():
        raise RuntimeError("NCCL sequence-parallel inference requires CUDA.")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if dist.is_initialized():
        return False
    dist.init_process_group(backend="nccl", init_method="env://")
    return True


def get_sequence_parallel_context(
    sequence_parallel_size: int,
    *,
    num_heads: int,
) -> SequenceParallelContext:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return SequenceParallelContext()

    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    size = int(sequence_parallel_size)
    if size <= 1:
        return SequenceParallelContext(global_rank=global_rank)
    if size > world_size:
        raise ValueError(
            f"sequence_parallel_size={size} exceeds distributed world_size={world_size}."
        )
    if num_heads % size != 0:
        raise ValueError(
            f"Wan attention heads ({num_heads}) must be divisible by "
            f"sequence_parallel_size ({size})."
        )

    key = (world_size, size)
    if key not in _CONTEXT_CACHE:
        ranks = tuple(range(size))
        # Reuse the default process group when sequence parallelism spans the
        # whole job. Creating an identical NCCL group keeps a second set of
        # communicator buffers resident after preview.
        group = (
            dist.group.WORLD
            if size == world_size
            else dist.new_group(ranks=list(ranks))
        )
        _CONTEXT_CACHE[key] = SequenceParallelContext(
            group=group,
            ranks=ranks,
            global_rank=global_rank,
        )
    context = _CONTEXT_CACHE[key]
    if context.global_rank != global_rank:
        # Each process owns its own module cache, so this should never happen.
        raise RuntimeError("Sequence-parallel context cache contains the wrong rank.")
    return context


def destroy_distributed_if_owned(owned: bool):
    if owned and dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
