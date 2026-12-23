"""Source-frame window selection for repeated visits to EgoDex episodes."""

import hashlib

import numpy as np


def resolve_episode_frame_stride(total_frames, num_frames, frame_stride,
                                 short_episode_fallback_stride=None):
    """Choose a fixed stride from episode length without padding frames."""
    total_frames, num_frames, frame_stride = map(int, (total_frames, num_frames, frame_stride))
    if total_frames < 0 or num_frames <= 0 or frame_stride <= 0:
        raise ValueError("Invalid frame counts or stride")
    if total_frames >= (num_frames - 1) * frame_stride + 1:
        return frame_stride
    if short_episode_fallback_stride is None:
        return None
    fallback = int(short_episode_fallback_stride)
    if not 0 < fallback < frame_stride:
        raise ValueError("Fallback stride must be positive and smaller than frame_stride")
    return fallback if total_frames >= (num_frames - 1) * fallback + 1 else None


def valid_source_starts(total_frames, source_span, transition_valid=None):
    """Index all starts, checking intermediate raw transitions even at stride > 1."""
    starts = np.arange(max(0, total_frames - source_span + 1), dtype=np.int64)
    if transition_valid is not None and starts.size:
        invalid_prefix = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(~transition_valid)])
        starts = starts[invalid_prefix[starts + source_span - 1] == invalid_prefix[starts]]
    return starts


def _stable_uint64(*values):
    payload = "\0".join(str(value) for value in values).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def select_clip_start(starts, source_span, *, episode_id, visit, seed, temporal_bins):
    """Match the training schedule: prefer one span of separation from all prior starts."""
    if not len(starts) or visit < 0 or source_span < 1:
        raise ValueError("Expected valid start frames, nonnegative visit and positive source span")
    choice = _stable_uint64(seed, episode_id, 0, "choice") % len(starts)
    nearest_distance = np.abs(starts - starts[choice])
    for previous_visit in range(1, visit % len(starts) + 1):
        gap = source_span
        available_gap = int(nearest_distance.max())
        while gap > 1 and gap > available_gap:
            gap //= 2
        candidates = np.flatnonzero(nearest_distance >= gap)
        if not candidates.size:
            raise ValueError("Valid start frames must be unique")
        draw = _stable_uint64(seed, episode_id, previous_visit, "choice")
        choice = int(candidates[draw % len(candidates)])
        np.minimum(nearest_distance, np.abs(starts - starts[choice]), out=nearest_distance)
    bin_count = max(1, min(int(temporal_bins), len(starts)))
    return int(starts[choice]), (choice * bin_count) // len(starts)
