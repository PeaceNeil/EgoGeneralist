"""EgoDex dataset with online clip-start-camera action-video generation."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from torch.utils.data import Dataset

from ..episode_selection import (
    EpisodeRecord,
    EpisodeSubset,
    select_episode_subset,
)
from ..prompt_utils import normalize_prompt
from .action_dataset import JOINT_PRESETS
from .util import SkippedEpisode
from .ego_view_renderer import EgoViewRenderConfig, render_ego_view_clip
from .clip_sampling import resolve_episode_frame_stride, select_clip_start, valid_source_starts
from .posegrid_renderer import (
    PosegridRenderConfig,
    action_from_clip_start_transforms,
    camera_pose_in_clip_start_camera,
    render_posegrid_clip,
    transforms_in_clip_start_camera,
)
from .transform_quality import (
    TransformJumpThresholds,
    compute_transform_transition_quality,
    valid_sampled_clip_starts,
)


def _require_h5py():
    try:
        import h5py
    except ImportError as error:
        raise ImportError(
            "EgoDexOnlinePosegridDataset requires h5py. Install project dependencies "
            "with `pip install -r requirement.txt`."
        ) from error
    return h5py


def _decode_attr(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def _sample_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    if len(relative.parts) < 3:
        raise ValueError(
            f"Expected EgoDex path <root>/<part>/<task>/<episode>.hdf5, got {path}"
        )
    part = relative.parts[-3]
    task = relative.parts[-2].replace(" ", "_")
    return f"{part}__{task}__{path.stem}"


class NoValidTransformClipError(ValueError):
    """Raised when an episode contains no clip that passes jump filtering."""


class EgoDexOnlinePosegridDataset(Dataset):
    """Load raw EgoDex and produce RGB, action, and requested action videos.

    ``split_names_root`` points at an existing split directory containing an
    ``action`` folder (or directly at that folder).  Only its filenames are
    used, preserving the established train/validation episode partition while
    all actual transforms and intrinsics come from raw EgoDex HDF5 files.
    """

    def __init__(
        self,
        root: str,
        split_names_root: str | None = None,
        modalities: list[str] | tuple[str, ...] = ("rgb", "posegrid", "action"),
        height: int = 464,
        width: int = 832,
        num_frames: int = 41,
        fps: float | None = None,
        frame_stride: int = 1,
        frame_stride_choices: list[int] | None = None,
        short_episode_fallback_stride: int | None = None,
        sample_mode: str | None = "random",
        start_frame: int | None = None,
        action_joint_preset: str = "egodex_upper_body_hands",
        action_joint_names: list[str] | None = None,
        action_include_rotation: bool = True,
        action_position_scale: float = 1.0,
        min_joint_confidence: float = 0.0,
        posegrid_view_extent: float = 0.95,
        posegrid_render_center: tuple[float, float, float] | list[float] = (0.0, 0.30, 0.17),
        posegrid_render_at_source_resolution: bool = True,
        posegrid_draw_camera_frustum: bool = True,
        posegrid_panel_separator_thickness: int = 2,
        posegrid_return_geometry_masks: bool = False,
        posegrid_geometry_mask_stride: int = 8,
        ego_view_render_anchors: bool = True,
        ego_view_line_thickness: int = 2,
        ego_view_joint_radius: float = 3.5,
        ego_view_anchor_radius: int = 3,
        ego_view_max_fragment_pixels: float = 4.0,
        filter_transform_jumps: bool = False,
        max_camera_translation_step_m: float = 0.03,
        max_camera_rotation_step_deg: float = 5.0,
        max_joint_translation_step_m: float = 0.20,
        transform_jump_local_outlier_ratio: float = 5.0,
        transform_jump_min_joint_count: int = 2,
        max_episode_resample_attempts: int = 8,
        resample_invalid_episodes: bool = False,
        epoch_size: int | None = None,
        max_samples: int | None = None,
        episode_subset_size: int | None = None,
        episode_subset_seed: int = 42,
        episode_subset_min_per_task: int = 0,
        benchmark_manifest: str | None = None,
        episode_order_file: str | None = None,
        sampling_strategy: str = "random",
        sampling_seed: int = 42,
        temporal_bins: int = 10,
        decoder_geometry_augmentation: bool = False,
    ):
        self.root = Path(root)
        if episode_subset_size is not None and max_samples is not None:
            raise ValueError(
                "episode_subset_size and max_samples cannot be used together"
            )
        if episode_subset_size is None and int(episode_subset_min_per_task) != 0:
            raise ValueError(
                "episode_subset_min_per_task requires episode_subset_size"
            )
        self.episode_subset_size = (
            int(episode_subset_size) if episode_subset_size is not None else None
        )
        self.episode_subset_seed = int(episode_subset_seed)
        self.episode_subset_min_per_task = int(episode_subset_min_per_task)
        self.episode_subset_tasks: frozenset[str] | None = None
        self.episode_subset_episode_ids: frozenset[str] | None = None
        self.episode_subset_digest: str | None = None
        self.episode_subset_task_counts: dict[str, int] | None = None
        if not self.root.is_dir():
            raise FileNotFoundError(f"Raw EgoDex root does not exist: {self.root}")
        self.modalities = tuple(modalities)
        supported = {"rgb", "posegrid", "ego_view", "action"}
        unknown = set(self.modalities) - supported
        if unknown:
            raise ValueError(f"Unsupported modalities: {sorted(unknown)}")
        if "action" not in self.modalities or not {
            "posegrid",
            "ego_view",
        }.intersection(self.modalities):
            raise ValueError(
                "The online coordinate contract requires 'action' and at least one "
                "of 'posegrid' or 'ego_view'."
            )
        if height <= 0 or width <= 0 or height % 2 or width % 2:
            raise ValueError("height and width must be positive even integers")

        self.height = int(height)
        self.width = int(width)
        self.num_frames = int(num_frames)
        self.fps = float(fps) if fps is not None else None
        self.frame_stride = max(1, int(frame_stride))
        self.frame_stride_choices = tuple(frame_stride_choices or ())
        self.decoder_geometry_augmentation = bool(decoder_geometry_augmentation)
        if self.decoder_geometry_augmentation and (
            sample_mode != "random" or benchmark_manifest is not None
            or set(self.modalities) != {"posegrid", "action"}
        ):
            raise ValueError("decoder_geometry_augmentation requires random Posegrid/action-only training, no benchmark manifest or RGB")
        if self.frame_stride_choices and (
            self.frame_stride != 1 or self.fps is not None
            or benchmark_manifest is not None
            or 1 not in self.frame_stride_choices
            or any(type(s) is not int or s < 1 for s in self.frame_stride_choices)
            or len(set(self.frame_stride_choices)) != len(self.frame_stride_choices)
        ):
            raise ValueError(
                "frame_stride_choices requires unique positive integers including 1, "
                "frame_stride=1, fps=null and no benchmark_manifest"
            )
        self.short_episode_fallback_stride = (
            int(short_episode_fallback_stride)
            if short_episode_fallback_stride is not None
            else None
        )
        if self.short_episode_fallback_stride is not None and (
            self.short_episode_fallback_stride <= 0
            or self.short_episode_fallback_stride >= self.frame_stride
        ):
            raise ValueError(
                "short_episode_fallback_stride must be positive and smaller than "
                "frame_stride"
            )
        self.sample_mode = sample_mode
        self.start_frame = int(start_frame) if start_frame is not None else None
        if action_joint_names is not None:
            self.action_joint_names = tuple(action_joint_names)
        else:
            if action_joint_preset not in JOINT_PRESETS:
                raise ValueError(
                    f"Unknown action_joint_preset '{action_joint_preset}'. "
                    f"Available: {sorted(JOINT_PRESETS)}"
                )
            self.action_joint_names = tuple(JOINT_PRESETS[action_joint_preset])
        self.action_include_rotation = bool(action_include_rotation)
        self.action_position_scale = float(action_position_scale)
        self.min_joint_confidence = float(min_joint_confidence)
        self.render_config = PosegridRenderConfig(
            view_extent_m=float(posegrid_view_extent),
            render_center_camera_m=tuple(float(value) for value in posegrid_render_center),
            render_at_source_resolution=bool(posegrid_render_at_source_resolution),
            draw_camera_frustum=bool(posegrid_draw_camera_frustum),
            panel_separator_thickness=int(posegrid_panel_separator_thickness),
        )
        self.posegrid_return_geometry_masks = bool(posegrid_return_geometry_masks)
        self.posegrid_geometry_mask_stride = int(posegrid_geometry_mask_stride)
        self.ego_view_render_config = EgoViewRenderConfig(
            render_anchors=bool(ego_view_render_anchors),
            line_thickness=int(ego_view_line_thickness),
            joint_radius=float(ego_view_joint_radius),
            anchor_radius=int(ego_view_anchor_radius),
            max_fragment_pixels=float(ego_view_max_fragment_pixels),
        )
        self.filter_transform_jumps = bool(filter_transform_jumps)
        self.transform_jump_thresholds = TransformJumpThresholds(
            camera_translation_m=float(max_camera_translation_step_m),
            camera_rotation_deg=float(max_camera_rotation_step_deg),
            joint_translation_m=float(max_joint_translation_step_m),
            local_outlier_ratio=float(transform_jump_local_outlier_ratio),
            min_joint_count=int(transform_jump_min_joint_count),
        )
        self.max_episode_resample_attempts = int(max_episode_resample_attempts)
        if self.max_episode_resample_attempts <= 0:
            raise ValueError("max_episode_resample_attempts must be positive")
        self.resample_invalid_episodes = bool(resample_invalid_episodes)
        self.epoch_size = int(epoch_size) if epoch_size is not None else None
        if self.epoch_size is not None and self.epoch_size <= 0:
            raise ValueError("epoch_size must be positive when set")

        self.sampling_strategy = str(sampling_strategy).strip().lower()
        if self.sampling_strategy not in {"random", "episode_cycle"}:
            raise ValueError("sampling_strategy must be 'random' or 'episode_cycle'")
        self.sampling_seed = int(sampling_seed)
        self.temporal_bins = int(temporal_bins)
        if self.temporal_bins <= 0:
            raise ValueError("temporal_bins must be positive")

        manifest_rows = self._load_benchmark_manifest(benchmark_manifest)
        split_names = self._load_split_names(split_names_root)
        if manifest_rows is not None:
            manifest_names = {row["sample_name"] for row in manifest_rows}
            split_names = (
                manifest_names
                if split_names is None
                else split_names & manifest_names
            )
        self.samples = self._scan_raw_episodes(split_names)
        if episode_order_file is not None:
            if manifest_rows is not None:
                raise ValueError("episode_order_file cannot be combined with a frozen clip manifest")
            names = [line.strip() for line in Path(episode_order_file).read_text().splitlines() if line.strip()]
            if not names or len(names) != len(set(names)):
                raise ValueError("episode_order_file must contain unique episode IDs, one per line")
            samples_by_name = {sample["name"]: sample for sample in self.samples}
            missing = [name for name in names if name not in samples_by_name]
            if missing:
                raise FileNotFoundError(f"Missing local episodes from episode_order_file: {missing[:5]}")
            self.samples = [samples_by_name[name] for name in names]
        if manifest_rows is not None:
            samples_by_name = {sample["name"]: sample for sample in self.samples}
            missing = [
                row["sample_name"]
                for row in manifest_rows
                if row["sample_name"] not in samples_by_name
            ]
            if missing:
                raise FileNotFoundError(
                    f"Raw EgoDex is missing {len(missing)} manifest episodes; "
                    f"first missing: {missing[0]}"
                )
            ordered_samples = []
            for row in manifest_rows:
                sample = dict(samples_by_name[row["sample_name"]])
                sample["benchmark_source_frame_indices"] = np.asarray(
                    row["source_frame_indices"],
                    dtype=np.int64,
                )
                sample["benchmark_source_fps"] = float(row["source_fps"])
                ordered_samples.append(sample)
            self.samples = ordered_samples
        if self.episode_subset_size is not None:
            records = (
                EpisodeRecord(
                    index=index,
                    episode_id=sample["name"],
                    task=sample["hdf5"].parent.name.replace(" ", "_"),
                )
                for index, sample in enumerate(self.samples)
            )
            selection = select_episode_subset(
                records,
                size=self.episode_subset_size,
                seed=self.episode_subset_seed,
                min_per_task=self.episode_subset_min_per_task,
            )
            self.samples = [self.samples[index] for index in selection.indices]
            self._record_episode_subset(selection)
        elif max_samples is not None:
            self.samples = self.samples[: int(max_samples)]
        self._pool_size = len(self.samples)
        if self._pool_size <= 0:
            raise ValueError(f"No matching raw EgoDex episodes found under {self.root}")
        self._shared_epoch = mp.get_context("spawn").Value("q", 0)
        self._permutation_cycle = None
        self._permutation = None
        print(
            f"[{type(self).__name__}] Loaded {self._pool_size} raw episodes | "
            f"modalities={list(self.modalities)} | frame=clip_start_camera | "
            f"split_filter={split_names_root} | "
            f"transform_jump_filter={self.filter_transform_jumps} | "
            f"sampling={self.sampling_strategy}"
        )
        if self.episode_subset_digest is not None:
            print(
                f"[{type(self).__name__}] Episode subset | "
                f"episodes={self._pool_size} tasks={len(self.episode_subset_tasks or ())} "
                f"min_per_task={self.episode_subset_min_per_task} "
                f"seed={self.episode_subset_seed} "
                f"sha256={self.episode_subset_digest}"
            )

    def _record_episode_subset(self, selection: EpisodeSubset) -> None:
        self.episode_subset_tasks = selection.tasks
        self.episode_subset_episode_ids = frozenset(selection.episode_ids)
        self.episode_subset_digest = selection.digest
        self.episode_subset_task_counts = dict(selection.task_counts)

    @staticmethod
    def _load_benchmark_manifest(path: str | None) -> list[dict[str, Any]] | None:
        if path is None:
            return None
        rows = []
        seen: set[str] = set()
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_name = row.get("sample_name")
                indices = row.get("source_frame_indices")
                if not isinstance(sample_name, str) or not sample_name:
                    raise ValueError(
                        f"Manifest line {line_number} has no sample_name"
                    )
                if sample_name in seen:
                    raise ValueError(
                        f"Duplicate manifest sample_name: {sample_name}"
                    )
                if not isinstance(indices, list) or not indices:
                    raise ValueError(
                        f"Manifest line {line_number} has no source_frame_indices"
                    )
                if "source_fps" not in row:
                    raise ValueError(
                        f"Manifest line {line_number} has no source_fps"
                    )
                seen.add(sample_name)
                rows.append(row)
        if not rows:
            raise ValueError(f"Benchmark manifest is empty: {path}")
        return rows

    @staticmethod
    def _load_split_names(split_names_root: str | None) -> set[str] | None:
        if split_names_root is None:
            return None
        split_path = Path(split_names_root)
        action_path = split_path / "action" if (split_path / "action").is_dir() else split_path
        if not action_path.is_dir():
            raise FileNotFoundError(
                f"split_names_root must contain an action directory or be one: {split_path}"
            )
        names = {path.stem for path in action_path.glob("*.npz")}
        if not names:
            raise ValueError(f"No split-name .npz files found under {action_path}")
        return names

    def _scan_raw_episodes(self, split_names: set[str] | None) -> list[dict[str, Any]]:
        samples = []
        seen_names: set[str] = set()
        for hdf5_path in sorted(self.root.glob("*/*/*.hdf5")):
            name = _sample_name(hdf5_path, self.root)
            if split_names is not None and name not in split_names:
                continue
            if name in seen_names:
                raise ValueError(f"Duplicate normalized EgoDex sample name: {name}")
            video_path = hdf5_path.with_suffix(".mp4")
            if not video_path.is_file():
                continue
            seen_names.add(name)
            samples.append({"name": name, "hdf5": hdf5_path, "video": video_path})
        if split_names is not None:
            missing = split_names - seen_names
            if missing:
                preview = ", ".join(sorted(missing)[:5])
                raise FileNotFoundError(
                    f"Raw EgoDex is missing {len(missing)} episodes from the requested split; "
                    f"first missing: {preview}"
                )
        return samples

    def __len__(self) -> int:
        return self.epoch_size or self._pool_size

    def set_epoch(self, epoch: int) -> None:
        """Share the real trainer epoch with persistent DataLoader workers."""

        with self._shared_epoch.get_lock():
            self._shared_epoch.value = int(epoch)

    def _epoch(self) -> int:
        with self._shared_epoch.get_lock():
            return int(self._shared_epoch.value)

    def _cycle_permutation(self, cycle: int) -> np.ndarray:
        if self._permutation_cycle != cycle or self._permutation is None:
            generator = np.random.default_rng(self.sampling_seed + int(cycle))
            self._permutation = generator.permutation(self._pool_size)
            self._permutation_cycle = int(cycle)
        return self._permutation

    def _scheduled_epoch_sample(
        self, epoch: int, index: int
    ) -> dict[str, Any]:
        if self.sampling_strategy != "episode_cycle":
            if self.epoch_size is not None:
                index = int(torch.randint(0, self._pool_size, (1,)).item())
            return self.samples[index]

        logical_index = int(epoch) * len(self) + int(index)
        cycle, position = divmod(logical_index, self._pool_size)
        manifest_index = int(self._cycle_permutation(cycle)[position])
        sample = dict(self.samples[manifest_index])
        sample["sampling_visit"] = int(cycle)
        sample["sampling_logical_index"] = int(logical_index)
        return sample

    def _scheduled_sample(self, index: int) -> dict[str, Any]:
        return self._scheduled_epoch_sample(self._epoch(), index)

    def _augment_frame_stride(
        self, indices, total_frames, *, transition_valid=None, valid_starts=None
    ):
        """Extend a valid stride-1 clip without crossing invalid source transitions."""
        if not getattr(self, "frame_stride_choices", ()):
            return indices
        start = int(indices[0])
        choices = []
        for stride in self.frame_stride_choices:
            end = start + (self.num_frames - 1) * stride
            if end >= total_frames:
                continue
            if valid_starts is not None:
                # Consecutive valid stride-1 windows cover the entire extended span.
                last_start = end - (self.num_frames - 1)
                lo, hi = np.searchsorted(valid_starts, [start, last_start + 1])
                if hi - lo != last_start - start + 1:
                    continue
            elif transition_valid is not None and not np.all(transition_valid[start:end]):
                continue
            choices.append(stride)
        if not choices:
            raise NoValidTransformClipError("No valid temporal augmentation stride")
        stride = choices[int(torch.randint(len(choices), (1,)).item())]
        return start + stride * np.arange(self.num_frames, dtype=np.int64)

    def _available_frame_indices(
        self,
        total_frames: int,
        video_fps: float,
    ) -> np.ndarray:
        if self.fps is not None and video_fps > 0:
            preferred_stride = max(1, round(video_fps / self.fps))
        else:
            preferred_stride = self.frame_stride
        effective_stride = resolve_episode_frame_stride(
            total_frames,
            self.num_frames,
            preferred_stride,
            self.short_episode_fallback_stride,
        )
        if effective_stride is None:
            raise NoValidTransformClipError(
                f"Only {total_frames} aligned source frames are available; "
                f"cannot sample {self.num_frames} frames"
            )
        return np.arange(0, total_frames, effective_stride, dtype=np.int64)

    def _frame_indices(
        self,
        total_frames: int,
        video_fps: float,
        *,
        transition_valid: np.ndarray | None = None,
        sample_name: str | None = None,
    ) -> tuple[np.ndarray, int]:
        available = self._available_frame_indices(total_frames, video_fps)
        num_starts = max(1, len(available) - self.num_frames + 1)
        all_starts = np.arange(num_starts, dtype=np.int64)
        if transition_valid is None:
            valid_starts = all_starts
        else:
            valid_starts = valid_sampled_clip_starts(
                available,
                num_frames=self.num_frames,
                transition_valid=transition_valid,
            )
        if valid_starts.size == 0:
            raise NoValidTransformClipError(
                f"No temporally continuous {self.num_frames}-frame clip remains "
                f"for {sample_name or '<unknown>'}"
            )

        if self.start_frame is not None:
            start = int(
                np.searchsorted(
                    available,
                    max(0, self.start_frame),
                    side="left",
                )
            )
            start = min(start, num_starts - 1)
            if not np.any(valid_starts == start):
                raise ValueError(
                    f"Requested clip start {available[start]} for "
                    f"{sample_name or '<unknown>'} crosses an invalid transform transition"
                )
        elif self.sample_mode == "head":
            start = int(valid_starts[0])
        elif self.sample_mode == "hash":
            payload = f"{self.sampling_seed}:clip:{sample_name}".encode("utf-8")
            selected = int.from_bytes(
                hashlib.sha256(payload).digest()[:8], "big"
            ) % len(valid_starts)
            start = int(valid_starts[selected])
        else:
            selected = int(torch.randint(0, len(valid_starts), (1,)).item())
            start = int(valid_starts[selected])

        indices = available[start : start + self.num_frames]
        if len(indices) < self.num_frames:
            padding = np.repeat(indices[-1:], self.num_frames - len(indices))
            indices = np.concatenate([indices, padding], axis=0)
        return indices, int(num_starts - len(valid_starts))

    @staticmethod
    def _selected_quality_max(
        values: np.ndarray,
        indices: np.ndarray,
    ) -> float:
        first = int(indices[0])
        last = int(indices[-1])
        if last <= first:
            return 0.0
        return float(np.max(values[first:last]))

    @staticmethod
    def _video_tensor(frames_rgb: np.ndarray, height: int, width: int) -> torch.Tensor:
        video = torch.from_numpy(np.ascontiguousarray(frames_rgb)).float() / 255.0
        video = video.permute(0, 3, 1, 2)
        if tuple(video.shape[-2:]) != (height, width):
            video = F.interpolate(
                video, size=(height, width), mode="bilinear", align_corners=False
            )
        return video.permute(1, 0, 2, 3).contiguous() * 2.0 - 1.0

    @staticmethod
    def _prompt(attributes) -> str:
        direction = _decode_attr(
            attributes.get("which_llm_description", "1")
        ).strip()
        description_key = (
            "llm_description2" if direction == "2" else "llm_description"
        )
        preferred = attributes.get(description_key, "")
        if _decode_attr(preferred).strip().lower() in {"", "none"}:
            preferred = attributes.get("description", "")
        return normalize_prompt(_decode_attr(preferred).strip())

    def _load_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Load one episode and choose a temporally valid clip online."""
        video_reader = VideoReader(str(sample["video"]), ctx=cpu(0))
        if len(video_reader) == 0:
            raise ValueError(f"Empty EgoDex video: {sample['video']}")
        video_fps = float(video_reader.get_avg_fps())

        h5py = _require_h5py()
        with h5py.File(sample["hdf5"], "r") as hdf5_file:
            transforms = hdf5_file["transforms"]
            if "camera" not in transforms:
                raise KeyError(f"camera transform missing from {sample['hdf5']}")
            available_joint_names = [
                name for name in self.action_joint_names if name in transforms
            ]
            lengths = [len(video_reader), int(transforms["camera"].shape[0])]
            lengths.extend(int(transforms[name].shape[0]) for name in available_joint_names)
            total_frames = min(lengths)

            confidence_group = hdf5_file.get("confidences")
            benchmark_indices = sample.get("benchmark_source_frame_indices")
            quality = None
            rejected_start_count = 0
            sampling_temporal_bin = -1
            camera_all = np.asarray(
                transforms["camera"][:total_frames],
                dtype=np.float32,
            )
            joint_all = {
                name: np.asarray(
                    transforms[name][:total_frames],
                    dtype=np.float32,
                )
                for name in available_joint_names
            }
            confidence_all = {}
            if confidence_group is not None:
                confidence_all = {
                    name: np.asarray(
                        confidence_group[name][:total_frames],
                        dtype=np.float32,
                    )
                    for name in available_joint_names
                    if name in confidence_group
                }

            if benchmark_indices is None:
                transition_valid = None
                if self.filter_transform_jumps:
                    quality = compute_transform_transition_quality(
                        camera_all,
                        joint_all,
                        confidences=confidence_all,
                        min_joint_confidence=self.min_joint_confidence,
                        thresholds=self.transform_jump_thresholds,
                    )
                    transition_valid = quality.valid
                if (self.sampling_strategy == "episode_cycle"
                        and self.sample_mode == "random" and self.start_frame is None):
                    available = self._available_frame_indices(total_frames, video_fps)
                    stride = int(available[1] - available[0]) if self.num_frames > 1 else 1
                    source_span = (self.num_frames - 1) * stride + 1
                    starts = valid_source_starts(total_frames, source_span, transition_valid)
                    if not starts.size:
                        raise NoValidTransformClipError(f"No valid training window for {sample['name']}")
                    start, sampling_temporal_bin = select_clip_start(
                        starts, source_span, episode_id=sample["name"],
                        visit=int(sample.get("sampling_visit", 0)), seed=self.sampling_seed,
                        temporal_bins=self.temporal_bins,
                    )
                    rejected_start_count = total_frames - source_span + 1 - len(starts)
                    indices = start + stride * np.arange(self.num_frames, dtype=np.int64)
                    indices = self._augment_frame_stride(indices, total_frames, valid_starts=starts)
                else:
                    indices, rejected_start_count = self._frame_indices(
                        total_frames, video_fps, transition_valid=transition_valid,
                        sample_name=sample["name"],
                    )
                    indices = self._augment_frame_stride(
                        indices, total_frames, transition_valid=transition_valid,
                    )
            else:
                indices = np.asarray(benchmark_indices, dtype=np.int64)
                if indices.shape != (self.num_frames,):
                    raise ValueError(
                        f"Benchmark indices for {sample['name']} have shape "
                        f"{indices.shape}; expected {(self.num_frames,)}"
                    )
                if np.any(indices < 0) or np.any(indices >= total_frames):
                    raise IndexError(
                        f"Benchmark indices for {sample['name']} fall outside "
                        f"[0, {total_frames})"
                    )
                if np.any(np.diff(indices) <= 0):
                    raise ValueError(
                        f"Benchmark indices for {sample['name']} must be "
                        "strictly increasing"
                    )
                expected_fps = float(sample["benchmark_source_fps"])
                if not np.isclose(
                    video_fps,
                    expected_fps,
                    rtol=0.0,
                    atol=1e-3,
                ):
                    raise ValueError(
                        f"Source FPS changed for {sample['name']}: "
                        f"{video_fps} vs {expected_fps}"
                    )
                if self.filter_transform_jumps:
                    quality = compute_transform_transition_quality(
                        camera_all,
                        joint_all,
                        confidences=confidence_all,
                        min_joint_confidence=self.min_joint_confidence,
                        thresholds=self.transform_jump_thresholds,
                    )
                    first, last = int(indices[0]), int(indices[-1])
                    if not np.all(quality.valid[first:last]):
                        bad = np.flatnonzero(~quality.valid[first:last]) + first
                        raise ValueError(
                            f"Frozen benchmark clip {sample['name']} crosses "
                            f"invalid transitions: {bad[:8].tolist()}"
                        )
            camera_transforms_world = camera_all[indices]
            joint_transforms_world = {
                name: values[indices] for name, values in joint_all.items()
            }
            confidences = {
                name: values[indices]
                for name, values in confidence_all.items()
            }
            intrinsic = np.asarray(hdf5_file["camera"]["intrinsic"][:], dtype=np.float64)
            prompt = self._prompt(hdf5_file.attrs)

        first_frame = video_reader[0].asnumpy()
        source_height, source_width = first_frame.shape[:2]
        if getattr(self, "decoder_geometry_augmentation", False):
            from .decoder_geometry_augmentation import augment_decoder_geometry
            joint_transforms_world = augment_decoder_geometry(
                joint_transforms_world, camera_transforms_world, intrinsic,
                source_width=source_width, source_height=source_height,
                output_width=self.width, output_height=self.height,
                config=self.render_config,
            )
        output_intrinsic = intrinsic.copy()
        output_intrinsic[0] *= float(self.width) / float(source_width)
        output_intrinsic[1] *= float(self.height) / float(source_height)
        fixed_joint_transforms, transform_start_camera_from_world = (
            transforms_in_clip_start_camera(
                joint_transforms_world, camera_transforms_world
            )
        )
        action, action_mask = action_from_clip_start_transforms(
            fixed_joint_transforms,
            self.action_joint_names,
            include_rotation=self.action_include_rotation,
            position_scale=self.action_position_scale,
            confidences=confidences,
            min_confidence=self.min_joint_confidence,
        )
        camera_pose, camera_pose_mask = camera_pose_in_clip_start_camera(
            camera_transforms_world,
        )
        frame_steps = np.diff(indices)
        uniform_frame_stride = (
            int(frame_steps[0])
            if frame_steps.size and np.all(frame_steps == frame_steps[0])
            else -1
        )
        item: dict[str, Any] = {
            "prompt": prompt,
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
            "sample_name": sample["name"],
            "source_rgb_path": str(Path(sample["video"]).resolve()),
            "clip_start_frame": int(indices[0]),
            "source_frame_indices": torch.from_numpy(indices.copy()),
            "source_fps": float(video_fps),
            "source_frame_stride": uniform_frame_stride,
            "effective_fps": (
                float(video_fps) / uniform_frame_stride
                if uniform_frame_stride > 0
                else -1.0
            ),
            "clip_duration_seconds": (
                float(indices[-1] - indices[0]) / float(video_fps)
                if video_fps > 0
                else -1.0
            ),
            "coordinate_frame": "opencv_clip_start_camera",
            "transform_start_camera_from_world": torch.from_numpy(
                transform_start_camera_from_world
            ),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(action_mask),
            "camera_pose": torch.from_numpy(camera_pose),
            "camera_pose_mask": torch.from_numpy(camera_pose_mask),
            "camera_intrinsic": torch.from_numpy(output_intrinsic.astype(np.float32)),
            "transform_jump_filter_enabled": self.filter_transform_jumps,
            "transform_quality_rejected_start_count": rejected_start_count,
            "sampling_temporal_bin": sampling_temporal_bin,
        }
        if quality is not None:
            item.update(
                {
                    "transform_quality_max_camera_translation_step_m": (
                        self._selected_quality_max(
                            quality.camera_translation_m,
                            indices,
                        )
                    ),
                    "transform_quality_max_camera_rotation_step_deg": (
                        self._selected_quality_max(
                            quality.camera_rotation_deg,
                            indices,
                        )
                    ),
                    "transform_quality_max_joint_translation_step_m": (
                        self._selected_quality_max(
                            quality.max_joint_translation_m,
                            indices,
                        )
                    ),
                }
            )
        if "posegrid" in self.modalities:
            posegrid_output = render_posegrid_clip(
                joint_transforms_world,
                camera_transforms_world,
                intrinsic,
                source_width=source_width,
                source_height=source_height,
                output_width=self.width,
                output_height=self.height,
                config=self.render_config,
                return_geometry_masks=self.posegrid_return_geometry_masks,
                geometry_mask_stride=self.posegrid_geometry_mask_stride,
            )
            if self.posegrid_return_geometry_masks:
                posegrid_bgr, geometry_masks = posegrid_output
                item["posegrid_geometry_masks"] = torch.from_numpy(geometry_masks)
            else:
                posegrid_bgr = posegrid_output
            item["posegrid"] = self._video_tensor(
                posegrid_bgr[..., ::-1], self.height, self.width
            )
        if "ego_view" in self.modalities:
            ego_view_bgr = render_ego_view_clip(
                joint_transforms_world,
                camera_transforms_world,
                intrinsic,
                source_width=source_width,
                source_height=source_height,
                output_width=self.width,
                output_height=self.height,
                config=self.ego_view_render_config,
            )
            item["ego_view"] = self._video_tensor(
                ego_view_bgr[..., ::-1], self.height, self.width
            )
        if "rgb" in self.modalities:
            rgb_frames = video_reader.get_batch(indices.tolist()).asnumpy()
            item["rgb"] = self._video_tensor(rgb_frames, self.height, self.width)
        return item

    def __getitem__(self, index: int) -> dict[str, Any] | SkippedEpisode:
        # Keep episode cycles free of replacements. The training loader refills
        # with the next scheduled valid episode instead of advancing this row.
        if getattr(self, "skip_invalid_episodes", False):
            sample = self._scheduled_sample(int(index))
            try:
                return self._load_sample(sample)
            except NoValidTransformClipError:
                return SkippedEpisode(sample["name"])
        attempts = (
            self.max_episode_resample_attempts
            if self.sample_mode != "head" or self.resample_invalid_episodes
            else 1
        )
        last_error = None
        for attempt in range(attempts):
            sample = self._scheduled_sample((int(index) + attempt) % len(self))
            try:
                return self._load_sample(sample)
            except NoValidTransformClipError as error:
                if attempts == 1:
                    raise
                last_error = error
        raise RuntimeError(
            f"Could not sample a continuous EgoDex clip after {attempts} episodes"
        ) from last_error


class EgoDexOnlineActionVideoDataset(EgoDexOnlinePosegridDataset):
    """Online action video dataset with an optional representation-neutral key.

    LoRA training may continue requesting the physical ``posegrid`` and
    ``ego_view`` modalities directly. Decoder experiments instead request one
    logical ``action_video`` modality and select its renderer with
    ``action_video_representation``. Only that renderer is executed.
    """

    SUPPORTED_ACTION_VIDEO_REPRESENTATIONS = ("posegrid", "ego_view")

    def __init__(
        self,
        *args,
        action_video_representation: str = "posegrid",
        modalities: list[str] | tuple[str, ...] = ("rgb", "posegrid", "action"),
        **kwargs,
    ):
        representation = str(action_video_representation).strip().lower()
        if representation not in self.SUPPORTED_ACTION_VIDEO_REPRESENTATIONS:
            raise ValueError(
                "action_video_representation must be one of "
                f"{self.SUPPORTED_ACTION_VIDEO_REPRESENTATIONS}, got "
                f"'{action_video_representation}'"
            )

        requested_modalities = tuple(str(modality) for modality in modalities)
        self.action_video_representation = representation
        self._action_video_alias_requested = "action_video" in requested_modalities
        self._keep_physical_action_video = representation in requested_modalities

        physical_modalities: list[str] = []
        for modality in requested_modalities:
            physical = representation if modality == "action_video" else modality
            if physical not in physical_modalities:
                physical_modalities.append(physical)
        super().__init__(*args, modalities=tuple(physical_modalities), **kwargs)

    def _load_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        item = super()._load_sample(sample)
        if self._action_video_alias_requested:
            item["action_video"] = item[self.action_video_representation]
            item["action_video_representation"] = self.action_video_representation
            if not self._keep_physical_action_video:
                del item[self.action_video_representation]
        return item
