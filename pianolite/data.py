"""Chunked piano-video dataset with dense multitask labels.

Every dataset (PianoVid-R, PianoVAM, R3s) is stored as 15-second video chunks with one
annotation file per chunk and a CSV index; see `dataset/README.md` for the layout.

Each item is one chunk. Training draws `num_clips_per_chunk` random, non-overlapping
windows of `clip_len` frames; validation draws evenly spaced windows; a full sweep
(test, or note-level validation) strides windows over the whole chunk so that the
evaluator can stitch the predictions onto the recording timeline.

Labels are given for every window position, shape [T, 5, 88], rows
onset / key hold / offset / velocity / velocity mask. Onset and offset use triangular
soft targets (1.0 at the labeled frame, 0.5 at its neighbors); velocity is v / 127 and
is supervised only where the mask is 1 (exact onset frames). With fingering labels,
two rows are appended in training: the finger class (0 none, 1-10 finger, 255 ignore)
and its confidence.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnF
import torchvision.transforms.functional as F
from decord import VideoReader, bridge, cpu
from torch.utils.data import Dataset

bridge.set_bridge("torch")


def triangular_target(event_roll: np.ndarray, shoulder: float = 0.5) -> np.ndarray:
    """Soft target from a hard one-frame event roll: 1.0 at t, `shoulder` at t +- 1."""
    hit = (event_roll > 0).astype(np.float32)
    neighbour = np.zeros_like(hit)
    neighbour[1:] = hit[:-1]
    neighbour[:-1] = np.maximum(neighbour[:-1], hit[1:])
    return np.maximum(hit, shoulder * neighbour)


def finger_label_path(finger_dir: Path, chunk_path: Any) -> Path:
    """Fingering file of a chunk.

    Released layout: `finger_labels/<recording>/chunk_N.npz`, mirroring `videos/`.
    Flat layout (`<recording with / replaced by __>__chunk_N.npz`) is used as a fallback.
    """
    value = str(chunk_path).lstrip("./")
    for prefix in ("videos/", "videos_r/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    rel = Path(value).with_suffix(".npz")
    nested = Path(finger_dir) / rel
    if nested.exists():
        return nested
    return Path(finger_dir) / (str(rel.with_suffix("")).replace("/", "__") + ".npz")


class PianoDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        dataset_csv: str,
        split: str,
        num_clips_per_chunk: int = 1,
        val_num_clips_per_chunk: int = 8,
        clip_len: int = 25,
        grayscale: bool = True,
        use_augmentation: bool = True,
        spatial_augmentation: bool = True,
        spatial_augmentation_strength: float = 3.0,
        input_width_resize: Optional[int] = 792,
        input_width_pad: int = 9,
        finger_label_dir: Optional[str] = None,
        full_sweep: bool = False,
        dense_eval_stride: Optional[int] = None,
        seed: int = 2026,
    ):
        split = split.lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unsupported split: {split}")
        if clip_len <= 0 or clip_len % 2 == 0:
            raise ValueError(f"clip_len must be a positive odd number, got {clip_len}")
        self.data_root = Path(data_root)
        self.split = split
        table = pd.read_csv(dataset_csv)
        missing = {"split", "chunk_path", "annotation_path"} - set(table.columns)
        if missing:
            raise ValueError(f"dataset CSV is missing columns: {sorted(missing)}")
        self.dataset = table[table["split"] == split].reset_index(drop=True)
        if len(self.dataset) == 0:
            print(f"[PianoDataset] no rows for split '{split}' in {dataset_csv}")

        self.num_clips = int(num_clips_per_chunk)
        self.val_num_clips = int(val_num_clips_per_chunk)
        self.clip_len = int(clip_len)
        self.radius = self.clip_len // 2
        self.grayscale = bool(grayscale)
        self.use_augmentation = bool(use_augmentation)
        # Width normalization: resize the 800-px keyboard to 88 x 9 = 792 px and pad 9 px
        # on each side, so each 9-px column is one key and the two end columns are padding.
        self.input_width_resize = None if input_width_resize is None else int(input_width_resize)
        self.input_width_pad = int(input_width_pad)
        self.full_sweep = bool(full_sweep)
        self.dense_eval_stride = max(1, self.clip_len - 4) if dense_eval_stride is None else int(dense_eval_stride)
        if not 1 <= self.dense_eval_stride <= self.clip_len:
            raise ValueError(f"dense_eval_stride must be in [1, clip_len], got {self.dense_eval_stride}")

        self.finger_label_dir = Path(finger_label_dir) if finger_label_dir else None
        if self.finger_label_dir is not None:
            if not self.finger_label_dir.is_dir():
                raise FileNotFoundError(f"finger_label_dir does not exist: {self.finger_label_dir}")
            chunk_paths = self.dataset["chunk_path"].tolist()
            found = sum(finger_label_path(self.finger_label_dir, p).exists() for p in chunk_paths)
            print(f"[PianoDataset] fingering labels [{split}]: {found}/{len(chunk_paths)} chunks")
            if split == "train" and not found:
                raise RuntimeError("no training chunks match finger_label_dir")

        self.base_seed = int(seed)
        self.current_epoch = 0
        self.augment = ClipAugment()
        self.spatial_augment = SpatialClipAugment(spatial_augmentation_strength) if spatial_augmentation else None

    def set_epoch(self, epoch: int):
        """Training windows change with the epoch; validation and test windows are fixed."""
        self.current_epoch = int(epoch)

    def __len__(self):
        return len(self.dataset)

    def _seed(self, idx: int) -> int:
        return self.base_seed + (self.current_epoch * 1000003 if self.split == "train" else 0) + idx

    def __getitem__(self, idx):
        row = self.dataset.iloc[idx]
        chunk_path = self.data_root / row["chunk_path"]
        annotation_path = self.data_root / row["annotation_path"]
        if not chunk_path.exists() or not annotation_path.exists():
            print(f"[PianoDataset] missing file: {chunk_path} or {annotation_path}")
            return None
        rng = random.Random(self._seed(idx))
        torch_gen = torch.Generator().manual_seed(self._seed(idx))

        vr = VideoReader(str(chunk_path), ctx=cpu(0))
        with np.load(annotation_path, allow_pickle=True) as ann:
            frame_roll = (ann["frame_roll"] > 0).astype(np.float32)
            onset = triangular_target(ann["onset_roll"])
            offset = triangular_target(ann["offset_roll"])
            velocity = ann["velocity_roll"].astype(np.float32) / 127.0
            velocity_mask = (ann["velocity_mask"] > 0).astype(np.float32)

        finger_roll = finger_in = None
        if self.finger_label_dir is not None and self.split == "train":
            path = finger_label_path(self.finger_label_dir, row["chunk_path"])
            if path.exists():
                with np.load(path) as z:
                    finger_roll = z["finger_roll"].astype(np.uint8)
                    finger_in = z["finger_in"].astype(np.uint8) if "finger_in" in z.files else np.zeros_like(finger_roll)

        valid_len = min(len(vr), frame_roll.shape[0], onset.shape[0], offset.shape[0],
                        velocity.shape[0], velocity_mask.shape[0])
        if finger_roll is not None:
            valid_len = min(valid_len, finger_roll.shape[0], finger_in.shape[0])
        pool = list(range(self.radius, valid_len - self.radius))
        if not pool:
            return None

        if self.split == "test" or self.full_sweep:
            centers = list(range(pool[0], pool[-1] + 1, self.dense_eval_stride))
            if centers[-1] != pool[-1]:
                centers.append(pool[-1])            # keep the chunk tail covered
        elif self.split == "val":
            centers = self._fixed_nonoverlap(pool, self.val_num_clips)
        else:
            centers = self._random_nonoverlap(pool, self.num_clips, rng)
        if not centers:
            return None

        windows = [list(range(c - self.radius, c + self.radius + 1)) for c in centers]
        needed = sorted({f for w in windows for f in w})
        position = {f: i for i, f in enumerate(needed)}
        frames = vr.get_batch(needed).permute(0, 3, 1, 2).to(torch.float32).mul_(1.0 / 255.0)
        if self.grayscale:
            frames = F.rgb_to_grayscale(frames, num_output_channels=1)
        frames = self._normalize_width(frames)

        clips, labels = [], []
        for window in windows:
            labels.append(torch.from_numpy(self._dense_label(window, onset, frame_roll, offset, velocity,
                                                              velocity_mask, finger_roll, finger_in)))
            clip = frames[[position[i] for i in window]]                 # [T, C, H, W]
            if self.split == "train" and self.use_augmentation:
                clip = self.augment(clip, rng, torch_gen)
                if self.spatial_augment is not None:
                    clip = self.spatial_augment(clip, rng)
            clips.append(clip)
        return torch.stack(clips), torch.stack(labels), centers

    def _dense_label(self, window, onset, frame_roll, offset, velocity, velocity_mask,
                     finger_roll, finger_in) -> np.ndarray:
        lo, hi = window[0], window[-1] + 1
        label = np.stack([onset[lo:hi], frame_roll[lo:hi], offset[lo:hi],
                          velocity[lo:hi], velocity_mask[lo:hi]], axis=1).astype(np.float32)
        if self.finger_label_dir is not None and self.split == "train":
            finger = np.full((len(window), 88), 255.0, dtype=np.float32)
            confidence = np.zeros((len(window), 88), dtype=np.float32)
            if finger_roll is not None:
                usable = min(hi, finger_roll.shape[0])
                if usable > lo:
                    finger[: usable - lo] = finger_roll[lo:usable]
                    usable_in = min(usable, finger_in.shape[0])
                    confidence[: usable_in - lo] = finger_in[lo:usable_in]
            label = np.concatenate([label, finger[:, None], confidence[:, None]], axis=1)
        return label

    def _normalize_width(self, frames: torch.Tensor) -> torch.Tensor:
        if self.input_width_resize is not None and frames.shape[-1] != self.input_width_resize:
            frames = F.resize(frames, [int(frames.shape[-2]), self.input_width_resize], antialias=True)
        if self.input_width_pad > 0:
            frames = nnF.pad(frames, (self.input_width_pad, self.input_width_pad), mode="constant", value=0.0)
        return frames

    def get_record_meta(self, idx: int) -> dict:
        """Recording id, absolute start frame, fps and event file of chunk `idx`, used to
        stitch chunk predictions onto the recording timeline for note-level evaluation."""
        row = self.dataset.iloc[idx]
        meta = {"chunk_path": str(row["chunk_path"]), "annotation_path": str(row["annotation_path"])}
        for key, cast in (("record_time", str), ("start_frame", int), ("fps", float), ("event_path", str)):
            if key in self.dataset.columns and not pd.isna(row[key]):
                meta[key] = cast(row[key])
        # optional: start frame of the chunk on the timeline of the event file, when the
        # video chunk was cut at a slightly different frame
        if "label_start_frame" in self.dataset.columns and not pd.isna(row["label_start_frame"]):
            meta["start_frame"] = int(row["label_start_frame"])
        if "record_time" not in meta or "start_frame" not in meta:
            with np.load(self.data_root / row["annotation_path"], allow_pickle=True) as ann:
                for key, cast in (("record_time", str), ("start_frame", int), ("fps", float)):
                    if key in ann:
                        meta.setdefault(key, cast(ann[key]))
        return meta

    def _can_add(self, candidate: int, selected: list) -> bool:
        return all(abs(candidate - s) >= self.clip_len for s in selected)

    def _random_nonoverlap(self, centers: list, max_clips: int, rng: random.Random) -> list:
        candidates = centers.copy()
        rng.shuffle(candidates)
        selected = []
        for c in candidates:
            if self._can_add(c, selected):
                selected.append(c)
                if len(selected) == max_clips:
                    break
        return selected

    def _fixed_nonoverlap(self, centers: list, max_clips: int) -> list:
        ordered = []
        for c in centers:
            if self._can_add(c, ordered):
                ordered.append(c)
        if len(ordered) <= max_clips:
            return ordered
        return [ordered[i] for i in np.linspace(0, len(ordered) - 1, num=max_clips, dtype=int)]


def collate_clips(batch):
    """Flatten a batch of chunks into a batch of windows."""
    valid = [b for b in batch if b is not None]
    if not valid:
        return torch.empty(0), torch.empty(0), None
    frames, labels, _ = zip(*valid)
    return torch.cat(frames), torch.cat(labels), None


class ClipAugment:
    """Photometric augmentation, sampled once per clip: brightness and contrast up to
    +-50% and Gaussian noise (sigma 0.02), each with probability 0.7."""

    def __init__(self):
        self.prob, self.max_delta, self.noise_std = 0.7, 0.5, 0.02

    def __call__(self, clip: torch.Tensor, rng: random.Random, torch_gen: torch.Generator) -> torch.Tensor:
        x = clip
        if rng.random() < self.prob:
            x = x * (1 + rng.uniform(-self.max_delta, self.max_delta))
        if rng.random() < self.prob:
            factor = 1 + rng.uniform(-self.max_delta, self.max_delta)
            mean = x.mean(dim=(0, 2, 3), keepdim=True)
            x = (x - mean) * factor + mean
        if rng.random() < self.prob:
            x = x + torch.randn(x.shape, generator=torch_gen, dtype=x.dtype) * self.noise_std
        return x.clamp_(0.0, 1.0)


class SpatialClipAugment:
    """Geometric augmentation, sampled once per clip and applied to all of its frames.

    At strength 3 (paper recipe): horizontal shifts up to 6 px and vertical shifts up to
    12 px (probability 0.5 each), rotations up to 3 degrees (0.3), and random erasing of
    up to two rectangles (0.5). A key is 9 px wide, so the shifts move the
    keyboard out of register with the key-aligned columns.
    """

    def __init__(self, strength: float = 3.0):
        self.max_h_shift = int(round(2 * strength))
        self.max_v_shift = int(round(4 * strength))
        self.max_rotate_deg = 1.0 * strength
        self.erase_w, self.erase_h = (10, 80), (10, 60)

    @staticmethod
    def _shift(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
        """Zero-filled integer translation of [T, C, H, W]."""
        x = nnF.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
        H, W = x.shape[-2], x.shape[-1]
        return x[..., max(-dy, 0): H - max(dy, 0), max(-dx, 0): W - max(dx, 0)]

    def __call__(self, clip: torch.Tensor, rng: random.Random) -> torch.Tensor:
        x = clip
        dx = rng.randint(-self.max_h_shift, self.max_h_shift) if rng.random() < 0.5 else 0
        dy = rng.randint(-self.max_v_shift, self.max_v_shift) if rng.random() < 0.5 else 0
        if dx or dy:
            x = self._shift(x, dx, dy)
        if rng.random() < 0.3:
            x = F.rotate(x, rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
        if rng.random() < 0.5:
            x = x.clone()
            H, W = x.shape[-2], x.shape[-1]
            for _ in range(rng.randint(1, 2)):
                w, h = rng.randint(*self.erase_w), rng.randint(*self.erase_h)
                left, top = rng.randint(0, max(0, W - w)), rng.randint(0, max(0, H - h))
                x[..., top: top + h, left: left + w] = 0.0
        return x
