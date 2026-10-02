"""Note decoding from the four output heads.

`probs` is a contiguous [T, 4, 88] stream on the recording timeline in onset / key hold /
offset / velocity order; onset, key hold and offset are probabilities and velocity is the
regression output clipped to [0, 1].

A note starts at a strict rising edge of the onset probability above the onset threshold.
It ends at the first of: the offset probability crossing the note termination threshold,
onset and key hold both falling below it, a new onset on the same key, or the end of the
stream. MIDI velocity is read at the onset frame.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

NUM_KEYS = 88
MIDI_OFFSET = 21                     # MIDI note 21 (A0) is key index 0
ONSET, FRAME, OFFSET, VELOCITY = 0, 1, 2, 3


def rising_edges(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Strict crossing (> threshold); the frame before the stream counts as inactive."""
    active = probs > threshold
    previous = np.zeros_like(active)
    previous[1:] = active[:-1]
    return active & ~previous


def decode_onsets(onset_probs: np.ndarray, threshold: float, first_frame: int, fps: float) -> List[np.ndarray]:
    """[T, 88] onset probabilities -> per-key onset times in seconds."""
    if onset_probs.ndim != 2 or onset_probs.shape[1] != NUM_KEYS:
        raise ValueError(f"probs must be [T, {NUM_KEYS}], got {onset_probs.shape}")
    rising = rising_edges(onset_probs, threshold)
    times = (np.arange(onset_probs.shape[0], dtype=np.float64) + float(first_frame)) / fps
    return [times[rising[:, key]] for key in range(NUM_KEYS)]


def decode_notes(probs: np.ndarray, threshold: float, first_frame: int, fps: float,
                 termination_threshold: Optional[float] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (intervals [N, 2] in s, MIDI pitches [N], velocities [N] in MIDI units, decided [N]).

    `decided` is False for notes that the end of the stream terminated: their offset is
    not measurable and the offset-dependent metrics leave them out.
    `termination_threshold` defaults to the onset threshold.
    """
    if probs.ndim != 3 or probs.shape[1] != 4 or probs.shape[2] != NUM_KEYS:
        raise ValueError(f"probs must be [T, 4, {NUM_KEYS}], got {probs.shape}")
    num_frames = probs.shape[0]
    stop = float(threshold if termination_threshold is None else termination_threshold)
    active = probs[:, ONSET] > threshold
    rising = rising_edges(probs[:, ONSET], threshold)
    hold, release, velocity = probs[:, FRAME], probs[:, OFFSET], probs[:, VELOCITY]

    intervals, pitches, velocities, decided = [], [], [], []
    for key in range(NUM_KEYS):
        starts = np.flatnonzero(rising[:, key])
        if starts.size == 0:
            continue
        stops = np.flatnonzero((release[:, key] > stop) | (~active[:, key] & (hold[:, key] <= stop)))
        position = np.searchsorted(stops, starts, side="right")      # first stop strictly after the start
        ends = np.where(position < stops.size,
                        stops[np.minimum(position, max(stops.size - 1, 0))] if stops.size else num_frames,
                        num_frames)
        ends = np.minimum(ends, np.append(starts[1:], num_frames))    # a re-strike closes the previous note
        ends = np.maximum(ends, starts + 1)
        intervals.append(np.stack([(starts + first_frame) / fps, (ends + first_frame) / fps], axis=1))
        pitches.append(np.full(starts.size, key + MIDI_OFFSET, dtype=np.float64))
        velocities.append(np.clip(velocity[starts, key].astype(np.float64), 0.0, 1.0) * 127.0)
        decided.append(ends < num_frames)

    if not intervals:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    return (np.concatenate(intervals), np.concatenate(pitches),
            np.concatenate(velocities), np.concatenate(decided))
