"""Fingering evaluation.

    python -m pianolite.fingering --config configs/pianovid_r/pianolite_joint.yml --weights last.pth \
        --threshold 0.70 --termination-threshold 0.70

Finger codes: 0 background, 1-5 left thumb..little finger, 6-10 right thumb..little
finger, 255 unknown. hand = (code - 1) // 5, finger in hand = (code - 1) % 5 + 1.

* Finger / Hand accuracy are computed at every labeled onset (frame and key with a
  fingering label 1-10), given the reference onset, so they do not depend on whether the
  onset is detected. The prediction is the arg-max over the ten finger classes.
* +Finger50 / +Hand50 are note F1 scores (onset within 50 ms) in which a matched note
  counts only if the finger / hand read at its predicted onset is also correct; a wrong
  finger counts as a false positive and a false negative. Reference notes without a
  fingering label are excluded together with their matches.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from .decode import MIDI_OFFSET, decode_notes
from .evaluate import (_match_notes_per_key, contiguous_runs, load_checkpoint, load_reference_notes,
                       predict_recordings, prf, reference_in_span)
from .model import build_model


def finger_tag(chunk_path: str) -> str:
    p = str(chunk_path)
    if p.startswith("videos_r/"):
        p = p[len("videos_r/"):]
    return str(Path(p).with_suffix("")).replace("/", "__")


class RecordingFingerRolls:
    """Reference finger roll [n_frames, 88] per recording, assembled from the per-chunk files."""

    def __init__(self, dataset_csv: str, finger_dir: str):
        table = pd.read_csv(dataset_csv)
        self.by_record = {k: g.sort_values("start_frame") for k, g in table.groupby("record_time")}
        self.finger_dir = Path(finger_dir)
        self._cache: Dict[str, np.ndarray] = {}

    def get(self, record: str) -> Optional[np.ndarray]:
        if record in self._cache:
            return self._cache[record]
        chunks = self.by_record.get(record)
        if chunks is None:
            return None
        n = int((chunks["start_frame"] + chunks["num_frames"]).max())
        roll = np.full((n, 88), 255, dtype=np.uint8)
        for _, row in chunks.iterrows():
            path = self.finger_dir / f"{finger_tag(row['chunk_path'])}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                chunk_roll = z["finger_roll"].astype(np.uint8)
            s = int(row["start_frame"])
            e = min(s + chunk_roll.shape[0], n)
            segment = roll[s:e]
            fill = segment == 255           # overlapping chunks: the first labeled occurrence is kept
            segment[fill] = chunk_roll[: e - s][fill]
        self._cache[record] = roll
        return roll


def reference_fingers(roll: Optional[np.ndarray], onsets_s: np.ndarray, pitches: np.ndarray,
                      fps: float, radius: int = 1) -> np.ndarray:
    """Finger code (1-10) of each reference note, read at its onset frame (searching +- radius
    frames); 0 if unlabeled."""
    out = np.zeros(len(onsets_s), dtype=np.int64)
    if roll is None:
        return out
    for i, (t, p) in enumerate(zip(onsets_s, pitches)):
        key, frame = int(round(float(p))) - MIDI_OFFSET, int(round(float(t) * fps))
        for d in [0] + [s * r for r in range(1, radius + 1) for s in (-1, 1)]:
            f = frame + d
            if 0 <= f < roll.shape[0] and 0 <= key < 88 and 1 <= roll[f, key] <= 10:
                out[i] = int(roll[f, key])
                break
    return out


def predicted_fingers(finger_probs: np.ndarray, intervals: np.ndarray, pitches: np.ndarray,
                      first_frame: int, fps: float):
    """Finger (1-10) and its probability at each decoded note's onset frame and key."""
    fingers = np.zeros(len(pitches), dtype=np.int64)
    probs = np.zeros(len(pitches))
    for i in range(len(pitches)):
        key = int(round(float(pitches[i]))) - MIDI_OFFSET
        f = int(np.clip(int(round(float(intervals[i, 0]) * fps)) - first_frame, 0, finger_probs.shape[0] - 1))
        p = finger_probs[f, key, 1:]
        fingers[i] = int(p.argmax()) + 1
        probs[i] = float(p.max())
    return fingers, probs


def joint_counts(pairs: np.ndarray, n_ref: int, n_est: int, ref_finger: np.ndarray, est_finger: np.ndarray) -> dict:
    labeled = ref_finger > 0
    n_ref_labeled = int(labeled.sum())
    out = {"onset": (len(pairs), n_est - len(pairs), n_ref - len(pairs))}
    if len(pairs) == 0:
        out["finger"] = out["hand"] = (0, n_est, n_ref_labeled)
        return out
    keep = labeled[pairs[:, 0]]
    pr, pe = pairs[keep, 0], pairs[keep, 1]
    n_est_labeled = n_est - int((~keep).sum())
    for name, ok in (("finger", est_finger[pe] == ref_finger[pr]),
                     ("hand", (est_finger[pe] - 1) // 5 == (ref_finger[pr] - 1) // 5)):
        out[name] = (int(ok.sum()), n_est_labeled - int(ok.sum()), n_ref_labeled - int(ok.sum()))
    return out


def evaluate_fingering(runs, rolls: RecordingFingerRolls, threshold: float, termination: float) -> dict:
    accuracy = {"finger": [0, 0], "hand": [0, 0]}                     # [correct, total], pooled over cells
    counts: Dict[str, Dict[str, list]] = {}
    for run in runs:
        record, fps, first, probs, fprobs = run["recording"], run["fps"], run["first_frame"], run["probs"], run["fingers"]
        roll = rolls.get(record)
        if roll is not None:                                         # conditional accuracy at labeled onset cells
            span = roll[first:first + len(probs)]
            frames, keys = np.nonzero((span >= 1) & (span <= 10))
            if frames.size:
                ref = span[frames, keys].astype(np.int64)
                pred = fprobs[frames, keys, 1:].argmax(-1) + 1
                for name, ok in (("finger", pred == ref), ("hand", (pred - 1) // 5 == (ref - 1) // 5)):
                    accuracy[name][0] += int(ok.sum())
                    accuracy[name][1] += int(ok.size)
        reference = reference_in_span(load_reference_notes(run["event_path"]), first, len(probs), fps)
        est_iv, est_pitch, _, _ = decode_notes(probs, threshold, first, fps, termination)
        est_finger, _ = predicted_fingers(fprobs, est_iv, est_pitch, first, fps)
        ref_finger = reference_fingers(roll, reference[0][:, 0], reference[1], fps)
        pairs = (_match_notes_per_key(reference[0], reference[1], est_iv, est_pitch, 0.05, False)
                 if len(reference[1]) and len(est_pitch) else np.zeros((0, 2), dtype=int))
        rec = counts.setdefault(record, {"onset": [0, 0, 0], "finger": [0, 0, 0], "hand": [0, 0, 0]})
        for name, c in joint_counts(pairs, len(reference[1]), len(est_pitch), ref_finger, est_finger).items():
            for i in range(3):
                rec[name][i] += c[i]
    result = {f"{k.capitalize()} acc": v[0] / max(v[1], 1) for k, v in accuracy.items()}
    result["labeled onsets"] = accuracy["finger"][1]
    for name, label in (("onset", "On50"), ("finger", "+Finger50"), ("hand", "+Hand50")):
        result[label] = float(np.mean([prf(*c[name])[2] for c in counts.values()])) if counts else 0.0
    return result


def main():
    from .train import build_dataset, load_config

    parser = argparse.ArgumentParser(description="Fingering evaluation of a jointly trained PianoLite checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--threshold", type=float, required=True, help="onset threshold selected on validation")
    parser.add_argument("--termination-threshold", type=float, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["dataset"]
    if not data_cfg.get("finger_label_dir"):
        raise SystemExit("dataset.finger_label_dir must point to the fingering labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(config["model"]).to(device)
    load_checkpoint(net, args.weights)
    if net.finger_head is None:
        raise SystemExit("this checkpoint has no fingering head")
    dataset = build_dataset({**data_cfg, "use_augmentation": False}, args.split,
                            int(config["training"].get("seed", 2026)), finger_label_dir=None)
    runs = contiguous_runs(predict_recordings(net, dataset, device, args.num_workers, with_fingers=True), dataset.data_root)
    rolls = RecordingFingerRolls(str(Path(dataset.data_root) / (data_cfg.get("csv_path") or "dataset.csv")),
                                 str(Path(dataset.data_root) / data_cfg["finger_label_dir"]))
    result = evaluate_fingering(runs, rolls, args.threshold, args.termination_threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
