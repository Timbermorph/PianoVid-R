"""Recording-level transcription evaluation.

    # PianoVid-R: select thresholds on validation, report test with the same thresholds
    python -m pianolite.evaluate --config configs/pianovid_r/pianolite_joint.yml --weights last.pth

    # transfer: reuse the source model's thresholds, score the target test split
    python -m pianolite.evaluate --config configs/transfer/pianovid_r_to_pianovam.yml \
        --weights last.pth --threshold 0.70 --termination-threshold 0.70 --skip-val

Protocol. The model sweeps each recording in overlapping windows; window predictions are
averaged on the recording timeline. On validation, the onset threshold is selected by
On50 over 0.30:0.80:0.05 and then the note termination threshold by +Off50 over
0.2:0.9:0.1; the test split reuses both. Scores are mir_eval note F1 per recording,
macro-averaged over recordings (a recording's contiguous runs are pooled first):

    Frame       60 Hz multipitch F1 of the decoded notes
    On50/On100  onset within 50 / 100 ms
    +Off        offset (physical key release) within the same tolerance as the onset
    +Vel        MIDI velocity within 0.1 after mir_eval's normalization and rescaling

Reference notes are read from the continuous-time event TSV of each recording
(onset, key_offset, frame_offset, note, velocity).
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from mir_eval import transcription
from mir_eval.util import match_events
from torch.utils.data import DataLoader, Dataset

from .decode import FRAME, MIDI_OFFSET, NUM_KEYS, ONSET, VELOCITY, decode_notes, decode_onsets
from .model import build_model

TOLERANCES = (0.05, 0.10)
FRAME_GRID_FPS = 60.0
VELOCITY_TOLERANCE = 0.1
ONSET_SWEEP = "0.30:0.80:0.05"
TERMINATION_SWEEP = "0.2:0.9:0.1"
COLUMNS = ("Frame", "On50", "On100", "+Off50", "+Off100", "+Vel50", "+Vel100", "+Off+Vel50", "+Off+Vel100")


def parse_sweep(spec: str) -> List[float]:
    low, high, step = (float(v) for v in spec.split(":"))
    values, current = [], low
    while current <= high + 1e-9:
        values.append(round(current, 4))
        current += step
    return values


# ----------------------------------------------------------------------------- inference

class _Indexed(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        return idx, self.base[idx]


def _collate(batch):
    frames, metas = [], []
    for idx, sample in batch:
        if sample is None:
            continue
        clips, _labels, centers = sample
        frames.append(clips)
        metas.extend((int(idx), int(c)) for c in centers)
    return (torch.cat(frames), metas) if frames else (torch.empty(0), [])


@torch.no_grad()
def predict_recordings(net, dataset, device, num_workers: int = 4, max_clips_per_forward: int = 32,
                       amp_dtype=torch.bfloat16, with_fingers: bool = False):
    """Run the model over every chunk of `dataset` (full sweep) and stitch the window
    predictions onto each recording's frame axis, averaging overlaps.

    Returns {recording: {"frames": {absolute_frame: [4, 88] (+ [88, 11] finger probs)}, "meta": {...}}}.
    """
    net.eval()
    dataset.full_sweep = True
    loader = DataLoader(_Indexed(dataset), batch_size=1, shuffle=False, num_workers=num_workers,
                        pin_memory=True, collate_fn=_collate)
    radius = dataset.radius
    sums: Dict[str, Dict[int, np.ndarray]] = {}
    finger_sums: Dict[str, Dict[int, np.ndarray]] = {}
    counts: Dict[str, Dict[int, int]] = {}
    metas: Dict[str, dict] = {}
    meta_cache: Dict[int, dict] = {}
    use_amp = device.type == "cuda"
    for x, positions in loader:
        if x.numel() == 0:
            continue
        x = x.to(device, non_blocking=True)
        outputs, finger_outputs = [], []
        for start in range(0, x.size(0), max_clips_per_forward):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = net(x[start:start + max_clips_per_forward]).float()       # [B, T, 4, 88]
            probs = logits.clone()
            probs[:, :, :VELOCITY] = logits[:, :, :VELOCITY].sigmoid()
            probs[:, :, VELOCITY] = logits[:, :, VELOCITY].clamp(0.0, 1.0)   # velocity is a regression output
            outputs.append(probs.cpu().numpy())
            if with_fingers:
                finger_outputs.append(net.last_finger_logits.float().softmax(-1).cpu().numpy())   # [B, T, 88, 11]
        probs = np.concatenate(outputs)
        fingers = np.concatenate(finger_outputs) if with_fingers else None
        for row, (position, center) in enumerate(positions):
            meta = meta_cache.get(position) or meta_cache.setdefault(position, dataset.get_record_meta(position))
            record = str(meta.get("record_time", meta["chunk_path"]))
            metas.setdefault(record, meta)
            bucket, count = sums.setdefault(record, {}), counts.setdefault(record, {})
            fbucket = finger_sums.setdefault(record, {})
            first = int(meta.get("start_frame", 0)) + center - radius
            for offset in range(probs.shape[1]):
                frame = first + offset
                if frame in bucket:
                    bucket[frame] = bucket[frame] + probs[row, offset]
                    if with_fingers:
                        fbucket[frame] = fbucket[frame] + fingers[row, offset]
                    count[frame] += 1
                else:
                    bucket[frame] = probs[row, offset].astype(np.float32, copy=True)
                    if with_fingers:
                        fbucket[frame] = fingers[row, offset].astype(np.float32, copy=True)
                    count[frame] = 1
    out = {}
    for record, bucket in sums.items():
        for frame, c in counts[record].items():
            if c > 1:
                bucket[frame] = bucket[frame] / float(c)
                if with_fingers:
                    finger_sums[record][frame] = finger_sums[record][frame] / float(c)
        out[record] = {"frames": bucket, "fingers": finger_sums.get(record) if with_fingers else None,
                       "meta": metas[record]}
    if not out:
        raise ValueError("evaluation collected no frames")
    return out


def contiguous_runs(predictions: dict, data_root: str) -> List[dict]:
    """Split each recording into maximal runs of consecutive frames. Rising-edge decoding
    needs an unbroken stream; PianoVid-R recordings break where privacy filtering removed
    segments."""
    runs = []
    for record, item in predictions.items():
        meta = item["meta"]
        event_path = Path(meta["event_path"])
        if not event_path.is_absolute():
            event_path = Path(data_root) / event_path
        fps = float(meta.get("fps", 25.0))
        order = sorted(item["frames"])
        segments, current = [], [order[0]]
        for frame in order[1:]:
            if frame == current[-1] + 1:
                current.append(frame)
            else:
                segments.append(current)
                current = [frame]
        segments.append(current)
        for seg in segments:
            run = {"recording": record, "name": event_path.stem, "event_path": str(event_path), "fps": fps,
                   "first_frame": seg[0], "probs": np.stack([item["frames"][f] for f in seg])}
            if item.get("fingers"):
                run["fingers"] = np.stack([item["fingers"][f] for f in seg])
            runs.append(run)
    return runs


# ----------------------------------------------------------------------------- references

@functools.lru_cache(maxsize=256)
def load_reference_notes(tsv_path: str):
    """Per-key notes (onset, key_offset, midi, velocity) from an event TSV. The physical
    key release (key_offset) is the offset reference, not the pedal-aware frame_offset."""
    per_key = [[] for _ in range(NUM_KEYS)]
    with open(tsv_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < 5:
                continue
            onset, key_offset, midi, velocity = float(f[0]), float(f[1]), int(f[3]), float(f[4])
            if 0 <= midi - MIDI_OFFSET < NUM_KEYS and key_offset >= onset:
                per_key[midi - MIDI_OFFSET].append((onset, key_offset, midi, velocity))
    return tuple(tuple(sorted(notes)) for notes in per_key)


@functools.lru_cache(maxsize=256)
def load_reference_onsets(tsv_path: str):
    """Per-key onset times from an event TSV (all notes, as the onset evaluator reads them)."""
    per_key = [[] for _ in range(NUM_KEYS)]
    with open(tsv_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) >= 4 and 0 <= int(f[3]) - MIDI_OFFSET < NUM_KEYS:
                per_key[int(f[3]) - MIDI_OFFSET].append(float(f[0]))
    return tuple(tuple(sorted(t)) for t in per_key)


def onsets_in_span(reference, first_frame: int, num_frames: int, fps: float) -> List[np.ndarray]:
    half = 0.5 / fps
    start, end = first_frame / fps - half, (first_frame + num_frames - 1) / fps + half
    out = []
    for times in reference:
        arr = np.asarray(times, dtype=np.float64)
        out.append(arr[(arr >= start) & (arr <= end)] if arr.size else arr)
    return out


def reference_in_span(reference, first_frame: int, num_frames: int, fps: float):
    """Reference notes whose onset falls in the evaluated span (half a frame of margin at
    each end). `decided` marks notes whose key release also falls inside the span."""
    half = 0.5 / fps
    start, end = first_frame / fps - half, (first_frame + num_frames - 1) / fps + half
    span_end = (first_frame + num_frames) / fps
    intervals, pitches, velocities, decided = [], [], [], []
    for notes in reference:
        for onset, key_offset, midi, velocity in notes:
            if start <= onset <= end:
                intervals.append((onset, max(key_offset, onset + 1e-6)))
                pitches.append(midi)
                velocities.append(velocity)
                decided.append(key_offset < span_end)
    if not intervals:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
    return (np.asarray(intervals, np.float64), np.asarray(pitches, np.float64),
            np.asarray(velocities, np.float64), np.asarray(decided, bool))


# ----------------------------------------------------------------------------- metrics

def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def pool(rows: Sequence[dict]) -> dict:
    """Micro scores over all runs, and the macro average over recordings after pooling
    each recording's runs."""
    total = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    per_recording: Dict[str, List[int]] = {}
    for r in rows:
        acc = per_recording.setdefault(r["name"], [0, 0, 0])
        for i, k in enumerate(("tp", "fp", "fn")):
            acc[i] += r[k]
    recordings = {name: prf(*c)[2] for name, c in sorted(per_recording.items())}
    p, rec, f1 = prf(*total)
    return {"precision": p, "recall": rec, "f1": f1,
            "f1_macro": float(np.mean(list(recordings.values()))) if recordings else 0.0,
            "tp": total[0], "fp": total[1], "fn": total[2], "per_recording": recordings}


def onset_counts(reference_onsets: List[np.ndarray], estimate: List[np.ndarray], tolerance: float):
    tp = n_ref = n_est = 0
    for ref, est in zip(reference_onsets, estimate):
        n_ref += ref.size
        n_est += est.size
        if ref.size and est.size:
            tp += len(match_events(ref, est, tolerance))
    return tp, n_est - tp, n_ref - tp


def _midi_to_hz(midi):
    return 440.0 * np.power(2.0, (np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)


def _match_notes_per_key(ref_iv, ref_pitch, est_iv, est_pitch, tolerance, with_offset):
    """mir_eval note matching run per key (only equal pitches can match, so this is exact
    and avoids the dense n_ref x n_est matrices)."""
    kwargs = {"offset_ratio": 0.0, "offset_min_tolerance": tolerance} if with_offset else {"offset_ratio": None}
    ref_keys, est_keys = np.rint(ref_pitch).astype(int), np.rint(est_pitch).astype(int)
    pairs = []
    for key in np.intersect1d(np.unique(ref_keys), np.unique(est_keys)):
        ri, ei = np.flatnonzero(ref_keys == key), np.flatnonzero(est_keys == key)
        hz = _midi_to_hz([key])
        local = transcription.match_notes(ref_iv[ri], np.repeat(hz, ri.size), est_iv[ei], np.repeat(hz, ei.size),
                                          onset_tolerance=tolerance, **kwargs)
        if local:
            local = np.asarray(local, dtype=int)
            pairs.append(np.stack([ri[local[:, 0]], ei[local[:, 1]]], axis=1))
    return np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=int)


def _velocity_filter(matching, ref_vel, est_vel):
    """mir_eval's velocity test on an existing matching: reference velocities normalized
    to [0, 1], one global least-squares rescaling of the estimates, tolerance 0.1."""
    low, high = float(np.min(ref_vel)), float(np.max(ref_vel))
    reference = (ref_vel[matching[:, 0]] - low) / max(1.0, high - low)
    estimate = est_vel[matching[:, 1]]
    slope, intercept = np.linalg.lstsq(np.vstack([estimate, np.ones(estimate.size)]).T, reference, rcond=None)[0]
    return matching[np.abs(slope * estimate + intercept - reference) < VELOCITY_TOLERANCE]


def note_counts(reference, estimate, tolerance: float, with_offset: bool, with_velocity: bool):
    ref_iv, ref_pitch, ref_vel, ref_decided = reference
    est_iv, est_pitch, est_vel, est_decided = estimate
    if with_offset:      # offsets decided by a run boundary are dropped on both sides
        ref_iv, ref_pitch, ref_vel = ref_iv[ref_decided], ref_pitch[ref_decided], ref_vel[ref_decided]
        est_iv, est_pitch, est_vel = est_iv[est_decided], est_pitch[est_decided], est_vel[est_decided]
    n_ref, n_est = len(ref_iv), len(est_iv)
    if n_ref == 0 or n_est == 0:
        return 0, n_est, n_ref
    matching = _match_notes_per_key(ref_iv, ref_pitch, est_iv, est_pitch, tolerance, with_offset)
    if with_velocity and matching.size:
        matching = _velocity_filter(matching, ref_vel, est_vel)
    return len(matching), n_est - len(matching), n_ref - len(matching)


def rasterize(intervals: np.ndarray, pitches: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Paint notes onto a [len(times), 88] grid over [onset, offset)."""
    grid = np.zeros((times.size, NUM_KEYS), dtype=bool)
    if intervals.shape[0] == 0 or times.size == 0:
        return grid
    keys = np.rint(pitches).astype(int) - MIDI_OFFSET
    keep = (keys >= 0) & (keys < NUM_KEYS)
    keys = keys[keep]
    starts = np.clip(np.searchsorted(times, intervals[keep, 0], side="left"), 0, times.size)
    ends = np.clip(np.searchsorted(times, intervals[keep, 1], side="left"), 0, times.size)
    width = (times.size + 1) * NUM_KEYS
    depth = np.cumsum((np.bincount(starts * NUM_KEYS + keys, minlength=width)
                       - np.bincount(ends * NUM_KEYS + keys, minlength=width)).reshape(times.size + 1, NUM_KEYS), axis=0)
    return depth[:times.size] > 0


def _grid_counts(pred, ref):
    return int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())


def onset_sweep(runs: List[dict], thresholds: Sequence[float]) -> Dict[float, Dict[float, dict]]:
    """Onset-only scores for every threshold (cheap; used for threshold selection)."""
    prepared = []
    for run in runs:
        prepared.append((run, onsets_in_span(load_reference_onsets(run["event_path"]), run["first_frame"],
                                             len(run["probs"]), run["fps"])))
    out = {}
    for threshold in thresholds:
        out[threshold] = {}
        decoded = [(decode_onsets(run["probs"][:, ONSET], threshold, run["first_frame"], run["fps"]), ref, run["name"])
                   for run, ref in prepared]
        for tol in TOLERANCES:
            rows = [dict(zip(("tp", "fp", "fn"), onset_counts(ref, est, tol)), name=name) for est, ref, name in decoded]
            out[threshold][tol] = pool(rows)
    return out


def note_table(runs: List[dict], threshold: float, termination_threshold: Optional[float] = None) -> dict:
    """All nine columns at one operating point."""
    rows = {c: [] for c in COLUMNS}
    for run in runs:
        probs, first, fps = run["probs"], run["first_frame"], run["fps"]
        reference = reference_in_span(load_reference_notes(run["event_path"]), first, len(probs), fps)
        estimate = decode_notes(probs, threshold, first, fps, termination_threshold)
        for column, with_offset, with_velocity in (("On", False, False), ("+Off", True, False),
                                                   ("+Vel", False, True), ("+Off+Vel", True, True)):
            for tol in TOLERANCES:
                tp, fp, fn = note_counts(reference, estimate, tol, with_offset, with_velocity)
                rows[f"{column}{int(round(tol * 1000))}"].append({"tp": tp, "fp": fp, "fn": fn, "name": run["name"]})
        times = np.arange(first / fps, (first + len(probs)) / fps, 1.0 / FRAME_GRID_FPS)
        tp, fp, fn = _grid_counts(rasterize(estimate[0], estimate[1], times), rasterize(reference[0], reference[1], times))
        rows["Frame"].append({"tp": tp, "fp": fp, "fn": fn, "name": run["name"]})
    return {c: pool(r) for c, r in rows.items()}


def select_thresholds(runs: List[dict], onset_sweep_spec: str = ONSET_SWEEP,
                      termination_sweep_spec: str = TERMINATION_SWEEP) -> Tuple[float, float, dict]:
    """Onset threshold by On50 (macro), then termination threshold by +Off50 (macro)."""
    curve = onset_sweep(runs, parse_sweep(onset_sweep_spec))
    threshold = max(curve, key=lambda t: curve[t][0.05]["f1_macro"])
    termination = {t: note_table(runs, threshold, t)["+Off50"]["f1_macro"] for t in parse_sweep(termination_sweep_spec)}
    best = max(termination, key=termination.get)
    return float(threshold), float(best), {"onset_sweep_on50": {f"{t:.2f}": curve[t][0.05]["f1_macro"] for t in curve},
                                           "termination_sweep_off50": {f"{t:.2f}": v for t, v in termination.items()}}


def columns(table: dict, key: str = "f1_macro") -> Dict[str, float]:
    return {c: table[c][key] for c in COLUMNS}


# ----------------------------------------------------------------------------- CLI

def load_checkpoint(net, path: str) -> None:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    net.load_state_dict({k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in obj.items()})


def main():
    from .train import build_dataset, load_config

    parser = argparse.ArgumentParser(description="Evaluate a PianoLite checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--threshold", type=float, help="onset threshold; skips selection (transfer)")
    parser.add_argument("--termination-threshold", type=float, help="note termination threshold; skips selection")
    parser.add_argument("--skip-val", action="store_true", help="score the test split only (requires both thresholds)")
    parser.add_argument("--output", help="JSON output path (default: next to the weights)")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(config["model"]).to(device)
    load_checkpoint(net, args.weights)
    seed = int(config["training"].get("seed", 2026))
    data_cfg = {**config["dataset"], "use_augmentation": False}

    def runs_for(split):
        dataset = build_dataset(data_cfg, split, seed, finger_label_dir=None)
        return contiguous_runs(predict_recordings(net, dataset, device, args.num_workers), dataset.data_root)

    started = time.time()
    result = {"config": args.config, "weights": args.weights}
    if args.skip_val or args.threshold is not None:
        if args.threshold is None or args.termination_threshold is None:
            raise SystemExit("--threshold and --termination-threshold must both be given")
        threshold, termination = args.threshold, args.termination_threshold
    else:
        val_runs = runs_for("val")
        threshold, termination, sweeps = select_thresholds(val_runs)
        result["val"] = columns(note_table(val_runs, threshold, termination))
        result["selection"] = sweeps
    result.update(threshold=threshold, termination_threshold=termination)
    result["test"] = columns(note_table(runs_for("test"), threshold, termination))
    result["elapsed_s"] = time.time() - started

    print(f"onset threshold {threshold:.2f} | termination threshold {termination:.2f}")
    print("split | " + " | ".join(COLUMNS))
    for split in ("val", "test"):
        if split in result:
            print(f"{split:5s} | " + " | ".join(f"{100 * result[split][c]:.1f}" for c in COLUMNS))
    output = Path(args.output) if args.output else Path(args.weights).with_name(Path(args.weights).stem + "_eval.json")
    output.write_text(json.dumps(result, indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
