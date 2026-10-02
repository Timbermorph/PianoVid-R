#!/usr/bin/env python3
"""Add offset and velocity labels to the PianoVAM chunks made by preprocess_pianovam.py.

    python tools/data/add_pianovam_offset_velocity.py --root dataset/pianovam

The PianoVAM event TSVs contain the physical key-release time and the MIDI velocity of
every note. For each chunk, the onset and key-hold rolls are copied and three arrays are
added:

* ``offset_roll``: 1 at the nearest frame of the key release;
* ``velocity_roll``: MIDI velocity at the onset frame;
* ``velocity_mask``: 1 at the onset frames that carry a velocity.

The annotations are written to <root>/annotations_multitask/ and the index to
<root>/dataset_multitask.csv, with paths relative to <root>; the original annotations are
left unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MIDI_OFFSET = 21
NUM_KEYS = 88


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="output directory of preprocess_pianovam.py")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_events(path: Path) -> list[tuple[float, float, int, int]]:
    rows: list[tuple[float, float, int, int]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        header = handle.readline().strip().lstrip("# ").split("\t")
        expected = ["onset", "key_offset", "frame_offset", "note", "velocity"]
        if header != expected:
            raise ValueError(f"Unexpected event header in {path}: {header}")
        for row in csv.DictReader(handle, fieldnames=header, delimiter="\t"):
            pitch = int(row["note"])
            if MIDI_OFFSET <= pitch < MIDI_OFFSET + NUM_KEYS:
                rows.append(
                    (
                        float(row["onset"]),
                        float(row["key_offset"]),
                        pitch,
                        int(row["velocity"]),
                    )
                )
    return rows


def build_chunk_attributes(
    *,
    onset_roll: np.ndarray,
    start_frame: int,
    fps: float,
    events: list[tuple[float, float, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    num_frames = int(onset_roll.shape[0])
    offset_roll = np.zeros_like(onset_roll, dtype=np.uint8)
    velocity_roll = np.zeros_like(onset_roll, dtype=np.uint8)
    velocity_mask = np.zeros_like(onset_roll, dtype=np.uint8)
    stats = defaultdict(int)

    for onset, key_offset, pitch, velocity in events:
        key = pitch - MIDI_OFFSET
        onset_abs = int(round(onset * fps))
        onset_local = onset_abs - start_frame
        if 0 <= onset_local < num_frames:
            if onset_roll[onset_local, key] == 0:
                stats["velocity_without_canonical_onset"] += 1
            else:
                if velocity_mask[onset_local, key]:
                    stats["velocity_collisions"] += 1
                velocity_roll[onset_local, key] = np.uint8(velocity)
                velocity_mask[onset_local, key] = 1

        offset_abs = int(round(key_offset * fps))
        offset_local = offset_abs - start_frame
        if 0 <= offset_local < num_frames:
            offset_roll[offset_local, key] = 1

    canonical_onsets = onset_roll > 0
    missing_velocity = canonical_onsets & (velocity_mask == 0)
    stats["canonical_onset_cells"] = int(canonical_onsets.sum())
    stats["velocity_cells"] = int(velocity_mask.sum())
    stats["missing_velocity_cells"] = int(missing_velocity.sum())
    stats["offset_cells"] = int(offset_roll.sum())
    return offset_roll, velocity_roll, velocity_mask, dict(stats)


def atomic_savez(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    source_root = output_root = args.root.resolve()
    source_csv = source_root / "dataset.csv"
    rows = pd.read_csv(source_csv)
    output_root.mkdir(parents=True, exist_ok=True)

    events_by_path: dict[Path, list[tuple[float, float, int, int]]] = {}
    derived_rows: list[dict[str, Any]] = []
    totals = defaultdict(int)

    for position, row in rows.iterrows():
        source_annotation = source_root / str(row["annotation_path"])
        event_path = source_root / str(row["event_path"])
        chunk_path = source_root / str(row["chunk_path"])
        events = events_by_path.get(event_path)
        if events is None:
            events = load_events(event_path)
            events_by_path[event_path] = events

        relative_annotation = Path("annotations_multitask") / Path(str(row["annotation_path"])).relative_to("annotations")
        output_annotation = output_root / relative_annotation

        if output_annotation.exists() and not args.overwrite:
            with np.load(output_annotation, allow_pickle=True) as existing:
                required = {
                    "frame_roll", "onset_roll", "offset_roll",
                    "velocity_roll", "velocity_mask",
                }
                if not required.issubset(existing.files):
                    raise RuntimeError(
                        f"Incomplete derived annotation exists: {output_annotation}; "
                        "rerun with --overwrite after inspecting it"
                    )
        else:
            with np.load(source_annotation, allow_pickle=True) as source:
                payload = {key: source[key] for key in source.files}
                onset_roll = (source["onset_roll"] > 0).astype(np.uint8)
                offset, velocity, velocity_mask, stats = build_chunk_attributes(
                    onset_roll=onset_roll,
                    start_frame=int(row["start_frame"]),
                    fps=float(row["fps"]),
                    events=events,
                )
                if stats.get("missing_velocity_cells", 0):
                    raise RuntimeError(
                        f"{source_annotation}: {stats['missing_velocity_cells']} "
                        "onset cells lack velocity"
                    )
                payload.update(
                    {
                        "offset_roll": offset,
                        "velocity_roll": velocity,
                        "velocity_mask": velocity_mask,
                        "label_schema": np.asarray(
                            "pianovam_multitask_rolls_v1", dtype=np.str_
                        ),
                    }
                )
                atomic_savez(output_annotation, payload)
                for key, value in stats.items():
                    totals[key] += int(value)

        derived = row.to_dict()
        derived["chunk_path"] = str(row["chunk_path"])
        derived["annotation_path"] = str(relative_annotation)
        derived["event_path"] = str(row["event_path"])
        derived["label_schema"] = "pianovam_multitask_rolls_v1"
        derived_rows.append(derived)

        if (position + 1) % 500 == 0:
            print(f"[INFO] annotations {position + 1}/{len(rows)}", flush=True)

    output_csv = output_root / "dataset_multitask.csv"
    temporary_csv = output_csv.with_suffix(".csv.tmp")
    pd.DataFrame(derived_rows).to_csv(temporary_csv, index=False)
    os.replace(temporary_csv, output_csv)

    provenance = {
        "schema": "pianovam_multitask_annotation_derivation_v1",
        "source_root": str(source_root),
        "source_dataset_csv": str(source_csv),
        "output_root": str(output_root),
        "output_dataset_csv": str(output_csv),
        "rows": len(derived_rows),
        "recordings": int(rows["record_time"].nunique()),
        "quantization": "Python round(time * fps), as in preprocess_pianovam.py",
        "totals_for_newly_written_files": dict(totals),
    }
    provenance_path = output_root / "provenance_multitask.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
