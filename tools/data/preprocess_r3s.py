#!/usr/bin/env python3
"""Convert the R3 test HDF5 released with V2N into the chunk dataset layout.

    python tools/data/preprocess_r3s.py --hdf5 <R3s_test>/r3.hdf5 --labels <r3s>/TSV_original \
        --dataset r3s --output-root dataset/r3s

The HDF5 holds JPEG-encoded, already rectified 800 x 144 grayscale frames at 25 fps. The
frames are rewritten without resampling into

    videos/<record>/chunk_<i>.mp4       375 frames (15 s), stride 371 (4-frame overlap)
    annotations/<record>/chunk_<i>.npz  frame / onset / offset / velocity rolls, (n, 88)
    events/<record>.tsv                 the official note list
    dataset.csv                         the chunk index

The R3 TSV columns (onset, key_offset, ped_offset, note, velocity) have the same meaning
as the event TSVs of the other datasets (key_offset is the physical key release); labels
are rasterized with the nearest-frame rule of preprocess_pianovam.py. Only test splits
are converted.

The keyboard spans the frame width as in PianoVid-R and PianoVAM, but its white-key front
edge lies at rows 83-95 depending on the session (97 in PianoVid-R and PianoVAM).
--vertical-align rescales each recording vertically to those reference rows; by default
the frames are left unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# h5py is imported inside main().

FPS = 25
WIDTH, HEIGHT = 800, 144
CHUNK_FRAMES = 375
OVERLAP_FRAMES = 4
MIN_CHUNK_FRAMES = 5
LABEL_SCHEMA = "r3_v2n_release_multitask_nearest25"
# Reference geometry of PianoVid-R and PianoVAM, measured on median frames.
REF_FRONT_ROW = 97
REF_BACK_ROW = 0


def decode(raw) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(np.asarray(raw).tobytes(), np.uint8), cv2.IMREAD_GRAYSCALE)


def read_frames(group, start: int, count: int) -> np.ndarray:
    frames = group["frames"]
    return np.stack([decode(frames[i]) for i in range(start, min(start + count, len(frames)))])


def median_frame(group, n: int = 25) -> np.ndarray:
    frames = group["frames"]
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    return np.median(np.stack([decode(frames[i]) for i in idx]), 0).astype(np.uint8)


def geometry(med: np.ndarray) -> tuple[int, int]:
    """(white-key front edge row, black-key band top row) of a median frame."""
    profile = med.mean(1).astype(float)
    front = int(np.argmin(np.gradient(profile)))
    spread = med.std(1).astype(float)
    band = np.flatnonzero(spread > 0.6 * spread.max())
    return front, int(band.min())


def vertical_map(front: int, back: int) -> np.ndarray:
    """Affine that puts (back, front) of this recording at the reference rows."""
    scale = (REF_FRONT_ROW - REF_BACK_ROW) / max(front - back, 1)
    offset = REF_BACK_ROW - back * scale
    return np.float32([[1, 0, 0], [0, scale, offset]])


def load_events(path: Path) -> list[tuple[float, float, int, int]]:
    with path.open() as handle:
        header = handle.readline().lstrip("# ").rstrip("\r\n").split("\t")
        if header[:2] != ["onset", "key_offset"] or header[3:5] != ["note", "velocity"]:
            raise ValueError(f"unexpected TSV header in {path}: {header}")
        out = []
        for row in csv.reader(handle, delimiter="\t"):
            if not row or not row[0]:
                continue
            onset, key_offset, note, velocity = float(row[0]), float(row[1]), int(row[3]), int(row[4])
            if not (21 <= note <= 108) or key_offset < onset:
                raise ValueError(f"invalid event {row} in {path}")
            out.append((onset, key_offset, note, velocity))
    return out


def events_to_rolls(events, start: int, count: int) -> dict[str, np.ndarray]:
    """Nearest-frame rasterisation on the recording's frame axis, sliced to a chunk.

    Five arrays, as in the PianoVAM annotations:
    frame_roll covers the half-open key hold [onset, key_offset), offset_roll marks
    the release frame (the first frame no longer held), and velocity is carried at
    the onset cells with velocity_mask marking exactly those cells."""
    rolls = {k: np.zeros((count, 88), dtype=np.uint8)
             for k in ("frame_roll", "onset_roll", "offset_roll", "velocity_roll", "velocity_mask")}
    for onset, key_offset, note, velocity in events:
        key = note - 21
        on = int(round(onset * FPS))
        off = int(round(key_offset * FPS))
        if off <= on:
            off = on + 1
        if start <= on < start + count:
            rolls["onset_roll"][on - start, key] = 1
            rolls["velocity_roll"][on - start, key] = max(0, min(127, velocity))
            rolls["velocity_mask"][on - start, key] = 1
        if start <= off < start + count:
            rolls["offset_roll"][off - start, key] = 1
        lo, hi = max(on, start), min(off, start + count)
        if hi > lo:
            rolls["frame_roll"][lo - start:hi - start, key] = 1
    if np.any((rolls["onset_roll"] > 0) & (rolls["frame_roll"] == 0)):
        raise RuntimeError("label invariant failed: an onset cell is not key-held")
    return rolls


def encode_chunk(frames: np.ndarray, out_path: Path, crf: int, preset: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part.mp4")
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "gray",
        "-s:v", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-bf", "0", "-movflags", "+faststart", str(tmp),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    proc.communicate(frames.tobytes())
    if proc.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"ffmpeg failed for {out_path}")
    tmp.replace(out_path)


def chunk_specs(num_frames: int) -> list[tuple[int, int]]:
    stride = CHUNK_FRAMES - OVERLAP_FRAMES
    specs, start = [], 0
    while start < num_frames:
        count = min(CHUNK_FRAMES, num_frames - start)
        if count >= MIN_CHUNK_FRAMES:
            specs.append((start, count))
        if start + CHUNK_FRAMES >= num_frames:
            break
        start += stride
    return specs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--labels", required=True, help="directory of the official TSV files")
    ap.add_argument("--dataset", required=True, choices=("r3s", "r3x"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--vertical-align", action="store_true",
                    help="rescale each recording to the PianoVid-R key rows (default: released frames as-is)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N recordings")
    args = ap.parse_args()

    root = Path(args.output_root)
    suffix = "_aligned" if args.vertical_align else ""
    root = root.with_name(root.name + suffix) if suffix else root
    import h5py

    handle = h5py.File(args.hdf5, "r")
    records = list(handle.keys())
    if args.limit:
        records = records[: args.limit]
    rows, geo_log = [], {}
    started = time.time()

    for n, name in enumerate(records, 1):
        group = handle[name]
        total = len(group["frames"])
        record_time = f"{args.dataset}/{name}"
        med = median_frame(group)
        front, back = geometry(med)
        geo_log[record_time] = {"front_edge_row": front, "black_key_top_row": back, "frames": total}
        matrix = vertical_map(front, back) if args.vertical_align else None

        tsv = Path(args.labels) / f"{name}.tsv"
        events = load_events(tsv)
        event_rel = f"events/{record_time}.tsv"
        event_path = root / event_rel
        event_path.parent.mkdir(parents=True, exist_ok=True)
        # the header line starts with "#"
        lines = tsv.read_text().splitlines()
        if lines and not lines[0].startswith("#"):
            # the five event fields; only the third column name differs
            lines[0] = "# " + lines[0].replace("ped_offset", "frame_offset")
        event_path.write_text("\n".join(lines) + "\n")

        for index, (start, count) in enumerate(chunk_specs(total)):
            chunk_rel = f"videos/{record_time}/chunk_{index}.mp4"
            ann_rel = f"annotations/{record_time}/chunk_{index}.npz"
            frames = read_frames(group, start, count)
            if matrix is not None:
                frames = np.stack([
                    cv2.warpAffine(f, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE) for f in frames])
            encode_chunk(frames, root / chunk_rel, args.crf, args.preset)
            rolls = events_to_rolls(events, start, count)
            ann_path = root / ann_rel
            ann_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(ann_path, **rolls,
                                num_frames=np.int32(count), record_time=record_time,
                                start_frame=np.int64(start), fps=np.float32(FPS),
                                label_schema=LABEL_SCHEMA)
            rows.append({
                "split": args.split, "chunk_path": chunk_rel, "annotation_path": ann_rel,
                "record_time": record_time, "official_split": args.split,
                "start_frame": start, "num_frames": count, "fps": FPS,
                "event_path": event_rel, "label_schema": LABEL_SCHEMA,
            })
        print(f"[{n}/{len(records)}] {record_time}  {total} frames  front {front} back {back}  "
              f"{len(chunk_specs(total))} chunks  ({time.time()-started:.0f}s)", flush=True)

    manifest = root / f"dataset_{args.dataset}_{args.split}.csv"
    with manifest.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / f"geometry_{args.dataset}_{args.split}.json").write_text(json.dumps(
        {"reference": {"front_edge_row": REF_FRONT_ROW, "black_key_top_row": REF_BACK_ROW},
         "vertical_align": bool(args.vertical_align), "recordings": geo_log}, indent=1))
    print(f"wrote {manifest} ({len(rows)} chunks, {len(records)} recordings) in {time.time()-started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
