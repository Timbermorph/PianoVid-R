#!/usr/bin/env python3
"""Build the PianoVAM chunk dataset: rectified 800 x 144 grayscale video at 25 fps,
15-second chunks with a 4-frame overlap, and per-chunk label rolls.

    python tools/data/preprocess_pianovam.py --source-root <PianoVAM_v1> --output-root dataset/pianovam

Frame selection and geometry follow the V2N PianoVAM preprocessing: OpenCV downsampling
to 25 fps, one perspective warp to 800 x 144 from the four keyboard corners in the
PianoVAM metadata, and a 100-pixel margin below the keyboard in source pixels.

Each recording is encoded once as H.264 with a keyframe at every chunk stride and then
cut into chunks by stream copy, so the overlapping frames of adjacent chunks are
identical. Labels are hard rolls on the 25-fps grid: `onset_roll` marks the nearest frame
of each onset and `frame_roll` the quantized key hold [onset, key_offset). The official
event TSVs are copied to `events/`. The script resumes at recording granularity: a
recording's manifest is written only after all of its chunks and labels are validated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


OFFICIAL_SPLIT_TO_LOCAL = {
    "train": "train",
    "ext-train": "train",
    "valid": "val",
    "test": "test",
}
EXCLUDED_SPLITS = {"special(blurry)", "special(4hands)"}
LABEL_SCHEMA = "pianovam_hard_labels_v2_nearest25"


@dataclass(frozen=True)
class Event:
    onset: float
    key_offset: float
    frame_offset: float
    note: int
    velocity: int


@dataclass(frozen=True)
class ChunkSpec:
    index: int
    start_frame: int
    num_frames: int


def eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def run_checked(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        rendered = " ".join(command)
        raise RuntimeError(f"Command failed ({result.returncode}): {rendered}\n{result.stdout}")
    return result


def parse_point(value: str) -> tuple[int, int]:
    x_value, y_value = value.split(",")
    return int(x_value.strip()), int(y_value.strip())


def perspective_matrix(
    record: dict[str, Any], width: int, height: int, bottom_margin: int
) -> np.ndarray:
    point_lt = parse_point(record["Point_LT"])
    point_rt = parse_point(record["Point_RT"])
    point_rb = parse_point(record["Point_RB"])
    point_lb = parse_point(record["Point_LB"])
    source = np.asarray(
        [
            point_lt,
            point_rt,
            [point_rb[0], point_rb[1] + bottom_margin],
            [point_lb[0], point_lb[1] + bottom_margin],
        ],
        dtype=np.float32,
    )
    destination = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(source, destination)


def load_records(metadata_path: Path) -> dict[str, dict[str, Any]]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    records: dict[str, dict[str, Any]] = {}
    for record in raw.values():
        record_time = record.get("record_time")
        if record_time:
            records[str(record_time)] = record
    return records


def load_official_tsv(path: Path) -> list[Event]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError(f"Empty TSV: {path}")
        header = first_line.lstrip("# ").rstrip("\r\n").split("\t")
        expected = ["onset", "key_offset", "frame_offset", "note", "velocity"]
        if header != expected:
            raise ValueError(f"Unexpected TSV header in {path}: {header}")
        reader = csv.DictReader(handle, fieldnames=header, delimiter="\t")
        events = [
            Event(
                onset=float(row["onset"]),
                key_offset=float(row["key_offset"]),
                frame_offset=float(row["frame_offset"]),
                note=int(row["note"]),
                velocity=int(row["velocity"]),
            )
            for row in reader
            if row and row.get("onset") not in (None, "")
        ]
    return events


def validate_events(events: Iterable[Event]) -> dict[str, int]:
    counts = {
        "events": 0,
        "invalid_time_order": 0,
        "invalid_pitch": 0,
        "invalid_velocity": 0,
        "non_finite": 0,
    }
    for event in events:
        counts["events"] += 1
        values = (event.onset, event.key_offset, event.frame_offset)
        if not all(math.isfinite(value) for value in values):
            counts["non_finite"] += 1
        if event.onset < 0 or event.key_offset < event.onset or event.frame_offset < event.key_offset:
            counts["invalid_time_order"] += 1
        if event.note < 21 or event.note > 108:
            counts["invalid_pitch"] += 1
        if event.velocity < 0 or event.velocity > 127:
            counts["invalid_velocity"] += 1
    if any(counts[key] for key in counts if key != "events"):
        raise ValueError(f"Invalid official TSV events: {counts}")
    return counts


def events_to_rolls(
    events: list[Event], num_frames: int, fps: int
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Rasterize the events into hard 25-fps label rolls.

    Event boundaries use one shared nearest-frame quantizer.  A positive event
    that collapses to zero frames after quantization is retained for one frame.
    Consequently, every in-range hard onset is also active in ``frame_roll``.
    """
    frame_roll = np.zeros((num_frames, 88), dtype=np.uint8)
    onset_roll = np.zeros((num_frames, 88), dtype=np.uint8)
    stats = {
        "onsets_before_video": 0,
        "onsets_after_video": 0,
        "minimum_one_frame_intervals": 0,
    }

    for event in events:
        pitch_index = event.note - 21

        # Both boundaries are rounded to the nearest frame of the 25-fps grid.
        onset_frame = int(round(event.onset * fps))
        key_offset_frame = int(round(event.key_offset * fps))
        if onset_frame < 0:
            stats["onsets_before_video"] += 1
        elif onset_frame >= num_frames:
            stats["onsets_after_video"] += 1
        else:
            onset_roll[onset_frame, pitch_index] = 1

        # Quantize the half-open key hold [onset, key_offset); a note shorter than one
        # frame still occupies its onset frame.
        if key_offset_frame <= onset_frame:
            key_offset_frame = onset_frame + 1
            stats["minimum_one_frame_intervals"] += 1
        clipped_start = max(0, min(num_frames, onset_frame))
        clipped_end = max(0, min(num_frames, key_offset_frame))
        if clipped_end > clipped_start:
            frame_roll[clipped_start:clipped_end, pitch_index] = 1

    onset_without_frame = int(np.count_nonzero((onset_roll > 0) & (frame_roll == 0)))
    if onset_without_frame:
        raise RuntimeError(
            f"Label invariant failed: {onset_without_frame} onset cells are not key-held"
        )
    stats["onset_cells"] = int(np.count_nonzero(onset_roll))
    stats["frame_cells"] = int(np.count_nonzero(frame_roll))
    stats["onset_without_frame_cells"] = onset_without_frame

    return frame_roll, onset_roll, stats


def make_chunk_specs(
    num_frames: int, chunk_frames: int, overlap_frames: int, min_chunk_frames: int
) -> list[ChunkSpec]:
    stride = chunk_frames - overlap_frames
    if stride <= 0:
        raise ValueError("chunk_frames must be larger than overlap_frames")
    specs: list[ChunkSpec] = []
    start = 0
    index = 0
    while start < num_frames:
        count = min(chunk_frames, num_frames - start)
        if count >= min_chunk_frames:
            specs.append(ChunkSpec(index=index, start_frame=start, num_frames=count))
            index += 1
        if start + chunk_frames >= num_frames:
            break
        start += stride
    return specs


def probe_video(path: Path) -> dict[str, Any]:
    result = run_checked(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_read_packets",
            "-of",
            "json",
            str(path),
        ]
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected one video stream in {path}, found {len(streams)}")
    stream = streams[0]
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": stream.get("r_frame_rate"),
        "num_frames": int(stream["nb_read_packets"]),
    }


def video_matches(path: Path, expected_frames: int, width: int, height: int, fps: int) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        info = probe_video(path)
    except Exception:
        return False
    return (
        info["codec_name"] == "h264"
        and info["width"] == width
        and info["height"] == height
        and info["fps"] == f"{fps}/1"
        and info["num_frames"] == expected_frames
    )


def encode_rectified_recording(
    source_video: Path,
    output_video: Path,
    record: dict[str, Any],
    width: int,
    height: int,
    fps: int,
    bottom_margin: int,
    chunk_stride: int,
    crf: int,
    preset: str,
    encoder_threads: int,
) -> tuple[int, float]:
    """Select frames and apply the perspective warp, then encode one H.264 stream."""
    output_video.parent.mkdir(parents=True, exist_ok=True)
    partial = output_video.with_name(f".{output_video.stem}.partial.mp4")
    partial.unlink(missing_ok=True)

    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source_video}")
    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps_in) or fps_in <= 0:
        cap.release()
        raise RuntimeError(f"Invalid input FPS {fps_in}: {source_video}")
    if fps_in + 1e-6 < fps:
        cap.release()
        raise RuntimeError(f"Input FPS {fps_in} is lower than target {fps}: {source_video}")

    matrix = perspective_matrix(record, width, height, bottom_margin)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        # Stream-copy chunking counts packets.  Disable B-frame reordering so
        # packet order equals display order and all four overlap frames are
        # byte-identical after decoding in adjacent chunks.
        "-bf",
        "0",
        "-threads",
        str(encoder_threads),
        "-force_key_frames",
        f"expr:gte(n,n_forced*{chunk_stride})",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    encoder = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if encoder.stdin is None or encoder.stderr is None:
        cap.release()
        encoder.kill()
        raise RuntimeError("Failed to create ffmpeg pipes")

    index_in = -1
    index_out = -1
    num_frames = 0
    started = time.monotonic()
    failure: BaseException | None = None
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            index_in += 1
            out_due = int(index_in / fps_in * float(fps))
            if out_due <= index_out:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Failed to retrieve source frame {index_in}: {source_video}"
                )
            index_out += 1
            warped = cv2.warpPerspective(frame, matrix, (width, height))
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            encoder.stdin.write(np.ascontiguousarray(gray).tobytes())
            num_frames += 1
    except BaseException as exc:
        failure = exc
    finally:
        cap.release()
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass

    stderr_text = encoder.stderr.read().decode("utf-8", errors="replace")
    returncode = encoder.wait()
    if failure is not None:
        partial.unlink(missing_ok=True)
        raise failure
    if returncode != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg encode failed for {source_video}: {stderr_text}")
    if num_frames <= 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"No output frames produced for {source_video}")

    os.replace(partial, output_video)
    elapsed = time.monotonic() - started
    return num_frames, elapsed


def split_chunk_copy(
    full_video: Path,
    output_chunk: Path,
    spec: ChunkSpec,
    fps: int,
) -> None:
    output_chunk.parent.mkdir(parents=True, exist_ok=True)
    partial = output_chunk.with_name(f".{output_chunk.stem}.partial.mp4")
    partial.unlink(missing_ok=True)
    start_seconds = spec.start_frame / float(fps)
    run_checked(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_seconds:.6f}",
            "-i",
            str(full_video),
            "-map",
            "0:v:0",
            "-frames:v",
            str(spec.num_frames),
            "-an",
            "-c:v",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(partial),
        ]
    )
    os.replace(partial, output_chunk)


def config_fingerprint(args_dict: dict[str, Any], record: dict[str, Any]) -> str:
    relevant = {
        "schema": "pianovam_chunks_v1",
        "width": args_dict["width"],
        "height": args_dict["height"],
        "fps": args_dict["fps"],
        "bottom_margin": args_dict["bottom_margin"],
        "chunk_seconds": args_dict["chunk_seconds"],
        "overlap_frames": args_dict["overlap_frames"],
        "min_chunk_frames": args_dict["min_chunk_frames"],
        "crf": args_dict["crf"],
        "preset": args_dict["preset"],
        "b_frames": 0,
        "corners": {
            key: record[key] for key in ("Point_LT", "Point_RT", "Point_RB", "Point_LB")
        },
    }
    encoded = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def label_fingerprint(source_tsv_sha256: str, fps: int) -> str:
    payload = {
        "label_schema": LABEL_SCHEMA,
        "source_tsv_sha256": source_tsv_sha256,
        "fps": fps,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def label_provenance() -> dict[str, str]:
    return {
        "schema": LABEL_SCHEMA,
        "source": "official PianoVAM v1.1 TSV",
        "quantization": "onset and key_offset use round(time * fps)",
        "onset_roll": "hard one-frame onset; no buffer",
        "frame_roll": (
            "hard quantized physical key hold [onset,key_offset); "
            "minimum one frame for every in-range onset"
        ),
        "invariant": "onset_roll is a subset of frame_roll",
        "soft_targets": "derived later in loader",
    }


def manifest_is_complete(path: Path, fingerprint: str, output_root: Path) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if (
            manifest.get("status") != "complete"
            or manifest.get("config_fingerprint") != fingerprint
            or manifest.get("label_schema") != LABEL_SCHEMA
        ):
            return False
        for row in manifest.get("rows", []):
            video = output_root / row["chunk_path"]
            annotation = output_root / row["annotation_path"]
            if not video.exists() or video.stat().st_size <= 0 or not annotation.exists():
                return False
        return bool(manifest.get("rows"))
    except Exception:
        return False


def process_record(job: dict[str, Any]) -> dict[str, Any]:
    record_time = job["record_time"]
    record = job["record"]
    args_dict = job["args"]
    source_root = Path(args_dict["source_root"])
    tsv_root = Path(args_dict["tsv_root"])
    output_root = Path(args_dict["output_root"])
    width = int(args_dict["width"])
    height = int(args_dict["height"])
    fps = int(args_dict["fps"])
    chunk_frames = int(round(float(args_dict["chunk_seconds"]) * fps))
    overlap_frames = int(args_dict["overlap_frames"])
    min_chunk_frames = int(args_dict["min_chunk_frames"])
    stride = chunk_frames - overlap_frames

    official_split = record["split"]
    local_split = OFFICIAL_SPLIT_TO_LOCAL[official_split]
    source_video = source_root / "Video" / f"{record_time}.mp4"
    source_tsv = tsv_root / f"{record_time}.tsv"
    if not source_video.exists():
        raise FileNotFoundError(source_video)
    if not source_tsv.exists():
        raise FileNotFoundError(source_tsv)

    record_manifest = output_root / "records" / f"{record_time}.json"
    fingerprint = config_fingerprint(args_dict, record)
    full_video = output_root / ".work" / f"{record_time}.full.mp4"
    if manifest_is_complete(record_manifest, fingerprint, output_root):
        full_video.unlink(missing_ok=True)
        with record_manifest.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest["resumed"] = True
        return manifest

    started = time.monotonic()
    print(f"[START] {record_time} split={official_split}", flush=True)
    events = load_official_tsv(source_tsv)
    event_validation = validate_events(events)

    if full_video.exists():
        full_probe = probe_video(full_video)
        if (
            full_probe["codec_name"] != "h264"
            or full_probe["width"] != width
            or full_probe["height"] != height
            or full_probe["fps"] != f"{fps}/1"
        ):
            full_video.unlink()

    encode_seconds = 0.0
    if not full_video.exists():
        num_frames, encode_seconds = encode_rectified_recording(
            source_video=source_video,
            output_video=full_video,
            record=record,
            width=width,
            height=height,
            fps=fps,
            bottom_margin=int(args_dict["bottom_margin"]),
            chunk_stride=stride,
            crf=int(args_dict["crf"]),
            preset=str(args_dict["preset"]),
            encoder_threads=int(args_dict["encoder_threads"]),
        )
    else:
        num_frames = probe_video(full_video)["num_frames"]

    if not video_matches(full_video, num_frames, width, height, fps):
        raise RuntimeError(f"Invalid full rectified video: {full_video}")

    frame_roll, onset_roll, raster_stats = events_to_rolls(events, num_frames, fps)
    specs = make_chunk_specs(num_frames, chunk_frames, overlap_frames, min_chunk_frames)
    if not specs:
        raise RuntimeError(f"No valid chunks planned for {record_time} ({num_frames} frames)")

    rows: list[dict[str, Any]] = []
    for spec in specs:
        basename = f"chunk_{spec.index:04d}"
        video_rel = Path("videos") / record_time / f"{basename}.mp4"
        annotation_rel = Path("annotations") / record_time / f"{basename}.npz"
        video_path = output_root / video_rel
        annotation_path = output_root / annotation_rel

        if not video_matches(video_path, spec.num_frames, width, height, fps):
            split_chunk_copy(full_video, video_path, spec, fps)
        if not video_matches(video_path, spec.num_frames, width, height, fps):
            raise RuntimeError(
                f"Chunk verification failed: {video_path} expected={spec.num_frames}"
            )

        end_frame = spec.start_frame + spec.num_frames
        atomic_save_npz(
            annotation_path,
            frame_roll=frame_roll[spec.start_frame:end_frame],
            onset_roll=onset_roll[spec.start_frame:end_frame],
            num_frames=np.int32(spec.num_frames),
            record_time=np.asarray(record_time),
            start_frame=np.int64(spec.start_frame),
            fps=np.float32(fps),
            label_schema=np.asarray(LABEL_SCHEMA),
        )
        with np.load(annotation_path, allow_pickle=False) as annotation:
            if annotation["frame_roll"].shape != (spec.num_frames, 88):
                raise RuntimeError(f"Bad frame_roll shape: {annotation_path}")
            if annotation["onset_roll"].shape != (spec.num_frames, 88):
                raise RuntimeError(f"Bad onset_roll shape: {annotation_path}")
            if np.any((annotation["onset_roll"] > 0) & (annotation["frame_roll"] == 0)):
                raise RuntimeError(f"Onset/frame invariant failed: {annotation_path}")

        rows.append(
            {
                "split": local_split,
                "chunk_path": video_rel.as_posix(),
                "annotation_path": annotation_rel.as_posix(),
                "record_time": record_time,
                "official_split": official_split,
                "start_frame": spec.start_frame,
                "num_frames": spec.num_frames,
                "fps": fps,
                "event_path": (Path("events") / f"{record_time}.tsv").as_posix(),
                "label_schema": LABEL_SCHEMA,
            }
        )

    event_output = output_root / "events" / f"{record_time}.tsv"
    event_output.parent.mkdir(parents=True, exist_ok=True)
    event_tmp = event_output.with_name(f".{event_output.name}.tmp-{os.getpid()}")
    shutil.copyfile(source_tsv, event_tmp)
    os.replace(event_tmp, event_output)

    elapsed = time.monotonic() - started
    source_tsv_sha256 = sha256_file(source_tsv)
    manifest = {
        "status": "complete",
        "record_time": record_time,
        "official_split": official_split,
        "split": local_split,
        "config_fingerprint": fingerprint,
        "label_schema": LABEL_SCHEMA,
        "label_fingerprint": label_fingerprint(source_tsv_sha256, fps),
        "source_video": str(source_video),
        "source_tsv": str(source_tsv),
        "source_tsv_sha256": source_tsv_sha256,
        "num_source_events": len(events),
        "num_frames": num_frames,
        "num_chunks": len(rows),
        "event_validation": event_validation,
        "raster_stats": raster_stats,
        "encode_seconds": round(encode_seconds, 3),
        "elapsed_seconds": round(elapsed, 3),
        "rows": rows,
    }
    full_video.unlink(missing_ok=True)
    atomic_write_json(record_manifest, manifest)
    print(
        f"[DONE] {record_time} frames={num_frames} chunks={len(rows)} "
        f"events={len(events)} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return manifest


def refresh_record_labels(job: dict[str, Any]) -> dict[str, Any]:
    """Rebuild annotations and row metadata without touching encoded videos."""
    record_time = job["record_time"]
    record = job["record"]
    args_dict = job["args"]
    tsv_root = Path(args_dict["tsv_root"])
    output_root = Path(args_dict["output_root"])
    source_tsv = tsv_root / f"{record_time}.tsv"
    record_manifest = output_root / "records" / f"{record_time}.json"
    if not record_manifest.exists():
        raise FileNotFoundError(f"Cannot refresh labels without record manifest: {record_manifest}")

    with record_manifest.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Record manifest is not complete: {record_manifest}")
    if manifest.get("record_time") != record_time:
        raise RuntimeError(f"Record identity mismatch in {record_manifest}")

    rows = sorted(manifest.get("rows", []), key=lambda row: int(row["start_frame"]))
    if not rows:
        raise RuntimeError(f"Record manifest has no chunk rows: {record_manifest}")
    fps = int(rows[0]["fps"])
    if any(int(row["fps"]) != fps for row in rows):
        raise RuntimeError(f"Inconsistent FPS in {record_manifest}")
    num_frames = int(manifest["num_frames"])
    chunk_frames = int(round(float(args_dict["chunk_seconds"]) * fps))
    expected_specs = make_chunk_specs(
        num_frames=num_frames,
        chunk_frames=chunk_frames,
        overlap_frames=int(args_dict["overlap_frames"]),
        min_chunk_frames=int(args_dict["min_chunk_frames"]),
    )
    actual_geometry = [
        (int(row["start_frame"]), int(row["num_frames"])) for row in rows
    ]
    expected_geometry = [(spec.start_frame, spec.num_frames) for spec in expected_specs]
    if actual_geometry != expected_geometry:
        raise RuntimeError(
            f"Chunk geometry differs from manifest for {record_time}: "
            f"actual={actual_geometry[:3]} expected={expected_geometry[:3]}"
        )

    started = time.monotonic()
    print(f"[LABEL START] {record_time}", flush=True)
    events = load_official_tsv(source_tsv)
    event_validation = validate_events(events)
    frame_roll, onset_roll, raster_stats = events_to_rolls(events, num_frames, fps)

    local_split = OFFICIAL_SPLIT_TO_LOCAL[record["split"]]
    event_rel = Path("events") / f"{record_time}.tsv"
    refreshed_rows: list[dict[str, Any]] = []
    for row, spec in zip(rows, expected_specs):
        video_path = output_root / row["chunk_path"]
        if not video_path.exists() or video_path.stat().st_size <= 0:
            raise FileNotFoundError(f"Existing video chunk is missing: {video_path}")
        annotation_path = output_root / row["annotation_path"]
        end_frame = spec.start_frame + spec.num_frames
        chunk_frame = frame_roll[spec.start_frame:end_frame]
        chunk_onset = onset_roll[spec.start_frame:end_frame]
        atomic_save_npz(
            annotation_path,
            frame_roll=chunk_frame,
            onset_roll=chunk_onset,
            num_frames=np.int32(spec.num_frames),
            record_time=np.asarray(record_time),
            start_frame=np.int64(spec.start_frame),
            fps=np.float32(fps),
            label_schema=np.asarray(LABEL_SCHEMA),
        )
        with np.load(annotation_path, allow_pickle=False) as annotation:
            if annotation["frame_roll"].shape != (spec.num_frames, 88):
                raise RuntimeError(f"Bad frame_roll shape: {annotation_path}")
            if annotation["onset_roll"].shape != (spec.num_frames, 88):
                raise RuntimeError(f"Bad onset_roll shape: {annotation_path}")
            if np.any((annotation["onset_roll"] > 0) & (annotation["frame_roll"] == 0)):
                raise RuntimeError(f"Onset/frame invariant failed: {annotation_path}")
            if str(annotation["label_schema"].item()) != LABEL_SCHEMA:
                raise RuntimeError(f"Label schema mismatch: {annotation_path}")

        refreshed = dict(row)
        refreshed.update(
            {
                "split": local_split,
                "official_split": record["split"],
                "event_path": event_rel.as_posix(),
                "label_schema": LABEL_SCHEMA,
            }
        )
        refreshed_rows.append(refreshed)

    event_output = output_root / event_rel
    event_output.parent.mkdir(parents=True, exist_ok=True)
    event_tmp = event_output.with_name(f".{event_output.name}.tmp-{os.getpid()}")
    shutil.copyfile(source_tsv, event_tmp)
    os.replace(event_tmp, event_output)

    source_tsv_sha256 = sha256_file(source_tsv)
    if sha256_file(event_output) != source_tsv_sha256:
        raise RuntimeError(f"Copied event TSV checksum mismatch: {event_output}")
    elapsed = time.monotonic() - started
    manifest.update(
        {
            "official_split": record["split"],
            "split": local_split,
            "source_tsv": str(source_tsv),
            "source_tsv_sha256": source_tsv_sha256,
            "num_source_events": len(events),
            "event_validation": event_validation,
            "raster_stats": raster_stats,
            "label_schema": LABEL_SCHEMA,
            "label_fingerprint": label_fingerprint(source_tsv_sha256, fps),
            "labels_refreshed_at_unix": time.time(),
            "label_refresh_seconds": round(elapsed, 3),
            "num_chunks": len(refreshed_rows),
            "rows": refreshed_rows,
        }
    )
    atomic_write_json(record_manifest, manifest)
    print(
        f"[LABEL DONE] {record_time} frames={num_frames} chunks={len(rows)} "
        f"events={len(events)} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return manifest


def collect_complete_manifests(output_root: Path) -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    records_dir = output_root / "records"
    if not records_dir.exists():
        return manifests
    for path in sorted(records_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("status") == "complete":
                manifests.append(manifest)
        except Exception:
            continue
    return manifests


DATASET_FIELDS = [
    "split",
    "chunk_path",
    "annotation_path",
    "record_time",
    "official_split",
    "start_frame",
    "num_frames",
    "fps",
    "event_path",
    "label_schema",
]


def write_aggregate_state(
    output_root: Path,
    total_records: int,
    failures: list[dict[str, str]],
    status: str,
) -> None:
    manifests = collect_complete_manifests(output_root)
    rows = [row for manifest in manifests for row in manifest.get("rows", [])]
    rows.sort(key=lambda row: (row["record_time"], int(row["start_frame"])))
    atomic_write_csv(output_root / "dataset.csv", rows, DATASET_FIELDS)

    split_summary: dict[str, dict[str, int]] = {}
    for row in rows:
        split = row["split"]
        split_summary.setdefault(split, {"chunks": 0, "frames": 0})
        split_summary[split]["chunks"] += 1
        split_summary[split]["frames"] += int(row["num_frames"])
    summary = {
        "status": status,
        "updated_at_unix": time.time(),
        "total_records": total_records,
        "completed_records": len(manifests),
        "failed_records": failures,
        "total_chunks": len(rows),
        "split_summary": split_summary,
    }
    atomic_write_json(output_root / "progress.json", summary)


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    source_root = Path(args.source_root).resolve()
    metadata_path = source_root / "metadata.json"
    records = load_records(metadata_path)
    selected: list[tuple[str, dict[str, Any]]] = []
    requested = set(args.record_time or [])
    for record_time, record in sorted(records.items()):
        official_split = record.get("split")
        if official_split in EXCLUDED_SPLITS:
            continue
        if official_split not in OFFICIAL_SPLIT_TO_LOCAL:
            continue
        if requested and record_time not in requested:
            continue
        selected.append((record_time, record))
    if requested:
        found = {record_time for record_time, _ in selected}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested records missing or excluded: {missing}")
    if args.limit is not None:
        selected = selected[: args.limit]

    args_dict = vars(args).copy()
    args_dict["source_root"] = str(source_root)
    args_dict["tsv_root"] = str(Path(args.tsv_root).resolve())
    args_dict["output_root"] = str(Path(args.output_root).resolve())
    return [
        {"record_time": record_time, "record": record, "args": args_dict}
        for record_time, record in selected
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", required=True, help="downloaded PianoVAM v1.1 directory"
    )
    parser.add_argument(
        "--tsv-root", default=None, help="event TSV directory (default: <source-root>/TSV)"
    )
    parser.add_argument(
        "--output-root", required=True, help="output directory, e.g. dataset/pianovam"
    )
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--bottom-margin", type=int, default=100)
    parser.add_argument("--chunk-seconds", type=float, default=15.0)
    parser.add_argument("--overlap-frames", type=int, default=4)
    parser.add_argument("--min-chunk-frames", type=int, default=5)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--record-time", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pid-file")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Rebuild NPZ labels, manifests, and dataset.csv without touching MP4 files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.tsv_root is None:
        args.tsv_root = str(Path(args.source_root) / "TSV")
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.pid_file:
        Path(args.pid_file).write_text(f"{os.getpid()}\n", encoding="utf-8")

    jobs = build_jobs(args)
    if not jobs:
        raise RuntimeError("No PianoVAM recordings selected")

    tsv_root = Path(args.tsv_root)
    missing_tsv = [job["record_time"] for job in jobs if not (tsv_root / f"{job['record_time']}.tsv").exists()]
    if missing_tsv:
        raise FileNotFoundError(
            f"Missing {len(missing_tsv)} official TSV files under {tsv_root}; "
            f"first={missing_tsv[:5]}"
        )

    source_metadata = Path(args.source_root) / "metadata.json"
    provenance_path = output_root / "provenance.json"
    run_started = time.time()
    if args.labels_only:
        if not provenance_path.exists():
            raise FileNotFoundError(
                f"Cannot run --labels-only without existing provenance: {provenance_path}"
            )
        with provenance_path.open("r", encoding="utf-8") as handle:
            provenance = json.load(handle)
        provenance["labels"] = label_provenance()
        provenance["label_refresh"] = {
            "status": "running",
            "started_at_unix": run_started,
            "command": sys.argv,
            "hostname": os.uname().nodename,
            "pid": os.getpid(),
            "selected_records": len(jobs),
        }
    else:
        provenance = {
            "schema": "pianovam_chunks_v1",
            "created_at_unix": run_started,
            "command": sys.argv,
            "hostname": os.uname().nodename,
            "pid": os.getpid(),
            "source_metadata": str(source_metadata),
            "source_metadata_sha256": sha256_file(source_metadata),
            "selected_records": len(jobs),
            "official_split_to_local": OFFICIAL_SPLIT_TO_LOCAL,
            "excluded_splits": sorted(EXCLUDED_SPLITS),
            "video": {
                "width": args.width,
                "height": args.height,
                "fps": args.fps,
                "bottom_margin": args.bottom_margin,
                "grayscale": True,
                "codec": "h264/libx264",
                "b_frames": 0,
                "crf": args.crf,
                "preset": args.preset,
            },
            "chunking": {
                "chunk_seconds": args.chunk_seconds,
                "chunk_frames": int(round(args.chunk_seconds * args.fps)),
                "overlap_frames": args.overlap_frames,
                "stride_frames": (
                    int(round(args.chunk_seconds * args.fps)) - args.overlap_frames
                ),
                "min_chunk_frames": args.min_chunk_frames,
            },
            "labels": label_provenance(),
        }
    atomic_write_json(provenance_path, provenance)
    write_aggregate_state(output_root, len(jobs), [], "running")

    mode = "labels-only" if args.labels_only else "full"
    print(
        f"[RUN] mode={mode} host={os.uname().nodename} pid={os.getpid()} "
        f"workers={args.workers} "
        f"records={len(jobs)} output={output_root}",
        flush=True,
    )
    failures: list[dict[str, str]] = []
    worker = refresh_record_labels if args.labels_only else process_record
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_record = {
            executor.submit(worker, job): job["record_time"] for job in jobs
        }
        for future in as_completed(future_to_record):
            record_time = future_to_record[future]
            try:
                future.result()
            except BaseException as exc:
                failure = {
                    "record_time": record_time,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": "".join(traceback.format_exception(exc)),
                }
                failures.append(failure)
                eprint(f"[FAILED] {record_time}: {failure['error']}")
            write_aggregate_state(output_root, len(jobs), failures, "running")

    final_status = "complete" if not failures else "failed"
    write_aggregate_state(output_root, len(jobs), failures, final_status)
    if args.labels_only:
        with provenance_path.open("r", encoding="utf-8") as handle:
            provenance = json.load(handle)
        provenance["label_refresh"].update(
            {
                "status": final_status,
                "finished_at_unix": time.time(),
                "failed_records": [failure["record_time"] for failure in failures],
            }
        )
        atomic_write_json(provenance_path, provenance)
    if failures:
        eprint(f"[FINISH] status=failed failures={len(failures)}")
        return 1
    print(f"[FINISH] status=complete records={len(jobs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
