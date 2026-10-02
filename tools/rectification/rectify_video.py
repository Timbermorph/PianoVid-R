#!/usr/bin/env python3
"""Rectify overhead piano video (or images) to the 800 x 144 keyboard view PianoLite expects.

    python tools/rectification/rectify_video.py input.mp4 output.mp4 --config my_camera.json

A geometry config gives the input size, an optional crop and 180-degree rotation, and the
four corners of the 88-key bed (left-top, right-top, right-bottom, left-bottom) in the
cropped frame. Copy `template.json`, fill in your video's size and keyboard corners, and
run the script; `pianovid_r.json` is the fixed camera of PianoVid-R.

The perspective warp is evaluated at a high intermediate resolution with cubic
interpolation and then area-downsampled to 800 x 144, with the keyboard spanning the full
width and about 46 rows below it kept for the hands and wrists. Output video is H.264 at
25 fps by default.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "pianovid_r.json"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rectify overhead piano video to the 800x144 PianoLite view."
    )
    parser.add_argument("input", type=Path, help="Input image, video, or directory")
    parser.add_argument("output", type=Path, help="Output file or directory")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Geometry config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Output video FPS; defaults to the value in the config (25)",
    )
    color = parser.add_mutually_exclusive_group()
    color.add_argument(
        "--grayscale",
        action="store_true",
        help="Write one-channel images and grayscale videos",
    )
    color.add_argument(
        "--color",
        action="store_true",
        help="Force color output even if a later config changes its default",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow replacement of existing outputs"
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="H.264 constant-rate factor for video output (default: 18)",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        help="ffmpeg libx264 preset for video output (default: medium)",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    if int(config.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported schema_version in {path}")

    input_cfg = config["input"]
    output_cfg = config["output"]
    if len(input_cfg["crop_xywh"]) != 4:
        raise ValueError("input.crop_xywh must contain [x, y, width, height]")

    source = config["source_keybed_points_after_crop_and_rotation"]["points"]
    sampling_cfg = output_cfg["sampling"]
    target = sampling_cfg["intermediate_target_keybed_points"]
    if np.asarray(source).shape != (4, 2) or np.asarray(target).shape != (4, 2):
        raise ValueError("Source and target keybed points must both be 4x2")
    if sampling_cfg.get("pipeline") != "high_resolution_cubic_warp_then_area_downsample":
        raise ValueError(f"Unsupported sampling pipeline in {path}")
    return config


class Rectifier:
    def __init__(self, config: dict[str, Any], grayscale: bool):
        self.config = config
        self.grayscale = grayscale

        input_cfg = config["input"]
        output_cfg = config["output"]
        self.input_width = int(input_cfg["width"])
        self.input_height = int(input_cfg["height"])
        self.crop_x, self.crop_y, self.crop_w, self.crop_h = map(
            int, input_cfg["crop_xywh"]
        )
        self.rotate_180 = bool(input_cfg["rotate_180_after_crop"])
        self.output_width = int(output_cfg["width"])
        self.output_height = int(output_cfg["height"])
        sampling_cfg = output_cfg["sampling"]
        self.intermediate_width = int(sampling_cfg["intermediate_width"])
        self.intermediate_height = int(sampling_cfg["intermediate_height"])
        if self.intermediate_width < self.output_width or self.intermediate_height < self.output_height:
            raise ValueError("Intermediate dimensions must not be smaller than final output")

        source = np.asarray(
            config["source_keybed_points_after_crop_and_rotation"]["points"],
            dtype=np.float32,
        )
        target = np.asarray(
            sampling_cfg["intermediate_target_keybed_points"], dtype=np.float32
        )
        self.transform = cv2.getPerspectiveTransform(source, target)

        interpolation_name = str(sampling_cfg["warp_interpolation"]).lower()
        interpolation = {
            "area": cv2.INTER_AREA,
            "cubic": cv2.INTER_CUBIC,
            "lanczos4": cv2.INTER_LANCZOS4,
            "linear": cv2.INTER_LINEAR,
            "nearest": cv2.INTER_NEAREST,
        }
        if interpolation_name not in interpolation:
            raise ValueError(f"Unknown interpolation: {interpolation_name}")
        self.warp_interpolation = interpolation[interpolation_name]

        downsample_name = str(sampling_cfg["downsample_interpolation"]).lower()
        if downsample_name not in interpolation:
            raise ValueError(f"Unknown downsample interpolation: {downsample_name}")
        self.downsample_interpolation = interpolation[downsample_name]

        border_name = str(output_cfg.get("border_mode", "replicate")).lower()
        border_modes = {
            "constant": cv2.BORDER_CONSTANT,
            "reflect": cv2.BORDER_REFLECT,
            "replicate": cv2.BORDER_REPLICATE,
        }
        if border_name not in border_modes:
            raise ValueError(f"Unknown border_mode: {border_name}")
        self.border_mode = border_modes[border_name]

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.ndim not in (2, 3):
            raise ValueError("Input frame is empty or has an unsupported shape")
        height, width = frame.shape[:2]
        if (width, height) != (self.input_width, self.input_height):
            raise ValueError(
                f"Expected {self.input_width}x{self.input_height}, got {width}x{height}. "
                "The configured coordinates must not be scaled silently."
            )

        x1 = self.crop_x + self.crop_w
        y1 = self.crop_y + self.crop_h
        roi = frame[self.crop_y:y1, self.crop_x:x1]
        if roi.shape[:2] != (self.crop_h, self.crop_w):
            raise ValueError(f"Crop is outside the input frame: got ROI {roi.shape}")
        if self.rotate_180:
            roi = cv2.flip(roi, -1)

        rectified_high_resolution = cv2.warpPerspective(
            roi,
            self.transform,
            (self.intermediate_width, self.intermediate_height),
            flags=self.warp_interpolation,
            borderMode=self.border_mode,
        )
        rectified = cv2.resize(
            rectified_high_resolution,
            (self.output_width, self.output_height),
            interpolation=self.downsample_interpolation,
        )
        if self.grayscale and rectified.ndim == 3:
            rectified = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
        return rectified


def require_replace_permission(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists (pass --overwrite to replace it): {path}")


def process_image(
    input_path: Path, output_path: Path, rectifier: Rectifier, overwrite: bool
) -> int:
    require_replace_permission(output_path, overwrite)
    frame = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"OpenCV could not decode image: {input_path}")
    result = rectifier.rectify(frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_options: list[int] = []
    if output_path.suffix.lower() == ".png":
        # PNG compression changes file size only; it does not alter pixels.
        write_options = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    if not cv2.imwrite(str(output_path), result, write_options):
        raise RuntimeError(f"OpenCV could not write image: {output_path}")
    return 1


def ffmpeg_command(
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    grayscale: bool,
    overwrite: bool,
    crf: int,
    preset: str,
) -> list[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for video output but was not found")
    input_pixel_format = "gray" if grayscale else "bgr24"
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        input_pixel_format,
        "-s:v",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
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
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def process_video(
    input_path: Path,
    output_path: Path,
    rectifier: Rectifier,
    fps_out: float,
    overwrite: bool,
    crf: int,
    preset: str,
) -> int:
    require_replace_permission(output_path, overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {input_path}")
    fps_in = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps_in) or fps_in <= 0:
        capture.release()
        raise RuntimeError(f"Invalid source FPS {fps_in}: {input_path}")
    if fps_out <= 0 or fps_out > fps_in + 1e-6:
        capture.release()
        raise ValueError(f"Output FPS must be in (0, {fps_in}], got {fps_out}")

    command = ffmpeg_command(
        output_path,
        rectifier.output_width,
        rectifier.output_height,
        fps_out,
        rectifier.grayscale,
        overwrite,
        crf,
        preset,
    )
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    if encoder.stdin is None:
        capture.release()
        encoder.kill()
        raise RuntimeError("Could not open the ffmpeg input pipe")

    input_index = -1
    output_index = -1
    written = 0
    try:
        while True:
            ok = capture.grab()
            if not ok:
                break
            input_index += 1
            output_due = int(input_index / fps_in * fps_out)
            if output_due <= output_index:
                continue

            ok, frame = capture.retrieve()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to retrieve input frame {input_index}")
            result = rectifier.rectify(frame)
            encoder.stdin.write(np.ascontiguousarray(result).tobytes())
            output_index += 1
            written += 1
    except BaseException:
        capture.release()
        if not encoder.stdin.closed:
            encoder.stdin.close()
        if encoder.poll() is None:
            encoder.terminate()
        encoder.wait()
        raise

    capture.release()
    encoder.stdin.close()

    return_code = encoder.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with status {return_code}: {output_path}")
    if written == 0:
        raise RuntimeError(f"No frames were written: {input_path}")
    return written


def output_for_directory(input_root: Path, output_root: Path, source: Path) -> Path:
    relative = source.relative_to(input_root)
    if source.suffix.lower() in VIDEO_SUFFIXES:
        relative = relative.with_suffix(".mp4")
    return output_root / relative


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    default_gray = bool(config["output"].get("grayscale_default", False))
    grayscale = args.grayscale or (default_gray and not args.color)
    fps_out = float(args.fps if args.fps is not None else config["output"]["fps"])
    rectifier = Rectifier(config, grayscale=grayscale)

    if args.input.is_file():
        suffix = args.input.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            count = process_image(args.input, args.output, rectifier, args.overwrite)
        elif suffix in VIDEO_SUFFIXES:
            count = process_video(
                args.input,
                args.output,
                rectifier,
                fps_out,
                args.overwrite,
                args.crf,
                args.preset,
            )
        else:
            raise ValueError(f"Unsupported input suffix: {args.input.suffix}")
        print(
            f"Wrote {args.output} ({count} frame(s), "
            f"geometry={config['geometry_id']}, grayscale={grayscale})"
        )
        return 0

    if not args.input.is_dir():
        raise FileNotFoundError(args.input)
    if args.output.exists() and not args.output.is_dir():
        raise NotADirectoryError(args.output)
    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if output_root == input_root or input_root in output_root.parents:
        raise ValueError("For directory mode, output must not be inside the input tree")

    sources = sorted(
        path
        for path in args.input.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES
    )
    if not sources:
        raise RuntimeError(f"No supported images or videos found under {args.input}")

    total_frames = 0
    for index, source in enumerate(sources, start=1):
        destination = output_for_directory(args.input, args.output, source)
        print(f"[{index}/{len(sources)}] {source} -> {destination}")
        if source.suffix.lower() in IMAGE_SUFFIXES:
            total_frames += process_image(source, destination, rectifier, args.overwrite)
        else:
            total_frames += process_video(
                source,
                destination,
                rectifier,
                fps_out,
                args.overwrite,
                args.crf,
                args.preset,
            )
    print(
        f"Completed {len(sources)} file(s), {total_frames} output frame(s), "
        f"geometry={config['geometry_id']}, grayscale={grayscale}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BrokenPipeError, KeyboardInterrupt):
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
