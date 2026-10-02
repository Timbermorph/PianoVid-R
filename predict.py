#!/usr/bin/env python3
"""Transcribe a rectified overhead piano video into notes with fingers.

    python predict.py --config configs/pianovid_r/pianolite_joint.yml --weights checkpoints/pianolite_joint_pianovid_r.pth \
        --video my_video_800x144.mp4 --out-dir outputs/my_video

The video must already be rectified to the 800 x 144 keyboard view at 25 fps
(`tools/rectification/rectify_video.py`). Writes notes.csv (onset, offset, MIDI pitch,
velocity, finger, hand), notes.mid (right and left hand as two tracks) and, with
--musicxml, a fingered score. Without a fingering head, only the notes are written.
The default thresholds are the ones selected on the PianoVid-R validation split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnF
import torchvision.transforms.functional as F
from decord import VideoReader, bridge, cpu

from pianolite.decode import VELOCITY, decode_notes
from pianolite.evaluate import load_checkpoint
from pianolite.fingering import predicted_fingers
from pianolite.model import build_model
from pianolite.notation import notes_to_rows, track_beats_from_onsets, write_csv, write_midi_two_hands, write_musicxml
from pianolite.train import load_config

bridge.set_bridge("torch")
FPS = 25.0


def load_frames(path: str) -> torch.Tensor:
    """Grayscale frames [N, 1, 144, 810]: width resized to 88 x 9 px and padded by 9 px."""
    vr = VideoReader(path, ctx=cpu(0))
    if abs(vr.get_avg_fps() - FPS) > 0.5:
        print(f"[predict] warning: the video runs at {vr.get_avg_fps():.2f} fps; the model expects 25 fps")
    frames = vr.get_batch(list(range(len(vr)))).permute(0, 3, 1, 2).float().div_(255.0)
    frames = F.rgb_to_grayscale(frames, num_output_channels=1)
    if frames.shape[-2] != 144:
        raise SystemExit(f"expected a rectified 144-px-high frame, got {tuple(frames.shape[-2:])}")
    frames = F.resize(frames, [144, 792], antialias=True)
    return nnF.pad(frames, (9, 9), mode="constant", value=0.0)


@torch.no_grad()
def predict(net, frames: torch.Tensor, device, clip_len: int = 25, stride: int = 21, batch: int = 32):
    """Overlapping windows over the whole video, averaged per frame. Returns probabilities
    [N, 4, 88] and, with a fingering head, finger probabilities [N, 88, 11]."""
    n = frames.shape[0]
    if n < clip_len:
        raise SystemExit(f"the video has {n} frames; at least {clip_len} are needed")
    starts = list(range(0, n - clip_len + 1, stride))
    if starts[-1] != n - clip_len:
        starts.append(n - clip_len)
    probs = np.zeros((n, 4, 88), np.float32)
    fingers = np.zeros((n, 88, 11), np.float32) if net.finger_head is not None else None
    counts = np.zeros(n, np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, len(starts), batch):
        group = starts[i:i + batch]
        x = torch.stack([frames[s:s + clip_len] for s in group]).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            logits = net(x).float()
        p = logits.clone()
        p[:, :, :VELOCITY] = logits[:, :, :VELOCITY].sigmoid()
        p[:, :, VELOCITY] = logits[:, :, VELOCITY].clamp(0.0, 1.0)
        p = p.cpu().numpy()
        f = net.last_finger_logits.float().softmax(-1).cpu().numpy() if fingers is not None else None
        for j, s in enumerate(group):
            probs[s:s + clip_len] += p[j]
            if fingers is not None:
                fingers[s:s + clip_len] += f[j]
            counts[s:s + clip_len] += 1
    probs /= counts[:, None, None]
    if fingers is not None:
        fingers /= counts[:, None, None]
    return probs, fingers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True, help="rectified 800 x 144 video at 25 fps")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.70, help="onset threshold")
    parser.add_argument("--termination-threshold", type=float, default=0.70, help="note termination threshold")
    parser.add_argument("--musicxml", action="store_true", help="also write a fingered MusicXML score")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(load_config(args.config)["model"]).to(device)
    load_checkpoint(net, args.weights)
    probs, finger_probs = predict(net, load_frames(args.video), device)
    intervals, pitches, velocities, _ = decode_notes(probs, args.threshold, 0, FPS, args.termination_threshold)
    order = np.lexsort((pitches, intervals[:, 0]))
    intervals, pitches, velocities = intervals[order], pitches[order], velocities[order]
    if finger_probs is not None:
        fingers, confidence = predicted_fingers(finger_probs, intervals, pitches, 0, FPS)
    else:
        fingers, confidence = np.zeros(len(pitches), dtype=np.int64), None
    rows = notes_to_rows(intervals, pitches, velocities, fingers, confidence)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "notes.csv", rows)
    if finger_probs is not None:
        write_midi_two_hands(out / "notes.mid", rows)
        if args.musicxml:
            write_musicxml(out / "notes.musicxml", rows, beat_times=track_beats_from_onsets(rows),
                           title=Path(args.video).stem)
    else:
        import pretty_midi
        midi = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(program=0)
        for (on, off), p, v in zip(intervals, pitches, velocities):
            piano.notes.append(pretty_midi.Note(int(max(1, min(127, round(v)))), int(p), float(on), float(off)))
        midi.instruments.append(piano)
        midi.write(str(out / "notes.mid"))
    print(f"[predict] {len(rows)} notes -> {out}")


if __name__ == "__main__":
    main()
