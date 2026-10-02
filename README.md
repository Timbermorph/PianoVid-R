# PianoLite

Notes and fingers from silent overhead piano video.

PianoLite keeps one feature vector per piano key throughout the network: each rectified
frame is cut into one token per key, cross-key blocks exchange information between
neighboring keys, temporal blocks follow each key over one second of video, and two heads
read the same key-level features to predict the note state (onset, key hold, offset, MIDI
velocity) and the finger for every key and frame.

Project page: https://timbermorph.github.io/PianoLite/ · Paper: coming soon

## Installation

```bash
conda create -n pianolite python=3.9 && conda activate pianolite
pip install -r requirements.txt
```

Tested with Python 3.9 and PyTorch 2.6 (CUDA 12.4). All commands are run from the
repository root.

## Data

[`dataset/README.md`](dataset/README.md) describes the data layout, the PianoVid-R
download (coming soon) and its terms of use, and how to prepare PianoVAM and R3s from their
own releases. Set `dataset.data_root` in a config to the prepared directory.

## Checkpoints

[`checkpoints/README.md`](checkpoints/README.md) lists the trained models, the config each
one belongs to and its decoding thresholds. Download the files into `checkpoints/`. For
transcribing new videos, use

- `pianolite_joint_pianovid_r.pth`: notes and fingers (config
  `configs/pianovid_r/pianolite_joint.yml`);
- `pianolite_transcription_pianovid_r.pth`: notes only (config
  `configs/pianovid_r/pianolite_transcription.yml`).

To load a checkpoint in Python:

```python
from pianolite.model import build_model
from pianolite.train import load_config
from pianolite.evaluate import load_checkpoint

net = build_model(load_config("configs/pianovid_r/pianolite_joint.yml")["model"])
load_checkpoint(net, "checkpoints/pianolite_joint_pianovid_r.pth")
```

## Inference

The input is an overhead video rectified to the 800 x 144 keyboard view at 25 fps. To
rectify your own recording, copy `tools/rectification/template.json`, enter the video size
and the four corners of the keyboard, and run

```bash
python tools/rectification/rectify_video.py raw.mp4 my_video.mp4 --config my_camera.json
```

Then transcribe it:

```bash
python predict.py --config configs/pianovid_r/pianolite_joint.yml \
    --weights checkpoints/pianolite_joint_pianovid_r.pth --video my_video.mp4 --out-dir outputs/my_video --musicxml
python tools/notation/render_sheets.py outputs/my_video/notes.musicxml --out-dir outputs/my_video/sheets
```

The output is `notes.csv` (onset, offset, pitch, velocity, finger, hand), `notes.mid` (one
track per hand) and, with `--musicxml`, a fingered MusicXML score, rendered to SVG/PDF by
`render_sheets.py`. `--threshold` and `--termination-threshold` set the decoding
thresholds; the defaults are those of the PianoVid-R checkpoints. The notation is produced
without audio or a reference score (beat tracking from the predicted onsets), so it is a
rough transcription of the performance.

## Training and evaluation

```bash
python -m pianolite.train --config configs/pianovid_r/pianolite_joint.yml
python -m pianolite.evaluate --config configs/pianovid_r/pianolite_joint.yml --weights runs/pianolite_joint_pianovid_r/last.pth
```

`scripts/train_and_evaluate.sh <config>` trains, selects the decoding thresholds on the
validation split, evaluates the test split and, for the joint model, evaluates fingering.
Training writes `runs/<experiment>/last.pth` after every epoch and resumes from it if
restarted. `configs/` holds the configs for PianoVid-R, PianoVAM, transfer, few-shot
adaptation (`scripts/transfer.sh`) and the architecture ablations.

## License

The code is released under the [MIT License](LICENSE). The checkpoints and the PianoVid-R
dataset have their own licenses, listed in `checkpoints/README.md` and `dataset/README.md`.

## Citation

Coming soon.

## Acknowledgments

The PianoVAM preprocessing follows the rectification of the
[V2N](https://github.com/yonghyunk1m/V2N) code (MIT License), and the R3s test set is the
one released with V2N. We thank the authors of PianoVAM, R3 and V2N for releasing their data
and code.
