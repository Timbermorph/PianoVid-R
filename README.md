# PianoLite

Notes and fingers from silent overhead piano video.

PianoLite keeps one feature vector per piano key throughout the network: each rectified
frame is cut into one token per key, cross-key blocks exchange information between
neighboring keys, temporal blocks follow each key over one second of video, and two heads
read the same key-level features to predict the note state (onset, key hold, offset, MIDI
velocity) and the finger for every key and frame. It is trained on PianoVid-R, 39.6 h of
overhead video from 80 pianists with MIDI recorded by the piano and fingering labels.

Project page: https://timbermorph.github.io/PianoLite/ · Paper: coming soon

## Installation

```bash
conda create -n pianolite python=3.9 && conda activate pianolite
pip install -r requirements.txt
```

All commands are run from the repository root.

## Transcribe a video

```bash
python predict.py --config configs/pianovid_r/pianolite_joint.yml \
    --weights checkpoints/pianolite_joint_pianovid_r.pth --video my_video.mp4 --out-dir outputs/my_video --musicxml
python tools/notation/render_sheets.py outputs/my_video/notes.musicxml --out-dir outputs/my_video/sheets
```

The input is an overhead video already rectified to the 800 x 144 keyboard view at 25 fps.
To rectify your own recording, copy `tools/rectification/template.json`, enter the video
size and the four corners of the keyboard, and run
`python tools/rectification/rectify_video.py raw.mp4 my_video.mp4 --config my_camera.json`.
The output is `notes.csv` (onset, offset, pitch, velocity, finger, hand), `notes.mid` (one
track per hand) and a fingered MusicXML score. The notation is produced without audio or a
reference score (beat tracking from the predicted onsets), so it is a rough transcription
of the performance rather than an engraved score.

## Checkpoints

See [`checkpoints/README.md`](checkpoints/README.md) for the list of trained models, their
decoding thresholds and download links. Put the downloaded files in `checkpoints/`.

## Data

See [`dataset/README.md`](dataset/README.md): PianoVid-R (download link coming soon),
and the preprocessing of PianoVAM and R3s, which are obtained from their own releases.

## Train and evaluate

Set `dataset.data_root` in the config to the prepared dataset, then

```bash
python -m pianolite.train --config configs/pianovid_r/pianolite_joint.yml
python -m pianolite.evaluate --config configs/pianovid_r/pianolite_joint.yml --weights runs/pianolite_joint_pianovid_r/last.pth
python -m pianolite.fingering --config configs/pianovid_r/pianolite_joint.yml --weights runs/pianolite_joint_pianovid_r/last.pth \
    --threshold <onset threshold> --termination-threshold <termination threshold>
```

`scripts/train_and_evaluate.sh <config>` runs the three steps. Training writes
`runs/<experiment>/last.pth` after every epoch and resumes from it if restarted; the
final-epoch checkpoint is evaluated. Training the joint model takes about 3 h 45 min on one
H100 GPU. The evaluation selects the onset threshold on the validation split by onset F1 at
50 ms, then the note termination threshold by +Off F1 at 50 ms, and reports the test split
at both. Scores are note F1 per recording, macro-averaged over recordings: Frame (60 Hz),
On50, On100, +Off50, +Off100, +Vel50, +Vel100. Fingering reports finger and hand accuracy
at the labeled onsets and the joint scores +Finger50 and +Hand50.

For transfer, the source model's thresholds are reused on the target (no selection on the
target data). This evaluates zero-shot transfer to PianoVAM and R3s and then runs the
few-shot adaptation:

```bash
bash scripts/transfer.sh checkpoints/pianolite_transcription_pianovid_r.pth 0.70 0.70
```

## Configs

| Experiment | Configs |
|---|---|
| Joint transcription and fingering on PianoVid-R | `pianovid_r/pianolite_joint.yml` |
| Transcription only on PianoVid-R (transfer source) | `pianovid_r/pianolite_transcription.yml` |
| Per-key linear fingering head | `pianovid_r/pianolite_linear_finger_head.yml` |
| Zero-shot transfer to PianoVAM and R3s | `transfer/pianovid_r_to_pianovam.yml`, `transfer/pianovid_r_to_r3s.yml` |
| Few-shot adaptation to PianoVAM (1 / 3 / 10 / 30 recordings) | `fewshot/pianovam_k{1,3,10,30}.yml` |
| Training and testing within PianoVAM | `pianovam/pianolite_transcription.yml` |
| Architecture ablations (each changes one component of the transcription-only model) | `ablations/*.yml` |

## Results of the released checkpoints

Test split, decoded at the thresholds selected on the validation split
(`python -m pianolite.evaluate`). The values differ from the paper by up to about 1.7 points
because the released models are a different training run of the same recipe.

| Model | Test set | Frame | On50 | On100 | +Off50 | +Vel50 | Finger | Hand | +Finger50 |
|---|---|---|---|---|---|---|---|---|---|
| `pianolite_joint_pianovid_r` | PianoVid-R | 84.8 | 90.9 | 93.9 | 86.9 | 59.9 | 80.5 | 95.8 | 73.2 |
| `pianolite_transcription_pianovid_r` | PianoVid-R | 84.8 | 91.0 | 93.9 | 86.9 | 60.2 | | | |
| `pianolite_transcription_pianovid_r`, zero-shot | PianoVAM | 55.8 | 29.9 | 70.9 | 10.8 | 18.1 | | | |
| `pianolite_transcription_pianovid_r`, zero-shot | R3s | 39.8 | 8.3 | 53.4 | 3.0 | 4.3 | | | |
| `pianolite_transcription_pianovam` | PianoVAM | 90.0 | 92.8 | 96.9 | 85.9 | 73.4 | | | |

Few-shot adaptation to PianoVAM, On50 after 3k / 10k updates: 1 recording 77.0 / 76.7,
3 recordings 84.7 / 85.9, 10 recordings 83.8 / 85.3, 30 recordings 84.9 / 87.1.

The fingering accuracy above uses all labeled test onsets of the model; the paper uses the
onsets labeled for every compared system, which differs by at most 0.2 points. The
PianoVAM scores use this repository's evaluator; the paper scores in-domain PianoVAM with the
V2N scorer, which treats velocity differently.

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
