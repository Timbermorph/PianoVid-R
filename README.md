# A Video Dataset and Key-Aligned Model for Visual Piano Transcription and Fingering Recognition

Jianzhe Liu\*, Danqing Chen\*, Inken Grüner, A. Sophia Koepke
Technical University of Munich · MCML · University of Tübingen, Tübingen AI Center

[Paper (arXiv)](https://arxiv.org/abs/XXXX.XXXXX) · [Project page](https://timbermorph.github.io/PianoLite/) · [PianoVid-R dataset](https://huggingface.co/datasets/Timbermorph/PianoVid-R) · [Checkpoints](https://github.com/Timbermorph/PianoLite/releases/tag/v1.0)

![PianoLite](assets/overview.png)

PianoLite reads a silent overhead video of a piano performance and writes down which notes
are played and which finger plays each of them. Each video frame is cut into one strip per
piano key, and the network keeps one feature vector per key from the first layer to the
last: neighboring keys exchange information within a frame, and each key is tracked over
one second of video. Two heads read the same per-key features, one for the notes (onset, key
hold, key release, MIDI velocity) and one for the finger. The notes and fingers can be
exported together as a fingered score.

The model is trained on PianoVid-R, a dataset we recorded for this task: 80 pianists on one
Yamaha Disklavier, filmed from above, with every note recorded by the piano itself. The
model trained on PianoVid-R also transfers to other pianos and cameras, and a few minutes of
video from a new piano are enough to adapt it.

## PianoVid-R

Each recording pairs overhead video with the MIDI recorded by the Disklavier, so onsets, key
releases and velocities come from the instrument rather than from audio transcription. Video
and MIDI are aligned to within one frame for almost every recording. Fingering labels are
derived from the video by reconstructing the hands in 3D and matching fingertips to the
keys at each onset; a manual check agrees with 95.6% of them, and every disagreement is on
the correct hand. All pianists consented to the recording and its release.

| | Hours | Pianists | Onsets | Note labels | Finger labels |
|---|---|---|---|---|---|
| PianoVid-R | 39.6 | 80 | 814,554 | recorded MIDI | 98% of onsets |

| Split | Recordings | Pianists | Hours | Onsets | Onsets / s |
|---|---|---|---|---|---|
| Train | 80 | 58 | 25.8 | 398k | 4.3 |
| Val | 12 | 10 | 5.6 | 145k | 7.2 |
| Test | 18 | 12 | 8.2 | 272k | 9.2 |

The splits share no pianist, and the densest playing is in the test split. The release
contains the rectified 800 x 144 grayscale video at 25 fps in 15-second chunks, one
per-frame label file per chunk, one note list per recording, and the fingering labels:

```
dataset/pianovid_r/
  dataset.csv                          one row per chunk: split, paths, recording, start frame
  videos/<recording>/chunk_<i>.mp4
  annotations/<recording>/chunk_<i>.npz   onset / key hold / offset / velocity rolls, [frames, 88]
  events/<recording>.tsv               onset, key release, note, velocity in seconds
  finger_labels/<tag>.npz              finger per onset: 1-5 left hand, 6-10 right hand
```

Download it from [Hugging Face](https://huggingface.co/datasets/Timbermorph/PianoVid-R) into
`dataset/pianovid_r/`. The other two datasets of the paper are prepared from their own
releases: for [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (transfer
and few-shot adaptation)

```bash
python tools/data/preprocess_pianovam.py --source-root <PianoVAM_v1> --output-root dataset/pianovam
python tools/data/add_pianovam_offset_velocity.py --root dataset/pianovam
python tools/data/make_fewshot_csv.py --root dataset/pianovam
```

and for the R3s test set released with [V2N](https://github.com/yonghyunk1m/V2N)
(zero-shot transfer)

```bash
python tools/data/preprocess_r3s.py --hdf5 <R3s_test>/r3.hdf5 --labels <r3s>/TSV_original --dataset r3s --output-root dataset/r3s
```

Each prepared dataset has the same layout as PianoVid-R; point `dataset.data_root` in the
config to its directory.

## Installation

```bash
conda create -n pianolite python=3.9 && conda activate pianolite
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.6 and CUDA 12.4. Run all commands from the repository
root.

## Checkpoints

Download the files from the [release](https://github.com/Timbermorph/PianoLite/releases/tag/v1.0)
into `checkpoints/`.

| File | Predicts | Trained on | Config | Thresholds |
|---|---|---|---|---|
| `pianolite_joint_pianovid_r.pth` | notes and fingers | PianoVid-R | `pianovid_r/pianolite_joint.yml` | 0.70 / 0.70 |
| `pianolite_transcription_pianovid_r.pth` | notes | PianoVid-R | `pianovid_r/pianolite_transcription.yml` | 0.70 / 0.70 |
| `pianolite_transcription_pianovam.pth` | notes | PianoVAM | `pianovam/pianolite_transcription.yml` | 0.65 / 0.70 |
| `pianolite_fewshot_pianovam_k{1,3,10,30}.pth` | notes | PianoVid-R, then 1 / 3 / 10 / 30 PianoVAM recordings | `fewshot/pianovam_k{1,3,10,30}.yml` | 0.70 / 0.70 (k1: 0.65 / 0.70) |

The first one is the model for new videos. The thresholds are the onset and note-termination
thresholds selected on the validation split of each checkpoint's training data; pass them to
`predict.py`, and to `pianolite.evaluate --skip-val` for transfer. The few-shot files are
taken after 10k fine-tuning updates; the release also holds `_3k` versions after 3k updates
(all 0.70 / 0.70).

## Transcribe a video

The input is an overhead video rectified to the 800 x 144 keyboard view. To rectify your
own recording, copy `tools/rectification/template.json`, fill in the video size and the
four corners of the keyboard, and run:

```bash
python tools/rectification/rectify_video.py raw.mp4 my_video.mp4 --config my_camera.json
```

Then predict the notes and fingers, and render the score:

```bash
python predict.py --config configs/pianovid_r/pianolite_joint.yml \
    --weights checkpoints/pianolite_joint_pianovid_r.pth \
    --video my_video.mp4 --out-dir outputs/my_video --musicxml
python tools/notation/render_sheets.py outputs/my_video/notes.musicxml --out-dir outputs/my_video/sheets
```

This writes `notes.csv` (onset, offset, pitch, velocity, finger, hand), `notes.mid` (one
track per hand), `notes.musicxml` (fingered score) and the rendered pages. The rhythm and
bar lines are estimated from the predicted onsets alone.

## Train and evaluate

```bash
bash scripts/train_and_evaluate.sh configs/pianovid_r/pianolite_joint.yml
```

This trains the joint model, selects the decoding thresholds on the validation split,
evaluates transcription on the test split and then fingering. The two steps can also be run
on their own:

```bash
python -m pianolite.train --config configs/pianovid_r/pianolite_joint.yml
python -m pianolite.evaluate --config configs/pianovid_r/pianolite_joint.yml --weights runs/pianolite_joint_pianovid_r/last.pth
```

Training writes `runs/<experiment>/last.pth` after every epoch and resumes from it. The
configs for the paper are in `configs/`: `pianovid_r/` (joint, transcription only, linear
fingering head), `pianovam/` (in-domain), `transfer/` and `fewshot/` (zero-shot transfer
and adaptation, run with `scripts/transfer.sh`), and `ablations/`.

## Citation

```bibtex
@article{liu2026pianolite,
  title   = {A Video Dataset and Key-Aligned Model for Visual Piano Transcription and Fingering Recognition},
  author  = {Liu, Jianzhe and Chen, Danqing and Gr{\"u}ner, Inken and Koepke, A. Sophia},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License and acknowledgments

The code is released under the [MIT License](LICENSE). PianoVid-R and the checkpoints are
released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for
non-commercial research; please do not attempt to identify the pianists and do not
redistribute the videos.

We thank the 80 pianists who performed for PianoVid-R, and the authors of
[PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1),
[R3](https://www.jku.at/en/institute-of-computational-perception/research/projects/rach3/) and [V2N](https://github.com/yonghyunk1m/V2N) for
releasing their data and code; the PianoVAM preprocessing follows the rectification of the
V2N code.
