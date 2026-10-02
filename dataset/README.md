# Datasets

Put each dataset in its own directory here (or anywhere else) and set `dataset.data_root`
in the config to that directory. `csv_path` and `finger_label_dir` in the configs are
relative to `data_root`.

All datasets share one layout: rectified 800 x 144 grayscale video at 25 fps, cut into
15-second chunks (375 frames, consecutive chunks overlap by 4 frames), with one label file
per chunk and one note list per recording.

```
<data_root>/
  dataset.csv                          index, one row per chunk
  videos/<recording>/chunk_<i>.mp4
  annotations/<recording>/chunk_<i>.npz
  events/<recording>.tsv
  finger_labels/<tag>.npz              PianoVid-R only
```

`dataset.csv` columns: `split` (train / val / test), `chunk_path`, `annotation_path`,
`record_time` (recording id), `start_frame` (first frame of the chunk in the recording),
`num_frames`, `fps`, `event_path`, and optionally `label_start_frame` (the chunk's first
frame on the timeline of the event file, if it differs from `start_frame`).

Annotation files hold `[num_frames, 88]` arrays: `onset_roll` (1 at the onset frame),
`frame_roll` (1 while the key is held), `offset_roll` (1 at the key-release frame),
`velocity_roll` (MIDI velocity at the onset frame) and `velocity_mask`. Event files are
tab-separated with a header `# onset key_offset frame_offset note velocity` (seconds;
`key_offset` is the physical key release used as the offset reference). Fingering files
hold `finger_roll` `[num_frames, 88]` with 0 = no onset, 1-5 = left thumb..little finger,
6-10 = right thumb..little finger, 255 = unknown.

## PianoVid-R

80 pianists, 39.6 h, MIDI recorded by a Yamaha Disklavier, fingering labels for 98% of
the onsets, pianist-disjoint splits. All pianists consented to the recording and its
release.

Download: coming soon (the link will also be posted on the
[project page](https://timbermorph.github.io/PianoLite/)).

License: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). By using the
dataset you also agree to the following terms:

- Use it for non-commercial research and teaching only.
- Do not attempt to identify the pianists, and do not redistribute the videos outside the
  official download; point others to the official download instead.
- Cite the paper in work that uses the dataset.
- If a pianist withdraws consent, the affected recordings are removed in the next release;
  please delete them from your copy when notified.

Contact: jianzhe.liu@tum.de

## PianoVAM (transfer, few-shot adaptation, in-domain comparison)

Download PianoVAM v1.1 from [Hugging Face](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1)
(license CC BY-NC-SA 4.0), then:

```bash
python tools/data/preprocess_pianovam.py --source-root <PianoVAM_v1> --output-root dataset/pianovam
python tools/data/add_pianovam_offset_velocity.py --root dataset/pianovam   # writes dataset_multitask.csv
python tools/data/make_fewshot_csv.py --root dataset/pianovam               # writes fewshot_k{1,3,10,30}.csv
```

The rectification follows the four keyboard corners in PianoVAM's metadata, as in the V2N
preprocessing.

## R3s (zero-shot transfer only)

The R3s test set consists of the 74 rectified recordings released with
[V2N](https://github.com/yonghyunk1m/V2N) (download: see its `r3_package/README.md`):

```bash
python tools/data/preprocess_r3s.py --hdf5 <R3s_test>/r3.hdf5 --labels <r3s>/TSV_original \
    --dataset r3s --output-root dataset/r3s
```

## Your own video

`predict.py` takes a single rectified video; see `tools/rectification/` to rectify a
recording from its four keyboard corners.
