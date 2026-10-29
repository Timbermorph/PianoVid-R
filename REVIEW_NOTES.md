# Academic review version

Branch: `academic-review`, based on `interactive-preview` (`51d5909`), with the
academic title, author and abstract layout from `gh-pages` (`8be367b`). Both
previous branches and their local files are retained. No deployment is made.

Open `index.html`, or run `python3 scripts/preview.py` in this folder.
There is no build step, external font, analytics or third-party JavaScript.
The included preview server supports byte ranges for video seeking.

## Content

Order: performances, abstract, method, dataset, results, scores, citation.
The take-away cards, numbered chapter subtitles, generalization section and
unseen-piano experiment controls are removed. Training examples remain
`train_1`, `train_2`, `train_4` (Slow, Moderate, Fast). The dataset introduction
connects the range of pianist experience and musical difficulty to these clips.

Method follows Fig. 1: key-aligned columns, projection, key/time embedding,
per-key features, `CCTCCTCCTCC`, LayerNorm and two parallel heads. Cross-key
attention acts across neighboring keys; temporal convolution acts over time.
The five input frames in `assets/method/` are rectified frames 30–34 of the
Moonlight demo (800×126), so the demo's measured key bounds apply exactly.
The SVG rotates the image +90°: hands left, keys right. The keyboard is enlarged
to 76×484 display units, retaining its original aspect ratio. A clear white key
away from the hands supplies the anonymous upright magnification. Its measured
column is x=564.02–579.80. Only the magnified illustration crops to keybed rows
2–102, and display width/height preserve that crop's natural ratio. This does
not alter model input or predictions. There is no pitch label or note demo.

Initially only the keyboard appears. A roughly 17-second sequence adds all
88 measured columns, the enlarged key, projection, embedding, the full token
matrix, the 11 blocks one at a time, normalization, the output matrix and both
heads. Existing parts remain visible, while unreached parts and their connecting
arrows stay hidden. Current steps have stronger fills and outlines. Matrices
highlight as a whole, without row/column stepping or moving blue packets.

The animation plays once and leaves the complete diagram visible. Replay
clears the constructed parts and starts again at the keyboard. It pauses off
screen or in a hidden tab; reduced-motion preferences show the full static
diagram. Blue projection/matrices, teal and orange C/T components, perspective
blocks, and green heads follow Fig. 1 without its outer panels. This remains
an explanatory schematic, not live inference.

Results retain Table 2's note-recognition F1 at 50 ms and finger accuracy.
Both comparisons are displayed together, vertically stacked, with no metric
buttons or redundant 0/50/100 chart ticks.
Missed and extra notes both affect F1. Finger accuracy checks the predicted
hand/finger directly at every labelled reference onset, independently of
whether the transcription head detects that onset.
Unreported metrics are omitted. The Paper control stays pending until an
actual arXiv ID is available; there is no fabricated URL or ID.

## Clips and synchronization

Videos start paused. Predictions are precomputed. Audio is synthesized from
predicted notes, recorded MIDI, or recorded MIDI with pedal.

| Clip | Recording | Window, seconds |
|---|---|---|
| Moonlight Sonata | `medium/2025-08-11/SL9NT3KYMF58T6M_1754899601` | 12.16–43.60, complete bars 1–6; next bar starts at 43.634 |
| Hungarian Rhapsody No. 2 | `short/2025-07-28/C5BSDD8FNSTT1TM_1753721004` | 427.52–447.00, pickup through the C-sharp and E phrases; next phrase starts at 447.056 |
| Träumerei | `medium/2025-07-31/7E8AEJFF02TKESN_1753970465` | 918–938, existing passage through the cadence and sustained ending |

The new Rhapsody window removes the preceding accompaniment tail. Phrase
selection and perceived synchronization remain subject to the author's review.
Overlays use the displayed frame's `requestVideoFrameCallback` time when
available, and `currentTime` otherwise, with 40 ms onset anticipation (one
source frame). Audio and prediction timestamps are unchanged. This is an
explicit visual adjustment, not a measured universal recording offset.

## Score comparison

The six-bar Moonlight display uses two systems, bars 1–3 and 4–6, matching the
printed excerpt. **This is edition-aligned engraving:** the edition supplies
bar/voice positions, triplet rhythm and phrasing. It is not a claim of blind
rhythm reconstruction. Model pitches and finger numbers are preserved,
including wrong hands and extra notes. Missed predictions appear as rests;
reference pitches are not silently inserted into the MusicXML. The MIDI
download preserves the model's actual onset/offset times.

| Shape | Meaning |
|---|---|
| Circle | Model hand/finger differs from the dataset's played finger label |
| Underline | Played finger differs from an explicitly printed finger; a different fingering is not necessarily a mistake |
| Cross | Model missed, extra or incorrect pitch against recorded MIDI |
| Diamond | Recorded playing differs from the printed note, including omissions |

Model differences use a bold dark-red symbol; differences from the printed
edition use dark ochre. The remaining notation stays black. The original
figure link and score difference switch are bordered, prominent controls.

No finger comparison is invented for unmarked or unlabelled notes. Hover a
mark for details. Differences and the legend are hidden by default; “Show
differences” reveals them without changing the notation. The section explicitly
names Beethoven's Moonlight Sonata, first movement, bars 1–6. Alignment metadata
is in `assets/hero_score_review.json`.

Printed edition and derived engraving: Stewart Holmes / Mutopia (2007), item
`Mutopia-2007/02/11-276`, [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/).
[Edition source](https://www.mutopiaproject.org/ftp/BeethovenLv/O27/moonlight/moonlight-lys.zip).

## Rebuild and check

On the research machine with the dataset mounted:

```sh
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/prepare_review_assets.py
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/prepare_method_frames.py
python3 scripts/build_method_figure.py
/home/wiss/ljia/micromamba/envs/sheets/bin/python scripts/render_review_score.py
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/check_score_data.py
python3 scripts/check_review.py
```

The check script starts/stops a temporary local HTTP server and installed
Chrome. It positions SVG annotations, embeds the SVG for offline use, and
checks media, playback, seek, soundtracks, overlays, page order, results,
score controls, mobile overflow, reduced motion and browser/HTTP errors.
Screenshots and detailed results remain in ignored `.qa/`. Browser checks
do not replace a human assessment of the music or key-contact timing.
For later style/control changes, `python3 scripts/check_review.py --ui-only`
checks the UI without repeating the already verified media playback sequence.
For final spacing or crop adjustments, add `--layout-only` to skip the full
animation build check while keeping the static UI and replay checks.

After approval, deployment to `gh-pages` is a separate release action.
