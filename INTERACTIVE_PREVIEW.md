> Historical notes for `interactive-preview`. For this review branch, use [REVIEW_NOTES.md](REVIEW_NOTES.md) and its rebuild commands.

# PianoLite interactive project page

A redesign of the project page, developed on the `interactive-preview` branch.
The branch is self-contained: the page is the root `index.html`. The published
page stays on `gh-pages`; the two branches do not share files.

## Run

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000`, or open `index.html` directly from the folder: the clip
notes ship in `assets/clips-data.js`, so no server is needed. There is no build step, no third-party JavaScript and no analytics. The only
external request is the IBM Plex Sans font from Google Fonts (the system font is
used when offline); institution logos are local files.

## What the page does

- **Performances.** Three performances with muted, inline autoplay while visible:
  raw rectified video synchronized to browser-drawn key/finger overlays and a
  scrolling piano roll. Predictions are precomputed, not inferred in the browser.
  Pause, scrub, inspect a note, focus the relevant keys, hide/show fingers, and
  compare with recorded reference notes. Switchable soundtracks (predictions,
  recorded MIDI, recorded MIDI with pedal), each muxed with the same clean video
  so audio and video share one media clock. Only one audible demo plays at a time.
- **Take-away tiles.** Three numbers under the demo (80 pianists, 92.6 onset F1,
  80.9 % finger accuracy), each counted up on scroll and backed by the comparison
  it comes from (pianists per dataset, onset F1 per model, finger/hand accuracy).
- **Method.** A three-step animated schematic; selecting a step pauses the sequence.
  The key-alignment frame shows two octaves of the Moonlight clip at 2.6 s cut
  into one full-height column per key (measured key boxes from `assets/hero.json`),
  black and white alike, with one token drawn under each column (25 keys, 25 tokens).
- **Dataset.** Totals, one bold sentence on why there are three clips, and three
  training excerpts (Easy / Medium / Fast) with recorded notes and finger labels.
- **Results.** Two figures with one control each: every model on every metric
  of the main table (metric toggles), and the unseen-piano experiment with a
  slider over the amount of adaptation data (zero-shot, 5 min, 5.7 h) and a
  PianoVAM / R3s switch. Bars start at zero; PianoLite is the only colored series,
  every other model is neutral gray.
- **Score.** The MusicXML/MIDI export next to the printed edition.
- **Reader tools.** Paper / Code / Weights / Dataset / BibTeX buttons under the
  title (the Paper button says that the preprint follows), a BibTeX box with
  one-click copy (the top-bar BibTeX link copies too), a link-copy button on every
  chapter heading, light/dark theme (system setting first, a choice is
  remembered), a small-screen menu, sections that fade in on scroll, and
  keyboard-operable controls. `prefers-reduced-motion` disables all motion.
- **Machine-readable.** Citation and Open Graph metadata, JSON-LD, and `llms.txt`
  with the abstract and the four tables as Markdown.

Every number on the page is taken from the tables of `paper/icassp2027/main.tex`
in the research repository (Tables 1 to 3); `extras.js` holds them verbatim.

## Files

| Path | Role |
| --- | --- |
| `index.html` | the page |
| `style.css` | styles; theme tokens on `:root`, dark overrides under `[data-theme=dark]` and `prefers-color-scheme` |
| `app.js` | the performance studios and the method schematic |
| `extras.js` | theme, menu, chapter links, BibTeX copy, take-away tiles, result figures |
| `llms.txt` | plain-text summary |
| `assets/` | clips (`clips-data.js` and the same notes as `<id>.json`, `<id>-<track>.mp4`, posters), `method.jpg` (frame at 2.6 s), scores, overview figure, logos |
| `scripts/prepare_interactive_assets.py` | regenerates the clip assets |

## Provenance of the clips

`scripts/prepare_interactive_assets.py` reads the ECCV project's existing selected
clip metadata and CSV predictions. It retrieves the corresponding original
rectified frames from `chunked_pianovid_rb`, preserving the selected time windows
and 25 fps frame mapping. It crops the bottom of each 800 × 144 frame to retain
800 × 126 pixels; the video contains no burned-in prediction graphics.

| Demo | Split | Duration |
| --- | --- | --- |
| Moonlight Sonata | test | 20 seconds |
| Hungarian Rhapsody No. 2 | validation | 20 seconds |
| Träumerei | validation | 20 seconds |
| Training examples (`train_1`, `train_2`, `train_4`) | training | 10 seconds each |

The training clips are H_049 `long/2025-07-28/K2BXBZNC8MCS1XC_1753718542` 230 s (4.2 notes/s),
H_043 `long/2025-07-28/RP6L4X3U9ZGUJF6_1753700731` 585 s (7.3/s) and H_080
`long/2025-08-05/8QXKZH2HGMTL4TP_1754391953` 445 s (11.3/s; `train_4`, chosen on 10-20
to replace the original fast clip, rendered with `website_render_clip.py --labels`).
The three paces show the range of the dataset.

Finger labels use the same `RecordingFingerRolls` / `gt_finger_for_notes`
implementation as the original project page. Notes are matched by pitch and
onset within 50 ms, one reference per prediction. Sustained notes that begin
before a window are retained for display.

Audio is extracted without re-encoding from the original normalized FluidSynth
soundtracks, then muxed with the clean video without re-encoding either stream.
It is synthesized from notes, not microphone audio. Intermediate video/audio
files are kept locally in the ignored `.asset-cache/`.

The method animation is an explanatory schematic, not a recording of inference.
The architecture image and score assets are reused from the original page.
The printed Beethoven excerpt is Stewart Holmes's Mutopia edition, CC BY-SA 2.5;
the credit is visible next to the image.

## Regenerate assets

On the research machine with the dataset mounted:

```bash
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/prepare_interactive_assets.py
```

Existing raw video and extracted audio files are reused. The script never writes
to the dataset or to the original `website/`.

## Branches

The page is developed on `interactive-preview`. Neither `main` nor `gh-pages` is
touched by it; publishing means replacing the contents of `gh-pages` with this
branch when the page is approved.
