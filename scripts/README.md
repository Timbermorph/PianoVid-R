# Page maintenance

The static page needs no build. Preview with `python3 scripts/preview.py`.

`clip_sources.json` records the six clips' recording IDs, windows and prediction
exports. Media, note data and geometry are versioned in `assets/`.
The rendering tools read the research project's dataset and model outputs;
they do not depend on another website checkout.

On the research machine, rebuild the edited performance clips, method figure,
and score with:

```sh
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/prepare_review_assets.py
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/prepare_method_frames.py
python3 scripts/build_method_figure.py
/home/wiss/ljia/micromamba/envs/sheets/bin/python scripts/render_review_score.py
/home/wiss/ljia/micromamba/envs/audeo/bin/python scripts/check_score_data.py
python3 scripts/check_review.py --ui-only
```

The method diagram is static; each module lifts slightly on hover. Video overlays
anticipate displayed frames by 40 ms, without changing prediction/audio times.

The Moonlight Sonata comparison covers bars 1–6 in two systems. The printed
edition supplies rhythm, voice layout and phrasing; model pitches and fingers
are preserved. MIDI retains predicted onset/offset times. The edition itself
is engraved with the same settings (`assets/hero_score_edition.svg`); the
"Original score" switch shows it in place of the prediction. Optional red symbols mark model differences from the
recorded MIDI and fingering labels; differences between the player and the
edition are not marked. Differences are hidden by default.

Edition and derived engraving: Stewart Holmes / Mutopia, 2007, item
Mutopia-2007/02/11-276, CC BY-SA 2.5.
Source: https://www.mutopiaproject.org/ftp/BeethovenLv/O27/moonlight/moonlight-lys.zip
