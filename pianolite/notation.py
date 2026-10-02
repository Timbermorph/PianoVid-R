"""Exporters for decoded notes with fingers: CSV, two-track MIDI (right / left hand, the
finger as a text event at each onset), and MusicXML with <fingering> marks.

Notation (paper App. G.1): onsets weighted by velocity form a 100 Hz onset envelope that a
dynamic-programming beat tracker follows (tempo folded into 55-130 bpm); onsets snap to a
beat subdivision of 1, 2, 4 or 8 chosen from the 20th percentile of onset intervals per
staff; durations come from the predicted key release rounded to the grid; staves follow
the predicted hand. Time signature 4/4 and key C major are fixed. Render the MusicXML with
`tools/notation/render_sheets.py` (verovio) or MuseScore.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------- exporters
def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["onset_s", "offset_s", "midi", "velocity", "finger", "hand", "finger_in_hand", "finger_prob"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_midi_two_hands(path: Path, rows: Sequence[dict], tempo_bpm: float = 120.0) -> None:
    """Track 0 = right hand (fingers 6-10), track 1 = left hand; fingering as a text meta
    event at each onset ("f<1-5>") so it survives into MuseScore's MIDI import as text."""
    import mido
    ticks = 480
    mid = mido.MidiFile(ticks_per_beat=ticks)
    sec_per_tick = (60.0 / tempo_bpm) / ticks
    for hand, name in ((1, "right hand"), (0, "left hand")):
        tr = mido.MidiTrack(); mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))
        events = []
        for r in rows:
            if int(r["hand"]) != hand:
                continue
            on = int(round(float(r["onset_s"]) / sec_per_tick)); off = max(on + 1, int(round(float(r["offset_s"]) / sec_per_tick)))
            vel = int(max(1, min(127, round(float(r["velocity"])))))
            events.append((on, 1, mido.MetaMessage("text", text=f"f{int(r['finger_in_hand'])}", time=0)))
            events.append((on, 2, mido.Message("note_on", note=int(r["midi"]), velocity=vel, time=0)))
            events.append((off, 0, mido.Message("note_off", note=int(r["midi"]), velocity=0, time=0)))
        events.sort(key=lambda e: (e[0], e[1]))
        last = 0
        for t, _, msg in events:
            msg.time = t - last; last = t; tr.append(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


_STEP_NAMES = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
_ALTER = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]


def estimate_beat_grid(onsets_s: Sequence[float], bpm_range=(50.0, 180.0), bin_s: float = 0.01) -> Tuple[float, float]:
    """(bpm, phase_s) from onset times alone: autocorrelation of the onset-density signal
    over beat periods in the bpm range (among near-equal peaks the one closest to 100 bpm),
    then the grid phase that lands most onsets on the grid."""
    on = np.asarray(sorted(onsets_s), dtype=np.float64)
    if len(on) < 8:
        return 100.0, 0.0
    t0 = on[0]; dur = on[-1] - t0
    n = int(dur / bin_s) + 2
    h = np.zeros(n); h[((on - t0) / bin_s).astype(int)] += 1.0
    h = np.convolve(h, np.ones(3) / 3.0, mode="same")
    lag_min = int(round(60.0 / bpm_range[1] / bin_s)); lag_max = int(round(60.0 / bpm_range[0] / bin_s))
    ac = np.array([float(np.dot(h[:-lag], h[lag:])) for lag in range(lag_min, lag_max + 1)])
    if ac.max() <= 0:
        return 100.0, 0.0
    ac = ac / ac.max()
    # among near-maximal peaks prefer the one closest to 100 bpm (avoids half/double-tempo picks)
    cands = np.flatnonzero(ac >= 0.85 * ac.max())
    lags = lag_min + cands
    bpms = 60.0 / (lags * bin_s)
    lag = int(lags[np.argmin(np.abs(np.log(bpms / 100.0)))])
    period = lag * bin_s; bpm = 60.0 / period
    # phase: maximise onsets within +-15% of a grid point
    best_phase, best_hits = 0.0, -1
    for ph in np.linspace(0.0, period, 24, endpoint=False):
        r = np.abs(((on - t0 - ph) / period) - np.round((on - t0 - ph) / period))
        hits = int((r < 0.15).sum())
        if hits > best_hits:
            best_hits, best_phase = hits, float(ph)
    return float(bpm), float(t0 + best_phase)


def track_beats_from_onsets(rows: Sequence[dict], sr: int = 100, start_bpm: Optional[float] = None) -> Optional[np.ndarray]:
    """Beat tracking without audio: the predicted onsets (velocity-weighted) form an
    onset-strength envelope at `sr` Hz, and librosa's dynamic-programming beat tracker
    returns beat times that follow tempo changes. None if too few onsets or the tracker finds no usable beat."""
    if len(rows) < 8:
        return None
    import librosa
    onsets = np.asarray([float(r["onset_s"]) for r in rows]); vel = np.asarray([float(r.get("velocity", 64) or 64) for r in rows])
    t_end = float(max(float(r["offset_s"]) for r in rows)) + 1.0
    env = np.zeros(int(t_end * sr) + 1)
    np.add.at(env, np.clip((onsets * sr).round().astype(int), 0, len(env) - 1), 0.3 + 0.7 * vel / 127.0)
    env = np.convolve(env, np.hanning(5) / np.hanning(5).sum(), mode="same")
    if start_bpm is None:
        start_bpm, _ = estimate_beat_grid(onsets.tolist())
    try:
        tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=1, start_bpm=float(start_bpm),
                                               tightness=400, units="time", trim=False)
    except Exception:
        return None
    beats = np.asarray(beats, dtype=float)
    if beats.size < 4:
        return None
    # fold the tempo into 55-130 bpm: drop every other beat above, insert midpoints below
    for _ in range(3):
        period = float(np.median(np.diff(beats))); bpm = 60.0 / period
        if bpm > 130 and beats.size >= 8:
            beats = beats[::2]
        elif bpm < 55:
            mids = (beats[:-1] + beats[1:]) / 2.0
            beats = np.sort(np.concatenate([beats, mids]))
        else:
            break
    return beats


def _beat_position(t: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Seconds -> fractional beat index against tracked beat times (linear inside, extrapolated
    with the mean beat period outside)."""
    idx = np.arange(len(beats), dtype=float)
    period = float(np.median(np.diff(beats)))
    pos = np.interp(t, beats, idx)
    lo = t < beats[0]; hi = t > beats[-1]
    pos[lo] = (t[lo] - beats[0]) / period
    pos[hi] = (len(beats) - 1) + (t[hi] - beats[-1]) / period
    return pos


def write_musicxml(path: Path, rows: Sequence[dict], tempo_bpm: Optional[float] = None, divisions: Optional[int] = None,
                   beats_per_measure: int = 4, title: str = "PianoLite transcription", legato: bool = False,
                   max_beats: float = 4.0, beat_times: Optional[np.ndarray] = None, merge_gap_units: float = 0.5) -> dict:
    """Minimal MusicXML: one piano part, two staves (1 = right hand, 2 = left hand), each note with
    <technical><fingering>. Timing: tempo_bpm=None estimates a beat grid from the onsets
    (`estimate_beat_grid`); onsets snap to 1/divisions of a beat (default eighths); with `legato`
    a note lasts until the next onset on its staff, capped at `max_beats`. Simultaneous notes on a staff become
    chords; remaining gaps become rests. Returns the grid used. MuseScore 4 / verovio render it."""
    onsets = [float(r["onset_s"]) for r in rows]
    if beat_times is not None and len(beat_times) >= 4:
        # tracked beats: positions are fractional beat indices, so tempo drift is absorbed
        beat = float(np.median(np.diff(beat_times))); tempo_bpm = 60.0 / beat; phase = float(beat_times[0])
        to_beats = lambda t: _beat_position(np.asarray(t, dtype=float), np.asarray(beat_times, dtype=float))
    else:
        if tempo_bpm is None:
            tempo_bpm, phase = estimate_beat_grid(onsets)
        else:
            phase = min(onsets) if onsets else 0.0
        beat = 60.0 / tempo_bpm
        to_beats = lambda t: (np.asarray(t, dtype=float) - phase) / beat
    if divisions is None:
        # grid fine enough that successive onsets do not collapse into one chord:
        # unit ~ 0.9 x median inter-onset interval (distinct onsets, per staff, measured in beats), in {1,2,4,8} per beat
        ioi = []
        for hand in (0, 1):
            ts = sorted({round(float(r["onset_s"]), 3) for r in rows if int(r["hand"]) == hand})
            pb = to_beats(ts) if ts else np.zeros(0)
            ioi += [b - a for a, b in zip(pb, pb[1:]) if 0.04 / beat < b - a < 2.0 / beat]
        # the 20th percentile lets the grid resolve the faster staff
        med = float(np.percentile(ioi, 20)) if ioi else 0.5
        want = 1.0 / max(0.9 * med, 0.06 / beat)
        divisions = int(min([1, 2, 4, 8], key=lambda d: abs(np.log(d / max(want, 1e-6)))))
    unit = beat / divisions
    measure_units = beats_per_measure * divisions
    max_units = int(round(max_beats * divisions))
    staves = {1: [], 2: []}
    on_b = to_beats([float(r["onset_s"]) for r in rows]) if rows else np.zeros(0)
    off_b = to_beats([float(r["offset_s"]) for r in rows]) if rows else np.zeros(0)
    for i, r in enumerate(rows):
        st = 1 if int(r["hand"]) == 1 else 2
        s0 = int(round(on_b[i] * divisions))
        d = max(1, int(round((off_b[i] - on_b[i]) * divisions)))
        # optional `fingering_text` is written verbatim into <fingering>, e.g. "3(4)" for a
        # predicted 3 whose reference is 4; otherwise the predicted finger is written
        fih = r.get("fingering_text")
        staves[st].append([s0, d, int(r["midi"]), fih if fih is not None else int(r["finger_in_hand"])])
    for st in (1, 2):
        staves[st].sort(key=lambda n: (n[0], n[2]))
        if not legato:
            # exact durations from the predicted key release, quantised; close gaps smaller than
            # merge_gap_units to the next onset on this staff
            starts = sorted({n[0] for n in staves[st]})
            nxt = {s0: (starts[i + 1] if i + 1 < len(starts) else None) for i, s0 in enumerate(starts)}
            for n in staves[st]:
                target = nxt[n[0]]
                if target is not None and 0 < (target - (n[0] + n[1])) <= merge_gap_units:
                    n[1] = target - n[0]
                if target is not None:
                    n[1] = min(n[1], target - n[0]) if target - n[0] >= 1 else n[1]
                n[1] = int(min(max_units, max(1, n[1])))
        if legato:
            starts = sorted({n[0] for n in staves[st]})
            nxt = {s: (starts[i + 1] if i + 1 < len(starts) else None) for i, s in enumerate(starts)}
            for n in staves[st]:
                target = nxt[n[0]]
                n[1] = min(max_units, max(1, (target - n[0]) if target is not None else n[1]))
        # shift so the score starts at unit 0 of measure 1
    shift = min([n[0] for v in staves.values() for n in v] + [0])
    if shift < 0:
        for v in staves.values():
            for n in v:
                n[0] -= shift
    total_units = max([n[0] + n[1] for v in staves.values() for n in v] + [measure_units])
    n_measures = int(np.ceil(total_units / measure_units))

    def pitch_xml(midi: int) -> str:
        step = _STEP_NAMES[midi % 12]; alter = _ALTER[midi % 12]; octave = midi // 12 - 1
        a = f"<alter>{alter}</alter>" if alter else ""
        return f"<pitch><step>{step}</step>{a}<octave>{octave}</octave></pitch>"

    def type_for(d_units: int) -> str:
        q = d_units / divisions  # in quarters
        for thr, name in ((4, "whole"), (3, "half"), (2, "half"), (1.5, "quarter"), (1, "quarter"), (0.75, "eighth"), (0.5, "eighth"), (0.25, "16th"), (0.125, "32nd")):
            if q >= thr:
                return name
        return "32nd"

    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
           '<score-partwise version="4.0">', f'<work><work-title>{title}</work-title></work>',
           '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>', '<part id="P1">']
    for m in range(n_measures):
        m_start = m * measure_units; m_end = m_start + measure_units
        out.append(f'<measure number="{m+1}">')
        if m == 0:
            out.append(f'<attributes><divisions>{divisions}</divisions><key><fifths>0</fifths></key>'
                       f'<time><beats>{beats_per_measure}</beats><beat-type>4</beat-type></time>'
                       '<staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef>'
                       '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
                       f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{int(round(tempo_bpm))}</per-minute></metronome></direction-type>'
                       f'<sound tempo="{int(round(tempo_bpm))}"/></direction>')
        for si, st in enumerate((1, 2)):
            if si == 1:
                out.append(f'<backup><duration>{measure_units}</duration></backup>')
            # notes starting in this measure; notes crossing the bar line are truncated at it (no ties)
            notes = [n for n in staves[st] if m_start <= n[0] < m_end]
            cursor = m_start; i = 0
            while i < len(notes):
                s0 = notes[i][0]
                if s0 > cursor:
                    gap = s0 - cursor
                    out.append(f'<note><rest/><duration>{gap}</duration><type>{type_for(gap)}</type><staff>{st}</staff></note>')
                    cursor = s0
                group = [n for n in notes[i:] if n[0] == s0]
                nxt = min([n[0] for n in notes if n[0] > s0] + [m_end])
                d_eff = max(1, min(max(n[1] for n in group), nxt - s0))
                for j, (_, _, midi_j, fih_j) in enumerate(group):
                    chord = "<chord/>" if j else ""
                    out.append(f'<note>{chord}{pitch_xml(midi_j)}<duration>{d_eff}</duration><voice>{1 if st == 1 else 2}</voice>'
                               f'<type>{type_for(d_eff)}</type><staff>{st}</staff>'
                               f'<notations><technical><fingering>{fih_j}</fingering></technical></notations></note>')
                cursor = s0 + d_eff; i += len(group)
            if cursor < m_end:
                gap = m_end - cursor
                out.append(f'<note><rest/><duration>{gap}</duration><type>{type_for(gap)}</type><staff>{st}</staff></note>')
        out.append('</measure>')
    out.append('</part></score-partwise>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return {"tempo_bpm": tempo_bpm, "phase_s": phase, "divisions": divisions, "legato": legato,
            "beat_tracked": bool(beat_times is not None and len(beat_times) >= 4), "n_beats": (int(len(beat_times)) if beat_times is not None else 0)}


def notes_to_rows(intervals: np.ndarray, pitches: np.ndarray, velocities: np.ndarray,
                  fingers: np.ndarray, finger_probs: Optional[np.ndarray] = None) -> List[dict]:
    rows = []
    for i in range(len(pitches)):
        f = int(fingers[i]); hand = (f - 1) // 5 if f >= 1 else -1
        rows.append({"onset_s": round(float(intervals[i, 0]), 4), "offset_s": round(float(intervals[i, 1]), 4),
                     "midi": int(round(float(pitches[i]))), "velocity": round(float(velocities[i]), 1),
                     "finger": f, "hand": hand, "finger_in_hand": ((f - 1) % 5 + 1) if f >= 1 else 0,
                     "finger_prob": (round(float(finger_probs[i]), 3) if finger_probs is not None else None)})
    return rows
