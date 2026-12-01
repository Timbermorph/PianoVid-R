"""Engrave the six-bar Moonlight comparison without correcting model predictions.

Run in the sheets environment after prepare_review_assets.py. This is an
edition-aligned display: bar/voice layout, triplet rhythm and phrasing come
from the credited Mutopia edition, while pitches and finger numbers come
from the saved model output. Optional marks show where the model differs from
the recorded MIDI and fingering labels; differences between the player and
the edition are not marked. The edition itself is engraved a second time
with the same settings, so both scores share one form. Raw prediction MIDI is
exported by the asset preparation script; comparison annotations stay in the
SVG/JSON.
"""
import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import verovio

PAGE = Path(__file__).resolve().parents[1]
ASSETS = PAGE / 'assets'
data = json.loads((ASSETS / 'hero.json').read_text())
refs, preds = data['reference'], data['notes']
absolute = [12.555, 18.011, 23.212, 28.313, 33.566, 38.650, 43.634]
bounds = [v - data['start'] for v in absolute]
patterns = [[56, 61, 64] * 4, [56, 61, 64] * 4,
            [57, 61, 64] * 2 + [57, 62, 66] * 2,
            [56, 60, 66, 56, 61, 64, 56, 61, 63, 54, 60, 63],
            [52, 56, 61, 56, 61, 64, 56, 61, 64, 56, 61, 64],
            [56, 63, 66] * 4]
# Finger marks explicitly printed in the source (triplet voice); the edition
# gives none for the other notes.
printed_fingers = {(0, 0): 1, (0, 1): 3, (0, 2): 5,
                   (2, 0): 1, (2, 1): 2, (2, 2): 4, (2, 7): 3, (2, 8): 5,
                   (3, 1): 2, (3, 2): 5, (3, 4): 3, (3, 5): 5,
                   (3, 7): 4, (3, 8): 5, (3, 10): 3, (3, 11): 5,
                   (4, 2): 4, (4, 3): 1, (4, 5): 4, (4, 8): 3}
slurs = {(2, 0): 'start', (2, 5): 'stop', (2, 6): 'start', (2, 11): 'stop',
         (3, 0): 'start', (3, 11): 'stop'}
for k in range(4):
    slurs[(4, k * 3)] = 'start'; slurs[(4, k * 3 + 2)] = 'stop'
# Bass chords of the edition: (beat, duration, pitches) per bar.
bass_groups_all = [[(0, 48, [37, 49])], [(0, 48, [35, 47])], [(0, 24, [33, 45]), (2, 24, [30, 42])],
                   [(0, 24, [32, 44]), (2, 24, [32, 44])], [(0, 48, [37, 44, 49])], [(0, 48, [36, 44, 48])]]
# Fingers the edition prints above bass chords: (bar, chord index) -> finger.
printed_bass_fingers = {(2, 1): 5, (3, 0): 4, (3, 1): 5}


def align(expected, actual, begin, end):
    """Monotone edit alignment, allowing wrong pitches, omissions and extras."""
    n, m = len(expected), len(actual)
    cost = [[math.inf] * (m + 1) for _ in range(n + 1)]
    prev = {}; cost[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            v = cost[i][j]
            def put(ii, jj, delta, kind):
                if v + delta < cost[ii][jj]:
                    cost[ii][jj] = v + delta; prev[ii, jj] = (i, j, kind)
            if i < n: put(i + 1, j, 1.8, 'missing')
            if j < m: put(i, j + 1, 1.8, 'extra')
            if i < n and j < m:
                time_error = abs(actual[j]['on'] - (begin + (end - begin) * i / n)) / ((end - begin) / n)
                put(i + 1, j + 1, .65 * (actual[j]['m'] != expected[i]) + .5 * min(time_error, 8), 'match')
    out = {}; extras = []; i, j = n, m
    while i or j:
        pi, pj, kind = prev[i, j]
        if kind == 'match': out[pi] = actual[pj]
        elif kind == 'missing': out[pi] = None
        else: extras.append(actual[pj])
        i, j = pi, pj
    return out, extras


used_predictions = set()
def predicted(ref):
    if ref is None: return None
    candidates = [(abs(n['on'] - ref['on']), i) for i, n in enumerate(preds)
                  if i not in used_predictions and n['m'] == ref['m'] and abs(n['on'] - ref['on']) <= .05]
    # An unmatched prediction at this attack can be a model pitch error.
    if not candidates:
        candidates = [(abs(n['on'] - ref['on']) + .1, i) for i, n in enumerate(preds)
                      if i not in used_predictions and n.get('match') is False and abs(n['on'] - ref['on']) <= .12]
    if not candidates: return None
    _, i = min(candidates); used_predictions.add(i)
    return preds[i]


marks = {}


def new_score(rights):
    score = ET.Element('score-partwise', version='4.0')
    work = ET.SubElement(score, 'work'); ET.SubElement(work, 'work-title').text = ''
    identification = ET.SubElement(score, 'identification')
    ET.SubElement(identification, 'rights').text = rights
    pl = ET.SubElement(score, 'part-list'); sp = ET.SubElement(pl, 'score-part', id='P1'); ET.SubElement(sp, 'part-name').text = ''
    return score, ET.SubElement(score, 'part', id='P1')


score, part = new_score('Edition-aligned comparison derived from Stewart Holmes / Mutopia, CC BY-SA 2.5 (2007). Predicted pitches and fingering: PianoLite.')
serial = 0
accidentals = {}


def sub(parent, name, value=None, **attrs):
    el = ET.SubElement(parent, name, {k: str(v) for k, v in attrs.items()})
    if value is not None: el.text = str(value)
    return el


def note(measure, midi, duration, voice, staff, *, chord=False, finger='', triplet=False,
         beam=None, slur=None, hide=False, markers=None, stem=None, tuplet=None, tuplet_number=False):
    global serial
    serial += 1; nid = f'n{serial:04}'
    n = sub(measure, 'note', id=nid)
    if hide: n.set('print-object', 'no')
    if chord: sub(n, 'chord')
    if midi is None: sub(n, 'rest')
    else:
        # C-sharp minor / E-major spelling, including B-sharp.
        spelling = [('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0), ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('A', 1), ('B', 0)]
        step, alter = spelling[midi % 12]; octave = midi // 12 - 1
        if midi % 12 == 0: step, alter, octave = 'B', 1, octave - 1
        pitch = sub(n, 'pitch'); sub(pitch, 'step', step)
        if alter: sub(pitch, 'alter', alter)
        sub(pitch, 'octave', octave)
    sub(n, 'duration', duration); sub(n, 'voice', voice)
    types = {48: 'whole', 36: 'half', 24: 'half', 12: 'quarter', 9: 'eighth', 6: 'eighth', 4: 'eighth', 3: '16th'}
    sub(n, 'type', types[duration])
    if duration in (36, 9): sub(n, 'dot')
    if midi is not None:
        previous = accidentals.get((staff, step, octave), 1 if step in 'CDFG' else 0)
        if alter != previous:
            sub(n, 'accidental', {-1:'flat',0:'natural',1:'sharp'}[alter])
        accidentals[staff, step, octave] = alter
    if triplet:
        tm = sub(n, 'time-modification'); sub(tm, 'actual-notes', 3); sub(tm, 'normal-notes', 2); sub(tm, 'normal-type', 'eighth')
    if stem and midi is not None and duration < 48: sub(n, 'stem', stem)
    sub(n, 'staff', staff)
    if beam and midi is not None: sub(n, 'beam', beam, number='1')
    if finger or slur or tuplet:
        notations = sub(n, 'notations')
        if finger: sub(sub(notations, 'technical'), 'fingering', finger, id='f'+nid, placement='below' if voice == 2 else 'above')
        if slur: sub(notations, 'slur', type=slur, number='1', placement='below' if voice == 2 else 'above')
        # Every group of three is a tuplet, so that the voices line up in time;
        # only the first group shows the number, as in the edition.
        if tuplet: sub(notations, 'tuplet', type=tuplet, number='1', bracket='no', **{'show-number': 'actual' if tuplet_number else 'none'})
    if markers: marks[nid] = markers
    return n


def comparison(ref, expected_pitch, edition_finger=None, edition_hand=None):
    p = predicted(ref)
    # Only model errors are marked. Where the player departs from the edition
    # (another note or another finger), nothing is marked.
    tags = []
    if ref is not None and (p is None or p['m'] != ref['m']):
        tags.append(dict(kind='model-note', message=f'Model missed MIDI {ref["m"]}' if p is None else f'Model MIDI {p["m"]}; played MIDI {ref["m"]}'))
    if p and ref and ref['f'] and (p['f'] != ref['f'] or p['h'] != ref['h']):
        tags.append(dict(kind='model-finger', message=f'Predicted {"LR"[p["h"]]}{p["f"]}; played {"LR"[ref["h"]]}{ref["f"]}'))
    text = '' if not p or not p['f'] else (f'{"LR"[p["h"]]}{p["f"]}' if ref and p['h'] != ref['h'] else str(p['f']))
    return p, text, tags


reference_extras = []
def triplet_stem(bar, k):
    # Edition layout: stems down under the melody in bars 5 and 6, except the
    # group written on the lower staff at the start of bar 5.
    return 'down' if (bar == 4 and k >= 3) or bar == 5 else 'up'


def start_measure(part, bar):
    """Bar with the shared layout: two systems (bars 1-3, 4-6), C-sharp minor, cut time."""
    accidentals.clear()
    measure = sub(part, 'measure', number=bar + 1)
    if bar in (0, 3):
        pr = sub(measure, 'print', **{'new-system': 'yes'})
        layout = sub(pr, 'system-layout'); margins = sub(layout, 'system-margins'); sub(margins, 'left-margin', 0); sub(margins, 'right-margin', 0)
        sub(layout, 'system-distance', 150)
    if bar == 0:
        a = sub(measure, 'attributes'); sub(a, 'divisions', 12)
        sub(sub(a, 'key'), 'fifths', 4); tm = sub(a, 'time', symbol='cut'); sub(tm, 'beats', 2); sub(tm, 'beat-type', 2)
        sub(a, 'staves', 2)
        for staff, sign, line in [(1, 'G', 2), (2, 'F', 4)]:
            clef = sub(a, 'clef', number=staff); sub(clef, 'sign', sign); sub(clef, 'line', line)
    return measure


for bar in range(6):
    measure = start_measure(part, bar)
    begin, end = bounds[bar:bar + 2]
    # First voice: melody, kept separate from the triplet accompaniment.
    melody = [n for n in refs if begin - .05 <= n['on'] < end - .05 and n['m'] >= 68]
    if bar < 4:
        note(measure, None, 48, 1, 1, hide=True)
    elif bar == 4:
        note(measure, None, 24, 1, 1, hide=True); note(measure, None, 12, 1, 1)
        for k, duration in enumerate([9, 3]):
            ref = melody[k] if k < len(melody) else None
            p, fing, tags = comparison(ref, 68)
            note(measure, p['m'] if p else None, duration, 1, 1, finger=fing, markers=tags, stem='up', beam='begin' if k == 0 else 'end')
    else:
        for k, duration in enumerate([36, 9, 3]):
            ref = melody[k] if k < len(melody) else None
            p, fing, tags = comparison(ref, 68)
            note(measure, p['m'] if p else None, duration, 1, 1, finger=fing, markers=tags, stem='up', beam=None if k == 0 else 'begin' if k == 1 else 'end')
    sub(sub(measure, 'backup'), 'duration', 48)
    # Second voice: groups of three with source slurs and first-beat cross-staff.
    actual = sorted([n for n in refs if begin - .05 <= n['on'] < end - .05 and 52 <= n['m'] < 68], key=lambda n: n['on'])
    alignment, extra = align(patterns[bar], actual, begin, end); reference_extras += extra
    items = []
    for k, pitch in enumerate(patterns[bar]):
        ref = alignment.get(k)
        p, fing, tags = comparison(ref, pitch, printed_fingers.get((bar, k)), 0 if bar == 4 and k < 3 else 1)
        items.append((p, fing, tags))
    for k, (p, fing, tags) in enumerate(items):
        sounding = [j for j in range(k//3*3,k//3*3+3) if items[j][0] is not None]
        beam = None if len(sounding)<2 or p is None else 'begin' if k==sounding[0] else 'end' if k==sounding[-1] else 'continue'
        note(measure, p['m'] if p else None, 4, 2, 2 if bar == 4 and k < 3 else 1, finger=fing, triplet=True,
             beam=beam, slur=slurs.get((bar, k)), markers=tags, stem=triplet_stem(bar, k),
             tuplet=(None, None, 'stop')[k % 3] if k % 3 else 'start', tuplet_number=bar == 0 and k == 0)
    sub(sub(measure, 'backup'), 'duration', 48)
    # Third voice: recorded bass chords, at the edition's chord positions.
    bass_groups = bass_groups_all[bar]
    bass = [n for n in refs if begin - .05 <= n['on'] < end - .05 and n['m'] < 52]
    consumed = set()
    for beat, duration, pitches in bass_groups:
        for j, pitch in enumerate(pitches):
            candidates = [(abs(n['on'] - (begin + (end - begin) * beat / 4)), i, n) for i, n in enumerate(bass) if i not in consumed and n['m'] == pitch]
            ref = None
            if candidates:
                _, i, ref = min(candidates); consumed.add(i)
            p, fing, tags = comparison(ref, pitch)
            # A missing chord tone is an invisible placeholder, marked in the SVG;
            # never add a reference pitch to the predicted MusicXML.
            if p is None and j:
                # Attach this missing tone to the first chord note's comparison.
                previous_id = measure.findall('note')[-1].get('id')
                marks.setdefault(previous_id, []).extend(tags)
                continue
            note(measure, p['m'] if p else None, duration, 3, 2, chord=j > 0 and p is not None, finger=fing, markers=tags, stem='up')

# Keep every unmatched model prediction in the engraving as a separate voice;
# quantize its attack only, without moving it into a matching reference slot.
extra_predictions = [p for i, p in enumerate(preds) if i not in used_predictions and 0 <= p['on'] < bounds[-1]]
for p in extra_predictions:
    bar = next((i for i in range(6) if bounds[i] <= p['on'] < bounds[i + 1]), 0)
    measure = part.findall('measure')[bar]
    sub(sub(measure, 'backup'), 'duration', 48)
    beat = max(0, min(11, round((p['on'] - bounds[bar]) / (bounds[bar + 1] - bounds[bar]) * 12)))
    # forward is valid for arbitrary integer divisions and avoids fake rests.
    if beat: sub(sub(measure, 'forward'), 'duration', beat * 4)
    note(measure, p['m'], 4, 4, 2 if p['h'] == 0 else 1, finger=str(p['f']), stem='down',
         markers=[dict(kind='model-note', message=f'Extra predicted MIDI {p["m"]}; no recorded note within 50 ms')])
    if beat < 11: sub(sub(measure, 'forward'), 'duration', (11 - beat) * 4)

# The edition itself, with the same voices, layout and engraving settings.
# Text directions and dynamics of the print are left out, as in the prediction.
edition_score, edition_part = new_score('Bars 1-6 after the edition by Stewart Holmes / Mutopia, CC BY-SA 2.5 (2007).')
for bar in range(6):
    measure = start_measure(edition_part, bar)
    if bar < 4:
        note(measure, None, 48, 1, 1, hide=True)
    elif bar == 4:
        note(measure, None, 24, 1, 1, hide=True); note(measure, None, 12, 1, 1)
        note(measure, 68, 9, 1, 1, stem='up', beam='begin'); note(measure, 68, 3, 1, 1, stem='up', beam='end')
    else:
        note(measure, 68, 36, 1, 1, stem='up')
        note(measure, 68, 9, 1, 1, stem='up', beam='begin'); note(measure, 68, 3, 1, 1, stem='up', beam='end')
    sub(sub(measure, 'backup'), 'duration', 48)
    for k, pitch in enumerate(patterns[bar]):
        finger = printed_fingers.get((bar, k))
        note(measure, pitch, 4, 2, 2 if bar == 4 and k < 3 else 1, finger=str(finger) if finger else '', triplet=True,
             beam=('begin', 'continue', 'end')[k % 3], slur=slurs.get((bar, k)), stem=triplet_stem(bar, k),
             tuplet=(None, None, 'stop')[k % 3] if k % 3 else 'start', tuplet_number=bar == 0 and k == 0)
    sub(sub(measure, 'backup'), 'duration', 48)
    for chord_index, (beat, duration, pitches) in enumerate(bass_groups_all[bar]):
        finger = printed_bass_fingers.get((bar, chord_index))
        for j, pitch in enumerate(pitches):
            note(measure, pitch, duration, 3, 2, chord=j > 0, stem='up',
                 finger=str(finger) if finger and j == len(pitches) - 1 else '')
edition_xml = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(edition_score, encoding='unicode')

xml = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(score, encoding='unicode')
(ASSETS / 'hero_score.musicxml').write_text(xml)
tk = verovio.toolkit()
opts = dict(scale=45, pageWidth=2300, pageHeight=3000, adjustPageHeight=True, breaks='encoded',
            header='none', footer='none', pageMarginTop=25, pageMarginBottom=25, pageMarginLeft=15, pageMarginRight=15,
            svgViewBox=True, svgRemoveXlink=True, spacingStaff=14, spacingSystem=18,
            minLastJustification=0)  # the second system fills the line as well
assert tk.setOptions(opts)
assert tk.loadData(xml)
assert tk.getPageCount() == 1
svg = tk.renderToSVG(1)
mei = ET.fromstring(tk.getMEI())
fingering_ids = {}
for element in mei.iter():
    if element.tag.rsplit('}',1)[-1]=='fing' and element.get('startid'):
        fingering_ids[element.get('startid').lstrip('#')] = element.get('{http://www.w3.org/XML/1998/namespace}id')
(ASSETS / 'hero_score_unmarked.svg').write_text(svg)
metadata = dict(recording=data['recording'], start=data['start'], duration=data['duration'],
                edition='Mutopia-2007/02/11-276, CC BY-SA 2.5', edition_aligned=True,
                source_url='https://www.mutopiaproject.org/ftp/BeethovenLv/O27/moonlight/moonlight-lys.zip',
                layout='two systems, bars 1–3 and 4–6',
                notation='Edition supplies bar positions, triplet rhythm, voices and slurs. Model pitches/fingers are preserved; this display is not a blind rhythm transcription.',
                marks=marks, fingering_ids=fingering_ids, extra_predictions=extra_predictions, unmatched_played_notes=reference_extras)
(ASSETS / 'hero_score_review.json').write_text(json.dumps(metadata, indent=2))
# SVG marks need rendered positions. The local QA helper measures the exported
# SVG in Chrome, then writes the final standalone, annotated SVG.
(ASSETS / 'hero_score.svg').write_text(svg)
tk = verovio.toolkit()
assert tk.setOptions(opts)
assert tk.loadData(edition_xml)
assert tk.getPageCount() == 1
(ASSETS / 'hero_score_edition.svg').write_text(tk.renderToSVG(1))
print('Engraved', len(preds), 'predicted notes;', len(extra_predictions), 'extra;', len(marks), 'marked symbols;', svg.count('class="system"'), 'systems')
