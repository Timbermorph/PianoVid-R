"""Rebuild review clips from the existing recording/prediction exports.

Run in the research machine's audeo environment. Never writes to the dataset
or either previous website. Notes remain on the recording's published clock;
the browser's separate 40 ms visual anticipation does not change MIDI/audio.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pretty_midi

PAGE = Path(__file__).resolve().parents[1]
ROOT = Path('/home/wiss/ljia/ECCV_PianoProject')
DATA = Path('/storage/slurm/ljia/dataset/chunked_pianovid_rb')
sys.path.insert(0, str(ROOT))
from scripts.tools.finger_notes_common import RecordingFingerRolls, gt_finger_for_notes
from scripts.tools.website_pedal import pedal_events, add_pedal

WINDOWS = {
    # Six complete bars. The following bar starts at 43.634 s.
    'hero': (12.16, 43.60),
    # The G-sharp pickup, followed by the C-sharp and E phrases; stop before
    # the next phrase at 447.056 s. Removes the previous phrase's tail.
    'rhapsody': (427.52, 447.00),
}


def command(args):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)


def rebuild(tag, index, fingers):
    original = json.loads((ROOT / f'website/assets/video/{tag}.json').read_text())
    start, end = WINDOWS[tag]
    duration = round(end - start, 2)
    rec = original['recording']
    refs = []
    for line in (DATA / 'events' / f'{rec}.tsv').read_text().splitlines():
        f = line.split('\t')
        if not line.strip() or line.startswith('#') or len(f) < 5:
            continue
        on, off, midi = float(f[0]), float(f[1]), int(f[3])
        if off >= on and 21 <= midi <= 108 and on < end and off > start:
            refs.append(dict(on=on, off=off, m=midi, v=int(float(f[4]))))
    codes = gt_finger_for_notes(fingers.get(rec), np.array([n['on'] for n in refs]), np.array([n['m'] for n in refs]), 25.)
    for n, code in zip(refs, codes):
        code = int(code)
        n.update(f=(code - 1) % 5 + 1 if 1 <= code <= 10 else 0, h=(code - 1) // 5 if 1 <= code <= 10 else -1)
    pred = [dict(on=float(r['onset_s']), off=float(r['offset_s']), m=int(r['midi']), v=float(r['velocity']), f=int(r['finger_in_hand']), h=int(r['hand']))
            for r in csv.DictReader(open(ROOT / original['predictions']))
            if float(r['onset_s']) < end and float(r['offset_s']) > start]
    used = set()
    for n in sorted(pred, key=lambda n: n['on']):
        matches = [(abs(n['on'] - r['on']), i) for i, r in enumerate(refs) if i not in used and r['m'] == n['m'] and abs(n['on'] - r['on']) <= .05]
        if matches:
            _, i = min(matches); used.add(i); r = refs[i]
            n.update(match=True, refFinger=r['f'], refHand=r['h']); r['match'] = True
        else:
            n['match'] = False
    for n in pred + refs:
        n['on'] = round(n['on'] - start, 4); n['off'] = round(n['off'] - start, 4)
    obj = json.loads((PAGE / f'assets/{tag}.json').read_text())
    obj.update(start=start, duration=duration, notes=pred, reference=refs, overlayLead=.04)
    if tag == 'rhapsody': obj['subtitle'] = 'Liszt'
    (PAGE / f'assets/{tag}.json').write_text(json.dumps(obj, separators=(',', ':')))
    if tag == 'hero':
        exported = pretty_midi.PrettyMIDI()
        for hand in (0, 1):
            inst = pretty_midi.Instrument(0, name='Left hand' if hand == 0 else 'Right hand')
            for n in pred:
                if n['h'] != hand: continue
                on, off = max(0, n['on']), max(0, n['off'])
                if off > on: inst.notes.append(pretty_midi.Note(int(np.clip(round(n['v']), 1, 127)), n['m'], on, off))
            exported.instruments.append(inst)
        exported.write(str(PAGE / 'assets/hero_score.mid'))
    cache = PAGE / '.asset-cache'; cache.mkdir(exist_ok=True)
    clean = cache / f'{tag}-review-clean.mp4'
    rows = [r for r in index if r['record_time'] == rec]
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '800x126', '-r', '25', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(clean)], stdin=subprocess.PIPE)
    cap = None; current = None
    first = round(start * 25)
    try:
        for frame in range(first, first + round(duration * 25)):
            row = next(r for r in rows if int(r['start_frame']) <= frame < int(r['start_frame']) + int(r['num_frames']))
            if row is not current:
                if cap is not None: cap.release()
                cap = cv2.VideoCapture(str(DATA / row['chunk_path']))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame - int(row['start_frame'])); current = row
            ok, img = cap.read()
            if not ok: raise RuntimeError((tag, frame))
            ff.stdin.write(img[:126].tobytes())
            if frame == first: cv2.imwrite(str(PAGE / f'assets/{tag}.jpg'), img[:126])
    finally:
        if cap is not None: cap.release()
        ff.stdin.close()
    if ff.wait(): raise RuntimeError('video encode failed')
    with tempfile.TemporaryDirectory() as tmp:
        for track in ['pred', 'ref', 'refpedal']:
            pm = pretty_midi.PrettyMIDI(); inst = pretty_midi.Instrument(0)
            for n in pred if track == 'pred' else refs:
                on, off = max(0, n['on']), min(duration, n['off'])
                if off > on:
                    inst.notes.append(pretty_midi.Note(int(np.clip(round(n['v']), 1, 127)), n['m'], on, off))
            if track == 'refpedal': add_pedal(inst, pedal_events(rec), start, end)
            pm.instruments.append(inst)
            midi, wav = Path(tmp) / 'notes.mid', Path(tmp) / 'notes.wav'
            pm.write(str(midi))
            command(['fluidsynth', '-ni', '-g', '.8', '-r', '44100', '-F', str(wav), '/usr/share/sounds/sf2/FluidR3_GM.sf2', str(midi)])
            command(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(clean), '-i', str(wav), '-t', str(duration), '-af', f'loudnorm=I=-18:TP=-1.5:LRA=11,afade=t=out:st={duration-.15:.3f}:d=0.15', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(PAGE / f'assets/{tag}-{track}.mp4')])
    print(tag, start, end, len(pred), len(refs), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--clips', nargs='+', default=list(WINDOWS)); args = ap.parse_args()
    index = list(csv.DictReader(open(DATA / 'dataset_r.csv'))); fingers = RecordingFingerRolls()
    for tag in args.clips: rebuild(tag, index, fingers)
    objects = {tag: json.loads(path.read_text()) for tag in ['hero', 'rhapsody', 'traumerei', 'train_1', 'train_2', 'train_4'] if (path := PAGE / f'assets/{tag}.json').exists()}
    (PAGE / 'assets/clips-data.js').write_text('window.CLIP_DATA=' + json.dumps(objects, separators=(',', ':')) + ';\n')
    (PAGE / 'assets/clips.json').write_text(json.dumps([{k: d[k] for k in ['id', 'title', 'subtitle', 'split', 'duration']} for d in objects.values()]))
