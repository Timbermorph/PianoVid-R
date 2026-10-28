"""Verify that edition alignment preserves all exported model pitches/fingers.
Run in the audeo environment after preparing the assets and engraving.
"""
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pretty_midi

P=Path(__file__).resolve().parents[1]
data=json.loads((P/'assets/hero.json').read_text())
root=ET.parse(P/'assets/hero_score.musicxml').getroot()
notes=root.findall('.//note[pitch]')
def pitch(n):
    p=n.find('pitch')
    return (int(p.findtext('octave'))+1)*12+{'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[p.findtext('step')]+int(p.findtext('alter','0'))
assert Counter(pitch(n) for n in notes)==Counter(n['m'] for n in data['notes']), 'Engraving changed predicted pitches'
def finger(n):
    text=n.findtext('.//fingering')
    return int(text[-1]) if text else None
assert Counter((pitch(n),finger(n)) for n in notes)==Counter((n['m'],n['f']) for n in data['notes']), 'Engraving changed fingers'
midi=pretty_midi.PrettyMIDI(str(P/'assets/hero_score.mid'))
actual=[n for i in midi.instruments for n in i.notes]
assert Counter(n.pitch for n in actual)==Counter(n['m'] for n in data['notes']), 'MIDI changed predicted pitches'
for expected in data['notes']:
    assert any(n.pitch==expected['m'] and abs(n.start-max(0,expected['on']))<.003 and abs(n.end-expected['off'])<.003 for n in actual), 'MIDI timing changed'
assert [n.get('number') for n in root.findall('.//measure')]==['1','2','3','4','5','6']
assert len(root.findall('.//print'))==2
assert root.findall('.//accidental'), 'Missing printed accidentals'
metadata=json.loads((P/'assets/hero_score_review.json').read_text())
assert not metadata['unmatched_played_notes'], 'Unaccounted played notes in edition alignment'
print('PASS:',len(notes),'model notes and finger numbers preserved; MIDI pitch/onset/offset verified; six bars in two systems; no unaccounted upper-voice played notes.')
