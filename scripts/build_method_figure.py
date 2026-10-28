"""Build the manual, single-key Fig. 1 walkthrough from measured key geometry.

The five source frames are rectified 800x126 frames from the same demo camera
as assets/hero.json. Rotation is an SVG transform; all crop/selection bounds
come from that recording's measured key boxes, not the old diagram bitmap.
"""
import json
from pathlib import Path
import re

PAGE = Path(__file__).resolve().parents[1]
data = json.loads((PAGE / 'assets/hero.json').read_text())
geometry = data['geometry']
selected = 56  # G-sharp 3: a narrow black-key column with visible neighbors.
key_left, key_right = geometry[str(selected)]
crop_left = geometry['52'][0] - 2
crop_right = geometry['64'][1] + 2
crop_span = crop_right - crop_left
band_y = 85 + key_left / 800 * 420
band_h = (key_right-key_left) / 800 * 420
zoom_y = 154 + (key_left-crop_left) / crop_span * 270
zoom_h = (key_right-key_left) / crop_span * 270
parts = ['''<svg viewBox="0 0 1700 590" role="img" aria-labelledby="flow-title flow-desc" xmlns="http://www.w3.org/2000/svg">
<title id="flow-title">One key through PianoLite</title>
<desc id="flow-desc">A manual walkthrough of Fig. 1. Follow the G-sharp 3 key column from rectified video through projection, key and time embedding, cross-key and temporal blocks, normalization, and separate note and finger predictions. Feature matrices advance one whole key row at a time.</desc>
<defs><marker id="method-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 10 5 0 10" fill="#79818b"/></marker></defs>
<g class="flow-wires" fill="none" stroke="#a5acb5" stroke-width="1.8" marker-end="url(#method-arrow)">
<path d="M345 285H370"/>
<path d="M435 285H463"/><path d="M480 375V302"/><path d="M498 285H526"/>
<path d="M647 285H681"/><path d="M947 285H976"/><path d="M1078 285H1105"/>
<path d="M1226 285H1260V157H1300"/><path d="M1260 285V410H1300"/>
<path d="M1427 157H1461"/><path d="M1427 410H1461"/>
</g>''']
parts.append(f'<g class="flow-wires" fill="none" stroke="#a5acb5" stroke-width="1.8" marker-end="url(#method-arrow)"><path d="M119 {band_y+band_h/2}H132V{zoom_y+zoom_h/2}H148"/><path d="M244 {zoom_y+zoom_h/2}H260V285H274"/></g>')


def text(x, y, label, cls='', anchor='middle'):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{label}</text>'


def image(x, y, width, height, source_left=0, source_right=800, frame=1, cls=''):
    # +90 degrees: hands on the left, keys on the right. In rotated source
    # coordinates, a key's original x bounds become its vertical row bounds.
    return f'<svg class="{cls}" x="{x}" y="{y}" width="{width}" height="{height}" viewBox="0 {source_left} 126 {source_right-source_left}" preserveAspectRatio="none"><image href="assets/method/frame-{frame}.png" width="800" height="126" transform="matrix(0 1 -1 0 126 0)"/></svg>'


parts.append('<g class="flow-node" data-node="input">')
for frame in range(5, 0, -1):
    parts.append(image(35 + (frame-1)*5, 85-(frame-1)*5, 66, 420, frame=frame))
band_y = 85 + key_left / 800 * 420
band_h = (key_right-key_left) / 800 * 420
parts += [f'<rect class="key-selection" x="35" y="{band_y}" width="66" height="{band_h}" data-midi="56" data-source-left="{key_left}" data-source-right="{key_right}"/>', text(78, 537, 'Input video'), '</g>']

parts.append('<g class="flow-node" data-node="columns">')
parts.append(image(150, 154, 92, 270, crop_left, crop_right, cls='key-context'))
for midi in range(52, 65):
    left, right = geometry[str(midi)]
    y = 154 + (left-crop_left) / crop_span * 270
    h = (right-left) / crop_span * 270
    # Physical black/white key bounds may overlap in x; show the boundary
    # ticks at the keyboard side, and the full-height ROI only for our key.
    parts.append(f'<path class="key-tick" d="M237 {y}h10M237 {y+h}h10"/>')
    if midi == selected:
        parts.append(f'<rect class="key-selection" x="150" y="{y}" width="92" height="{h}" data-midi="56" data-source-left="{left}" data-source-right="{right}"/>')
parts += [text(196, 458, 'G♯3'), '</g>']

parts.append('<g class="flow-node" data-node="strip">')
for i in range(5):
    parts.append(image(276, 251+i*13, 68, 9, key_left, key_right, i+1, cls='selected-column'))
parts += [text(310, 345, 'One key'), '</g>']
parts += ['<g class="flow-node" data-node="projection"><path class="module" d="M370 242 435 267V303L370 328Z"/>', text(400, 291, 'proj.'), '</g>']
parts += ['<g class="flow-node" data-node="embedding"><circle class="module" cx="480" cy="285" r="17"/>', text(480, 292, '+'), text(480, 402, 'Key + time'), text(480, 427, 'embedding'), '</g>']


def matrix(x, node):
    out = [f'<g class="flow-node feature-matrix" data-node="{node}">']
    rows = [205, 238, 271, 304, 337]
    for r, y in enumerate(rows):
        out.append(f'<g class="feature-row" data-row="{r}">')
        for c in range(5):
            out.append(f'<rect class="feature-cell" x="{x+c*24}" y="{y}" width="21" height="23"/>')
        out.append('</g>')
    out += [text(x+57, 187, 'key 1'), text(x+57, 387, 'key 88'), text(x+57, 418, 'Time →', 'axis'), '</g>']
    return ''.join(out)


parts.append(matrix(528, 'features'))
parts.append('<g class="flow-node" data-node="blocks">')
for i, kind in enumerate('CCTCCTCCTCC'):
    x=684+i*24
    parts += [f'<g class="model-block" data-block="{i}"><rect class="module block-{kind}" x="{x}" y="239" width="18" height="94"/>', text(x+9, 291, kind, 'block-letter'), '</g>']
parts += [text(815, 366, '8 cross-key + 3 temporal blocks'), '<path class="detail-wire" d="M724 231 748 157M825 341 856 425"/>']
for temporal, x, y in [(False, 715, 64), (True, 810, 430)]:
    parts.append(f'<g class="operator {"temporal" if temporal else "cross-key"}">')
    for r in range(5):
        for c in range(6):
            parts.append(f'<rect x="{x+c*13}" y="{y+r*13}" width="12" height="12" class="operator-cell"/>')
    path=f'M{x+7} {y+32}H{x+70}' if temporal else f'M{x+32} {y+7}V{y+57}'
    parts += [f'<path class="operator-arrow" d="{path}" marker-start="url(#method-arrow)" marker-end="url(#method-arrow)"/>', text(x+39, y-19, 'Temporal block' if temporal else 'Cross-key block'), text(x+39, y+91, 'Convolution' if temporal else 'Local attention'), text(x-11, y+35, 'Key', 'axis', 'end'), text(x+39, y+113, 'Time', 'axis'), '</g>']
parts.append('</g>')
parts += ['<g class="flow-node" data-node="norm"><rect class="module" x="976" y="260" width="102" height="50" rx="6"/>', text(1027, 291, 'LayerNorm', 'norm'), '</g>']
parts.append(matrix(1107, 'output-features'))
for name, y, title in [('notes',157,'Transcription'),('fingers',410,'Piano fingering')]:
    parts += [f'<g class="flow-node" data-node="{name}"><rect class="module" x="1300" y="{y-39}" width="127" height="78" rx="7"/>', text(1363, y-7, title), text(1363, y+18, 'head')]
    if name=='notes':
        for x, yy, w in [(1480,110,120),(1500,140,86),(1480,170,63),(1540,200,91)]:
            parts.append(f'<path class="note-bar" d="M{x} {yy}h{w}"/><circle class="onset" cx="{x}" cy="{yy}" r="4"/><path class="offset" d="M{x+w} {yy-7}v14"/>')
        parts += [text(1555,245,'Onset · hold'),text(1555,271,'Offset · velocity')]
    else:
        parts.append('<svg x="1467" y="343" width="167" height="150" viewBox="1758 380 224 166"><image href="assets/overview.png" width="2000" height="620"/></svg>')
    parts.append('</g>')
parts.append('</svg>')
figure=''.join(parts)
controls='''<div class="method-tools">
 <a class="outline-button original-figure" href="assets/overview.png" target="_blank" rel="noopener">Original figure ↗</a>
</div>
<div class="method-flow" aria-label="Manual method walkthrough">'''+figure+'''</div>
<div class="flow-controls">
 <button type="button" id="flow-back" class="step-button" aria-label="Previous method step">←</button>
 <div class="flow-progress"><div class="flow-status"><span>G♯3</span><output id="flow-stage" for="flow-progress">Input video</output></div><input id="flow-progress" type="range" min="0" max="29" step="1" value="0" aria-label="Method step"></div>
 <button type="button" id="flow-next" class="step-button" aria-label="Next method step">→</button>
</div>'''
html=(PAGE/'index.html').read_text()
html=re.sub(r'(<section class="wrap" id="how">\s*<h2>Method</h2>).*?(</section>)',lambda m:m[1]+'\n'+controls+'\n'+m[2],html,count=1,flags=re.S)
html=re.sub(r'<div class="result-axis">.*?</div>','',html,flags=re.S)
html=html.replace('<label><input type="checkbox" id="score-differences" checked> Show differences</label>', '<label class="difference-switch"><input type="checkbox" id="score-differences" checked><span>Show differences</span></label>')
html=html.replace('<b>○</b>', '<b class="model-diff">○</b>').replace('<b>×</b>', '<b class="model-diff">×</b>').replace('<b>_</b>', '<b class="played-diff">_</b>').replace('<b>◇</b>', '<b class="played-diff">◇</b>')
(PAGE/'index.html').write_text(html)
print('Built manual key walkthrough; selected ROI:',selected,key_left,key_right)
