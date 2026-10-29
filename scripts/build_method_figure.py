"""Build Fig. 1's small components, with no outer panels or note-specific UI."""
import json
from pathlib import Path
import re

PAGE=Path(__file__).resolve().parents[1]
geometry=json.loads((PAGE/'assets/hero.json').read_text())['geometry']
left,right=geometry['84']  # An unobstructed white key; no pitch label is shown.
input_x,input_y,input_w,input_h=25,45,76,484
band_y=input_y+left/800*input_h
band_h=(right-left)/800*input_h
crop_top,crop_bottom=2,102  # Magnify the complete keybed, without the wrist area.
column_w=32
column_h=column_w*(crop_bottom-crop_top)/(right-left)
column_x,column_y=164,285-column_h/2
parts=['''<svg viewBox="0 0 1530 590" role="img" aria-labelledby="flow-title flow-desc" xmlns="http://www.w3.org/2000/svg">
<title id="flow-title">PianoLite information flow</title>
<desc id="flow-desc">Key-aligned columns are projected and combined with key and time embeddings. Cross-key attention and temporal convolution preserve key-level features. Layer normalization precedes parallel transcription and fingering heads.</desc>
<defs><marker id="method-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 10 5 0 10" fill="#4d5663"/></marker></defs>
<g class="flow-wires" fill="none" stroke="#626d7c" stroke-width="1.8" marker-end="url(#method-arrow)">
<path class="flow-wire" data-reveal="projection" d="M202 285H230"/><path class="flow-wire" data-reveal="embedding" d="M297 285H320"/><path class="flow-wire" data-reveal="embedding" d="M337 369V303"/><path class="flow-wire" data-reveal="features" d="M354 285H393"/>
<path class="flow-wire" data-reveal="blocks" d="M510 285H553"/><path class="flow-wire" data-reveal="norm" d="M827 285H862"/><path class="flow-wire" data-reveal="output-features" d="M970 285H1000"/>
<path class="flow-wire" data-reveal="heads" d="M1122 285H1154V157H1186"/><path class="flow-wire" data-reveal="heads" d="M1154 285V418H1186"/>
<path class="flow-wire" data-reveal="heads" d="M1318 157H1354"/><path class="flow-wire" data-reveal="heads" d="M1318 418H1354"/>
</g>''']


def text(x,y,label,cls='',anchor='middle'):
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{label}</text>'


parts.append('<g class="flow-node" data-node="input">')
for frame in range(5,0,-1):
    parts.append(f'<svg x="{input_x+(frame-1)*5}" y="{input_y-(frame-1)*5}" width="{input_w}" height="{input_h}" viewBox="0 0 126 800" preserveAspectRatio="none"><image href="assets/method/frame-{frame}.png" width="800" height="126" transform="matrix(0 1 -1 0 126 0)"/></svg>')
parts.append('<g class="flow-grid reveal-part" data-reveal="grid">')
for midi in range(21,109):
    x0,x1=geometry[str(midi)]
    parts.append(f'<rect class="key-column-grid" x="{input_x}" y="{input_y+x0/800*input_h}" width="{input_w}" height="{(x1-x0)/800*input_h}" data-source-left="{x0}" data-source-right="{x1}"/>')
parts += [f'<rect class="example-column" x="{input_x}" y="{band_y}" width="{input_w}" height="{band_h}"/>',text(78,556,'Input video'),'</g></g>']
parts += ['<g class="flow-node enlarged-key" data-node="strip">',f'<path class="extract-guide" d="M101 {band_y} {column_x} {column_y}M101 {band_y+band_h} {column_x} {column_y+column_h}"/>',f'<svg class="complete-key" x="{column_x}" y="{column_y}" width="{column_w}" height="{column_h}" viewBox="{left} {crop_top} {right-left} {crop_bottom-crop_top}" preserveAspectRatio="xMidYMid meet"><image href="assets/method/frame-1.png" width="800" height="126"/></svg>',f'<rect class="column-border" x="{column_x}" y="{column_y}" width="{column_w}" height="{column_h}"/>','</g>']
parts += ['<g class="flow-node" data-node="projection"><path class="projection-shape" d="M230 233 297 269V302L230 339Z"/>',text(259,292,'proj.'),'</g>']
parts += ['<g class="flow-node" data-node="embedding"><circle class="embedding-plus" cx="337" cy="285" r="16"/>',text(337,292,'+'),text(337,398,'Key &amp; time'),text(337,423,'embedding'),'</g>']


def matrix(x,node):
    out=[f'<g class="flow-node feature-matrix" data-node="{node}">']
    for row,y in enumerate([95,128,161,245,278,311,395,428,461]):
        for col in range(5):
            sample=' sample-cell' if row==4 and col==0 else ''
            out.append(f'<rect class="feature-cell{sample}" x="{x+col*24}" y="{y}" width="21" height="29"/>')
    out += [text(x+57,222,'⋮'),text(x+57,374,'⋮'),text(x+57,533,'T frames','axis'),f'<path class="time-axis" d="M{x} 510H{x+117}" marker-start="url(#method-arrow)" marker-end="url(#method-arrow)"/>']
    if node=='output-features':out += [text(x-10,111,'key 1','axis','end'),text(x-10,479,'key 88','axis','end')]
    out.append('</g>')
    return ''.join(out)


parts.append(matrix(395,'features'))
parts.append('<g class="flow-node" data-node="blocks">')
for i,kind in enumerate('CCTCCTCCTCC'):
    x=559+i*24
    parts += [f'<g class="model-block reveal-part kind-{kind}" data-block="{i}">',f'<path class="block-front" d="M{x} 248h17v99h-17Z"/>',f'<path class="block-top" d="M{x} 248l6-7h17l-6 7Z"/>',f'<path class="block-side" d="M{x+17} 248l6-7v99l-6 7Z"/>','</g>']
for temporal,x,y in [(False,621,52),(True,621,395)]:
    kind='T' if temporal else 'C'
    parts.append(f'<g class="operator reveal-part operator-{kind}" data-reveal="{kind}"><rect class="operator-box" x="{x}" y="{y}" width="218" height="141" rx="11"/>')
    parts.append(text(x+109,y+28,f'{"Temporal" if temporal else "Cross-key"} block ({kind})','operator-title'))
    gx,gy=x+45,y+51
    for row in range(6):
        for col in range(6):parts.append(f'<rect x="{gx+col*10}" y="{gy+row*10}" width="10" height="10" class="operator-cell"/>')
    path=f'M{gx+6} {gy+30}H{gx+54}' if temporal else f'M{gx+30} {gy+6}V{gy+54}'
    parts += [f'<path class="operator-arrow" d="{path}" marker-start="url(#method-arrow)" marker-end="url(#method-arrow)"/>',text(gx-8,gy+34,'key','axis','end'),text(gx+30,gy+77,'time','axis')]
    if temporal:parts.append(text(x+153,y+84,'convolution','operator-label'))
    else:parts += [text(x+153,y+77,'local','operator-label'),text(x+153,y+101,'attention','operator-label')]
    parts.append('</g>')
parts += ['<path class="detail-wire reveal-part wire-C" data-reveal="C" d="M564 241 621 152"/>','<path class="detail-wire reveal-part wire-T" data-reveal="T" d="M616 347 635 395"/>','</g>']
parts += ['<g class="flow-node" data-node="norm"><rect class="norm-shape" x="862" y="259" width="108" height="52" rx="8"/>',text(916,292,'LayerNorm','norm'),'</g>']
parts.append(matrix(1002,'output-features'))
for name,y,title in [('notes',157,'Transcription'),('fingers',418,'Piano fingering')]:
    parts.append(f'<g class="flow-node" data-node="{name}">')
    if name=='notes':parts += [f'<rect class="head-shape" x="1186" y="{y-40}" width="132" height="80" rx="13"/>',text(1252,y-8,title,'head-label'),text(1252,y+19,'head','head-label')]
    else:parts += [f'<rect class="head-shape" x="1186" y="{y-50}" width="132" height="100" rx="13"/>',text(1252,y-22,'Piano','head-label'),text(1252,y+3,'fingering','head-label'),text(1252,y+28,'head','head-label')]
    if name=='notes':
        parts.append('<rect class="note-output" x="1359" y="84" width="153" height="143"/>')
        for xx,yy,w in [(1373,105,91),(1405,140,68),(1373,174,56),(1427,207,67)]:
            parts.append(f'<path class="note-bar" d="M{xx} {yy}h{w}"/><circle class="onset" cx="{xx}" cy="{yy}" r="4"/><path class="offset" d="M{xx+w} {yy-6}v12"/>')
        parts += [text(1435,259,'Onset · hold','output-label'),text(1435,284,'Offset · velocity','output-label')]
    else:parts += ['<svg x="1356" y="345" width="157" height="150" viewBox="1758 380 224 142"><image href="assets/overview.png" width="2000" height="619"/></svg>']
    parts.append('</g>')
parts.append('</svg>')
markup='<div class="method-flow" aria-label="Animated method information flow">'+''.join(parts)+'</div>\n<div class="method-tools"><button type="button" id="flow-motion">Replay</button></div>'
path=PAGE/'index.html'
html=path.read_text()
html=re.sub(r'(<section class="wrap" id="how">\s*<h2>Method</h2>).*?(</section>)',lambda m:m[1]+'\n'+markup+'\n'+m[2],html,count=1,flags=re.S)
path.write_text(html)
print('Built Fig. 1 animation components and 88 measured input columns')
