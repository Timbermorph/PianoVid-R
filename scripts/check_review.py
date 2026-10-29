"""Local browser checks and deterministic SVG comparison annotation.

Python standard library + the installed Chrome binary; no packages required.
Run after the two asset scripts. Writes only the review checkout and ignored
.qa artifacts. Local HTTP server and Chrome are stopped before exit.
"""
import base64
import functools
import http.server
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time
import tempfile
import signal
import sys
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from preview import RangeHandler

PAGE = Path(__file__).resolve().parents[1]
QA = PAGE / '.qa'; QA.mkdir(exist_ok=True)


class CDP:
    def __init__(self, endpoint):
        tabs = json.load(urllib.request.urlopen(endpoint + '/json',timeout=1))
        u = urllib.parse.urlsplit(next(t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'))
        self.s = socket.create_connection((u.hostname, u.port)); self.s.settimeout(30); self.i = 0
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f'GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode())
        buf = b''
        while not buf.endswith(b'\r\n\r\n'): buf += self.s.recv(1)
        self.events = []

    def read(self, n):
        b = b''
        while len(b) < n:
            packet = self.s.recv(n - len(b))
            if not packet: raise EOFError('Chrome connection closed')
            b += packet
        return b

    def call(self, method, params=None):
        self.i += 1; seq = self.i
        b = json.dumps(dict(id=seq, method=method, params=params or {})).encode(); n = len(b); mask = os.urandom(4)
        header = bytes([129, 128 | n]) if n < 126 else bytes([129, 254]) + struct.pack('!H', n) if n < 65536 else bytes([129, 255]) + struct.pack('!Q', n)
        self.s.sendall(header + mask + bytes(v ^ mask[i % 4] for i, v in enumerate(b)))
        while True:
            h = self.read(2); n = h[1] & 127
            if n == 126: n = struct.unpack('!H', self.read(2))[0]
            elif n == 127: n = struct.unpack('!Q', self.read(8))[0]
            r = json.loads(self.read(n))
            if 'method' in r: self.events.append(r)
            if r.get('id') == seq:
                if 'error' in r: raise RuntimeError(r['error'])
                return r.get('result', {})

    def js(self, expression):
        r = self.call('Runtime.evaluate', dict(expression=expression, returnByValue=True, awaitPromise=True))
        if 'exceptionDetails' in r: raise RuntimeError(r['exceptionDetails'])
        return r.get('result', {}).get('value')

    def wait(self, seconds=.3):
        self.js(f'new Promise(r=>setTimeout(r,{round(seconds*1000)}))')

    def screenshot(self, name, full=False):
        args = dict(format='png', captureBeyondViewport=full)
        if full:
            size = self.call('Page.getLayoutMetrics')['cssContentSize']
            args['clip'] = dict(x=0, y=0, width=size['width'], height=size['height'], scale=1)
        image = self.call('Page.captureScreenshot', args)
        (QA / f'{name}.png').write_bytes(base64.b64decode(image['data']))


class QuietHandler(RangeHandler):
    def log_message(self, *args): pass


def annotate(c):
    # Read the unmarked output so repeated checks never duplicate annotations.
    svg = (PAGE / 'assets/hero_score_unmarked.svg').read_text()
    c.js('document.getElementById("score-graphic").innerHTML=' + json.dumps(svg))
    c.wait(.1)
    metadata = json.loads((PAGE / 'assets/hero_score_review.json').read_text())
    marks = metadata['marks']
    boxes = c.js('''(() => {
      const root=document.querySelector('#score-graphic>svg');
      const inverse=root.getScreenCTM().inverse();
      const box = el => {if(!el)return null;const r=el.getBoundingClientRect();const p=root.createSVGPoint();p.x=r.x;p.y=r.y;const a=p.matrixTransform(inverse);p.x=r.right;p.y=r.bottom;const b=p.matrixTransform(inverse);return {x:a.x,y:a.y,w:b.x-a.x,h:b.y-a.y}};
        const result={}, fingers=''' + json.dumps(metadata['fingering_ids']) + ''';
      for(const id of ''' + json.dumps(list(marks)) + ''') {
        const note=document.getElementById(id), finger=document.getElementById(fingers[id]);
        result[id]={note:box(note?.querySelector('.notehead')||note),finger:box(finger)};
      }
      return result;
    })()''')
    ns = 'http://www.w3.org/2000/svg'; ET.register_namespace('', ns)
    root = ET.fromstring(svg)
    ann = ET.SubElement(root, '{'+ns+'}g', {'class':'comparison-marks', 'aria-label':'Prediction and performance differences'})
    missing = []
    for nid, tags in marks.items():
        if not boxes.get(nid, {}).get('note'): missing.append(nid); continue
        b = boxes[nid]['note']; finger = boxes[nid]['finger']
        for k, tag in enumerate(tags):
            color = '#b12738' if tag['kind'].startswith('model-') else '#a65d08'
            # Verovio sets path/ellipse stroke to currentColor; supply color as
            # well as stroke so standalone and embedded marks both render it.
            g = ET.SubElement(ann, '{'+ns+'}g', {'class':'diff-mark '+tag['kind'], 'fill':'none', 'color':color, 'stroke':color, 'stroke-width':'2.8', 'stroke-linecap':'round', 'stroke-linejoin':'round'})
            ET.SubElement(g, '{'+ns+'}title').text = tag['message']
            if tag['kind'] in ('model-finger','played-finger'):
                assert finger, (nid,tag,'missing rendered fingering')
            if tag['kind'] == 'model-finger' and finger:
                ET.SubElement(g, '{'+ns+'}ellipse', dict(cx=str(finger['x']+finger['w']/2), cy=str(finger['y']+finger['h']/2), rx=str(finger['w']/2+4), ry=str(finger['h']/2+3), fill='none'))
            elif tag['kind'] == 'played-finger' and finger:
                ET.SubElement(g, '{'+ns+'}path', {'d':f'M{finger["x"]-2} {finger["y"]+finger["h"]+5}h{finger["w"]+4}', 'fill':'none'})
            elif tag['kind'] == 'model-note':
                x, y = b['x']+b['w']/2, b['y']-8
                ET.SubElement(g, '{'+ns+'}path', {'d':f'M{x-4.5} {y-4.5}l9 9m-9 0 9-9', 'fill':'none'})
            elif tag['kind'] == 'played-note':
                x, y = b['x']+b['w']/2, b['y']+b['h']+9
                ET.SubElement(g, '{'+ns+'}path', {'d':f'M{x} {y-5.5}l5.5 5.5-5.5 5.5-5.5-5.5Z', 'fill':'none'})
    assert not missing, missing
    final = ET.tostring(root, encoding='unicode')
    (PAGE / 'assets/hero_score.svg').write_text(final)
    html = (PAGE / 'index.html').read_text()
    # Keep direct-file viewing functional: no fetch required for the score.
    import re
    html = re.sub(r'(<div id="score-graphic" class="score-scroll(?: hide-differences)?">).*?(</div></figure>)', lambda m:m[1]+final+m[2], html, flags=re.S)
    (PAGE / 'index.html').write_text(html)
    print('Annotated', len(marks), 'symbols', flush=True)


def run(c):
    checks = []
    def check(name, expression):
        value = c.js(expression); checks.append(dict(test=name, passed=bool(value), value=value)); print(name, value, flush=True)
    c.call('Page.enable'); c.call('Runtime.enable'); c.call('Network.enable')
    c.call('Emulation.setDeviceMetricsOverride', dict(width=1440,height=1050,deviceScaleFactor=1,mobile=False))
    c.call('Page.navigate', dict(url='http://127.0.0.1:18769/')); c.wait(1.5)
    annotate(c)
    c.call('Page.reload', dict(ignoreCache=True));c.wait(1)
    c.js('new Promise(resolve=>{let n=0;const timer=setInterval(()=>{if(studios.every(s=>s.ready&&s.video.readyState>=1)||++n>50){clearInterval(timer);resolve()}},100)})')
    check('two studios ready', 'studios.length===2 && studios.every(s=>s.ready && s.video.readyState>=1)')
    check('no video autoplay', 'studios.every(s=>s.video.paused && s.userPaused)')
    check('section order', "JSON.stringify([...document.querySelectorAll('main>section')].map(s=>s.id))===JSON.stringify(['demo','abstract','how','dataset','results','score'])")
    check('removed generalization and jargon', "!document.body.innerText.match(/chorales|On50|Off100|Generalization|Zero-shot|adaptation/i)")
    check('two score systems', "document.querySelectorAll('#score-graphic .system').length===2")
    check('beams and slurs', "document.querySelectorAll('#score-graphic .beam').length>=20 && document.querySelectorAll('#score-graphic .slur').length>=5")
    check('four distinct score markings', "['model-finger','played-finger','model-note','played-note'].every(k=>document.querySelector('#score-graphic .'+k))")
    check('complete six-bar hero', 'studios[0].data.duration===31.44 && Math.abs(studios[0].video.duration-31.44)<.1')
    check('no original figure or manual controls', "!document.querySelector('.original-figure,#flow-progress,#flow-back,#flow-next,.flow-packet')")
    check('no named note in method', "!document.getElementById('how').textContent.match(/G♯3|G#3|G-sharp/)")
    check('multiple measured input columns', "document.querySelectorAll('.key-column-grid').length===88")
    check('upright enlarged anonymous column', "!!document.querySelector('.enlarged-key svg') && !document.querySelector('.enlarged-key image').hasAttribute('transform')")
    check('no redundant chart ticks', "!document.querySelector('.result-axis')")
    check('stacked results without switches', "!document.querySelector('.result-switch,[data-metric]') && document.querySelectorAll('#results .result-panel').length===2 && document.getElementById('result-fingers').getBoundingClientRect().top>document.getElementById('result-notes').getBoundingClientRect().bottom")
    check('both result comparisons rendered', "document.querySelectorAll('#result-notes .result-row').length===6 && document.querySelectorAll('#result-fingers .result-row').length===2")
    check('dataset variety and speed context', "/varied experience/.test(document.querySelector('.dataset-range').textContent) && /varying difficulty/.test(document.querySelector('.dataset-range').textContent) && [...document.querySelectorAll('#dataset-studio .studio-tabs strong')].map(x=>x.textContent).join(',')==='Slow,Moderate,Fast'")
    check('score names the piece', "/Beethoven/.test(document.querySelector('#score>.sub').textContent) && /Moonlight Sonata/.test(document.querySelector('#score>.sub').textContent)")
    check('differences hidden by default', "!document.getElementById('score-differences').checked && document.getElementById('score-graphic').classList.contains('hide-differences') && [...document.querySelectorAll('#score-graphic .diff-mark')].every(g=>getComputedStyle(g).display==='none') && document.querySelector('.score-legend').hidden")
    c.js('document.getElementById("score-differences").click()')
    check('difference switch reveals marks', "!document.getElementById('score-graphic').classList.contains('hide-differences') && !document.querySelector('.score-legend').hidden")
    check('strong colored difference symbols', "[...document.querySelectorAll('#score-graphic .diff-mark path,#score-graphic .diff-mark ellipse')].every(m=>parseFloat(getComputedStyle(m).strokeWidth)>=2.8 && ['rgb(177, 39, 56)','rgb(166, 93, 8)'].includes(getComputedStyle(m).stroke))")
    c.js('document.getElementById("score-differences").click()')
    check('difference switch hides marks again', "document.getElementById('score-graphic').classList.contains('hide-differences')")
    c.js("document.getElementById('how').scrollIntoView({behavior:'instant'})");c.wait(.2)
    check('animation starts when visible', "document.querySelector('.method-flow').dataset.running==='true'")
    check('initially only the keyboard is visible', "[...document.querySelectorAll('.flow-node')].filter(n=>getComputedStyle(n).visibility==='visible').map(n=>n.dataset.node).join(',')==='input' && getComputedStyle(document.querySelector('.flow-grid')).visibility==='hidden' && [...document.querySelectorAll('.flow-wire')].every(n=>getComputedStyle(n).visibility==='hidden')")
    check('replay control', "document.getElementById('flow-motion').textContent==='Replay' && !document.getElementById('flow-motion').hasAttribute('aria-pressed')")
    check('complete key keeps its natural proportions', "(()=>{const k=document.querySelector('.complete-key'),v=k.viewBox.baseVal;return v.height===100 && Math.abs(k.width.baseVal.value/k.height.baseVal.value-v.width/v.height)<.001 && k.width.baseVal.value>=32})()")
    c.screenshot('desktop-method-initial')
    if '--layout-only' not in sys.argv:
        seen=[];blocks=set();counts=[];prefix_ok=True;matrix_checked=False;strip_checked=False
        for _ in range(130):
            state=c.js("(()=>{const f=document.querySelector('.method-flow'),b=f.querySelector('.active-block');return {node:f.dataset.node,done:f.dataset.completed,block:b?.dataset.block,parts:f.querySelectorAll('.flow-node.revealed').length,layers:[...f.querySelectorAll('.model-block.revealed')].map(n=>Number(n.dataset.block))}})()")
            if not seen or seen[-1]!=state['node']:
                seen.append(state['node']);print('animation build',state['node'],flush=True)
            counts.append(state['parts'])
            prefix_ok=prefix_ok and state['layers']==list(range(len(state['layers'])))
            if state['node']=='blocks' and state.get('block') is not None:blocks.add(int(state['block']))
            if state['node']=='strip' and not strip_checked:
                c.wait(.45);c.screenshot('desktop-method-key');strip_checked=True
            if state['node']=='features' and not matrix_checked:
                c.wait(.4)
                check('whole feature matrix highlights together', "document.querySelectorAll('.feature-matrix.active').length===1 && document.querySelectorAll('.feature-matrix.active .feature-cell').length===45 && new Set([...document.querySelectorAll('.feature-matrix.active .feature-cell:not(.sample-cell)')].map(c=>getComputedStyle(c).fill)).size===1 && !document.querySelector('.active-row')")
                c.screenshot('desktop-method-matrix');matrix_checked=True
            if state['done']=='true':break
            c.wait(.18)
        check('progressive animation order',json.dumps(seen)+".join(',')==='input,grid,strip,projection,embedding,features,blocks,norm,output-features,heads'")
        check('revealed structure accumulates',json.dumps(counts)+' .every((n,i,a)=>!i||n>=a[i-1])')
        check('layers appear one at a time in order',str(prefix_ok).lower()+' && '+str(len(blocks))+'===11')
        check('completed diagram remains visible', "document.querySelector('.method-flow').dataset.completed==='true' && document.querySelector('.method-flow').dataset.running==='false' && [...document.querySelectorAll('.flow-node,.model-block,.flow-wire,.flow-grid')].every(n=>getComputedStyle(n).visibility==='visible')")
        c.wait(.8)
        check('does not loop automatically', "document.querySelector('.method-flow').dataset.completed==='true' && document.querySelector('.method-flow').dataset.node==='heads'")
        check('both heads finish together', "['notes','fingers'].every(n=>document.querySelector('[data-node='+n+']').classList.contains('active'))")
        c.screenshot('desktop-method-complete')
    c.js("document.getElementById('flow-motion').click()");c.wait(.15)
    check('replay resets to the keyboard', "document.querySelector('.method-flow').dataset.completed==='false' && document.querySelector('.method-flow').dataset.node==='input' && [...document.querySelectorAll('.flow-node.revealed')].map(n=>n.dataset.node).join(',')==='input' && !document.querySelector('.flow-grid.revealed,.model-block.revealed,.flow-wire.revealed')")
    check('original component palette retained', "document.querySelectorAll('.kind-C').length===8 && document.querySelectorAll('.kind-T').length===3 && getComputedStyle(document.querySelector('.head-shape')).stroke==='rgb(82, 142, 60)' && getComputedStyle(document.querySelector('.projection-shape')).stroke==='rgb(64, 120, 188)'")
    if '--ui-only' not in sys.argv:
        for studio_index, tags in [(0,['hero','rhapsody','traumerei']),(1,['train_1','train_2','train_4'])]:
            for tag in tags:
                c.js(f'studios[{studio_index}].load("{tag}").then(()=>studios[{studio_index}].el.scrollIntoView({{behavior:"instant",block:"center"}}))');c.wait(.3)
                c.js(f'new Promise(resolve=>{{let n=0;const timer=setInterval(()=>{{if(!studios[{studio_index}].seek.disabled&&studios[{studio_index}].video.readyState>=1||++n>50){{clearInterval(timer);resolve()}}}},100)}})')
                c.js(f'studios[{studio_index}].userPaused=false; studios[{studio_index}].play()')
                c.js(f'new Promise(resolve=>{{let n=0;const timer=setInterval(()=>{{if(studios[{studio_index}].video.readyState>=2||++n>50){{clearInterval(timer);resolve()}}}},100)}})')
                c.js(f'studios[{studio_index}].pause(true)')
                check('media '+tag, f'studios[{studio_index}].id==="{tag}" && studios[{studio_index}].video.readyState>=2 && studios[{studio_index}].video.duration>9')
                c.js(f'studios[{studio_index}].seekTo(2)')
                c.js(f'new Promise(resolve=>{{let n=0;const timer=setInterval(()=>{{if(!studios[{studio_index}].video.seeking&&Math.abs(studios[{studio_index}].video.currentTime-2)<.01||++n>50){{clearInterval(timer);resolve()}}}},100)}})')
                c.js(f'studios[{studio_index}].draw()')
                check('overlay '+tag, f'document.querySelectorAll("#{"main" if studio_index==0 else "dataset"}-studio .key-overlay g").length>0')
        c.js('studios[0].load("hero").then(()=>document.getElementById("demo").scrollIntoView({behavior:"instant"}))');c.wait(.3)
        c.js('new Promise(resolve=>{let n=0;const timer=setInterval(()=>{if(!studios[0].seek.disabled||++n>50){clearInterval(timer);resolve()}},100)})')
        c.js('studios[0].seekTo(1.2)');c.wait(.2)
        c.js('studios[0].playBtn.click()');c.wait(.7)
        check('playback advances', 'studios[0].video.currentTime>1.5 && !studios[0].video.paused')
        check('video frame clock', 'Math.abs(studios[0].presentedTime-studios[0].video.currentTime)<.12')
        c.js('studios[0].pause(true)')
        # Exercise every soundtrack while retaining time and paused state.
        for track in ['ref','refpedal','pred']:
            c.js(f'document.querySelector("#main-studio [data-track={track}]").click()')
            c.js('new Promise(resolve=>{let n=0;const timer=setInterval(()=>{if(!studios[0].seek.disabled&&!studios[0].video.seeking||++n>50){clearInterval(timer);resolve()}},100)})')
            check('soundtrack '+track, f'studios[0].video.src.endsWith("hero-{track}.mp4") && studios[0].video.currentTime>1.5 && studios[0].video.paused')
    c.js('window.scrollTo({top:0,behavior:"instant"})');c.wait(.2);c.screenshot('desktop-full', True)
    for section in ['how','dataset','results','score']:
        c.js(f'document.getElementById("{section}").scrollIntoView({{behavior:"instant"}})');c.wait(.3);c.screenshot('desktop-'+section)
    for width in [390,768]:
        c.call('Emulation.setDeviceMetricsOverride',dict(width=width,height=1000,deviceScaleFactor=1,mobile=width<500));c.wait(.3)
        check('no page overflow '+str(width),'document.documentElement.scrollWidth<=innerWidth+1')
        c.js('window.scrollTo({top:0,behavior:"instant"})');c.wait(.2);c.screenshot('mobile-'+str(width), True)
    c.call('Emulation.setEmulatedMedia',dict(features=[dict(name='prefers-reduced-motion',value='reduce')]))
    c.wait(.2)
    check('reduced motion', 'studios.every(s=>s.video.paused) && document.querySelector(".method-flow").dataset.running==="false" && document.querySelector(".method-flow").dataset.completed==="true"')
    exceptions=[e for e in c.events if e.get('method')=='Runtime.exceptionThrown']
    check('no JavaScript exceptions',json.dumps(len(exceptions))+'===0')
    failed=[e for e in c.events if e.get('method')=='Network.responseReceived' and e['params']['response']['status']>=400]
    check('no failed HTTP assets',json.dumps(len(failed))+'===0')
    (QA / 'checks.json').write_text(json.dumps(checks,indent=2))
    assert all(t['passed'] for t in checks), [t for t in checks if not t['passed']]


if __name__ == '__main__':
    handler = functools.partial(QuietHandler, directory=str(PAGE))
    server = http.server.ThreadingHTTPServer(('127.0.0.1',18769),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    log = open(QA/'chrome.log','w')
    profile = tempfile.mkdtemp(prefix='chrome-',dir=QA)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); debug_port=sock.getsockname()[1]
    chrome = subprocess.Popen(['/opt/google/chrome/chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--disable-background-networking','--remote-debugging-port='+str(debug_port),'--user-data-dir='+profile,'--no-first-run','about:blank'],stdout=log,stderr=log,start_new_session=True)
    try:
        for _ in range(100):
            try:
                c=CDP('http://127.0.0.1:'+str(debug_port));break
            except (OSError,StopIteration): time.sleep(.1)
        else: raise RuntimeError('Chrome did not start')
        run(c)
    finally:
        try:
            os.killpg(chrome.pid,signal.SIGTERM);chrome.wait(timeout=10)
        except (ProcessLookupError,subprocess.TimeoutExpired):
            try: os.killpg(chrome.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        server.shutdown();log.close()
