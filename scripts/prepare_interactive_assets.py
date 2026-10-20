"""Build the interactive preview from the existing, consented project-page clips.
Run with the audeo environment. All writes go to this independent checkout.
"""
import csv,json,sys,subprocess,shutil
from pathlib import Path
import cv2,numpy as np
ROOT=Path('/home/wiss/ljia/ECCV_PianoProject')
sys.path.insert(0,str(ROOT))
from scripts.tools.finger_notes_common import RecordingFingerRolls,gt_finger_for_notes
OUT=Path(__file__).resolve().parents[1]/'dist/assets';OUT.mkdir(parents=True,exist_ok=True)
CACHE=Path(__file__).resolve().parents[1]/'.asset-cache';CACHE.mkdir(parents=True,exist_ok=True)
DATA=Path('/storage/slurm/ljia/dataset/chunked_pianovid_rb')
rows=list(csv.DictReader(open(DATA/'dataset_r.csv')))
rolls=RecordingFingerRolls()
geo=json.load(open(ROOT/'scripts/tools/pianovid_r_key_geometry.json'))['boxes']
clips=[('hero','Moonlight Sonata','Beethoven · I. Adagio sostenuto','test'),('rhapsody','Hungarian Rhapsody No. 2','Liszt · opening','validation'),('traumerei','Träumerei','Schumann · Kinderszenen','validation'),('train_1','A measured pace','Training set · recorded notes & finger labels','training'),('train_2','A flowing passage','Training set · recorded notes & finger labels','training'),('train_3','A faster passage','Training set · recorded notes & finger labels','training')]
manifest=[]
for tag,title,subtitle,split in clips:
 meta=json.load(open(ROOT/f'website/assets/video/{tag}.json'));start=meta['start'];dur=meta['dur'];rec=meta['recording'];training=split=='training'
 refs=[dict(n) for n in meta['ref_notes'] if n['on']<start+dur and n['off']>start]
 roll=rolls.get(rec)
 codes=gt_finger_for_notes(roll,np.array([n['on'] for n in refs]),np.array([n['m'] for n in refs]),25.)
 for n,code in zip(refs,codes):
  code=int(code);n.update(f=(code-1)%5+1 if 1<=code<=10 else 0,h=(code-1)//5 if 1<=code<=10 else -1)
 if training:pred=[dict(n) for n in refs]
 else:
  pred=[dict(on=float(r['onset_s']),off=float(r['offset_s']),m=int(r['midi']),v=float(r['velocity']),f=int(r['finger_in_hand']),h=int(r['hand'])) for r in csv.DictReader(open(ROOT/meta['predictions'])) if float(r['onset_s'])<start+dur and float(r['offset_s'])>start]
  used=set()
  for p in sorted(pred,key=lambda n:n['on']):
   match=[(abs(p['on']-r['on']),i,r) for i,r in enumerate(refs) if i not in used and r['m']==p['m'] and abs(r['on']-p['on'])<=.05]
   if match:
    _,i,r=min(match);used.add(i);p['match']=True;p['refFinger']=r['f'];p['refHand']=r['h'];r['match']=True
   else:p['match']=False
 for n in pred+refs:n['on']=round(n['on']-start,4);n['off']=round(n['off']-start,4)
 pitches=[n['m'] for n in pred+refs];lo=max(21,min(pitches)-2);hi=min(108,max(pitches)+2)
 crop=[max(0,geo[str(lo)][0]-9),min(800,geo[str(hi)][1]+9)]
 obj=dict(id=tag,title=title,subtitle=subtitle,split=split,duration=dur,notes=pred,reference=refs,geometry=geo,crop=crop,recording=rec,start=start)
 (OUT/f'{tag}.json').write_text(json.dumps(obj,separators=(',',':')))
 manifest.append({k:obj[k] for k in ['id','title','subtitle','split','duration']})
 target=CACHE/f'{tag}.mp4'
 if not target.exists():
  rrows=[r for r in rows if r['record_time']==rec];cap=None;current=None
  p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','800x126','-r','25','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
  first=round(start*25)
  for frame in range(first,first+round(dur*25)):
   row=next(r for r in rrows if int(r['start_frame'])<=frame<int(r['start_frame'])+int(r['num_frames']))
   if row is not current:
    if cap is not None:cap.release()
    cap=cv2.VideoCapture(str(DATA/row['chunk_path']));cap.set(cv2.CAP_PROP_POS_FRAMES,frame-int(row['start_frame']));current=row
   ok,img=cap.read();assert ok,(tag,frame)
   img=img[:126];p.stdin.write(img.tobytes())
   if frame==first:cv2.imwrite(str(OUT/f'{tag}.jpg'),img)
  cap.release();p.stdin.close();assert p.wait()==0
 for track in (['refpedal'] if training else ['pred','ref','refpedal']):
  dest=CACHE/f'{tag}-{track}.m4a'
  if not dest.exists():subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(ROOT/f'website/assets/video/{tag}_{track}audio.mp4'),'-vn','-c:a','copy',str(dest)],check=True)
  # Keep A/V on one media clock. The video bytes are identical across tracks.
  mux=OUT/f'{tag}-{track}.mp4'
  if not mux.exists():subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(target),'-i',str(dest),'-map','0:v:0','-map','1:a:0','-c','copy','-movflags','+faststart',str(mux)],check=True)
 print(tag,len(pred),len(refs),flush=True)
(OUT/'clips.json').write_text(json.dumps(manifest))
for name in ['hero_score.svg','hero_score.musicxml','hero_score.mid','moonlight_printed_bars1-6.png','overview.png']:
 shutil.copy2(ROOT/'website/assets/img'/name,OUT/name)
# Transfer retains the original annotated example and its license.
subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(ROOT/'website/assets/video/vamfingers_predaudio.mp4'),'-c','copy',str(OUT/'transfer.mp4')],check=True)
shutil.copy2(ROOT/'website/assets/video/vamfingers_poster.jpg',OUT/'transfer.jpg')
