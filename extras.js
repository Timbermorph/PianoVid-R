"use strict";
(() => {
  const metrics = {
    notes: {text: "A note counts as correct when its pitch matches and it starts within 0.05 seconds of the recorded note. The score balances missed and extra notes.",unit:"Note recognition score (F1, 0–100) · PianoVid-R test set", rows:[["PianoLite",92.6],["V2N",78.4],["PPAN",68.4],["S2S",70.3],["V2R",59.3],["Lee et al.",26.3]]},
    fingers: {text:"At each labelled recorded note start, how often the model identifies the correct hand and finger.",unit:"Correct finger (%) · PianoVid-R test set",rows:[["PianoLite",80.9],["Lee et al.",47.4]]}
  };
  const buttons=[...document.querySelectorAll('[data-metric]')];
  function result(key){
    const m=metrics[key];
    document.getElementById('result-explanation').textContent=m.text;
    document.getElementById('result-unit').textContent=m.unit;
    document.getElementById('result-bars').innerHTML=m.rows.slice().sort((a,b)=>b[1]-a[1]).map(([name,v])=>`<div class="result-row ${name==='PianoLite'?'ours':''}" aria-label="${name}: ${v}"><span>${name}</span><span class="result-track"><i style="width:${v}%"></i></span><span class="result-value">${v.toFixed(1)}</span></div>`).join('');
    buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.metric===key)));
  }
  buttons.forEach(b=>b.addEventListener('click',()=>result(b.dataset.metric)));result('notes');
  const flow=document.querySelector('.method-flow'), svg=flow.querySelector('svg'), phases=[...flow.querySelectorAll('[data-phase]')], motion=document.getElementById('flow-motion');
  let elapsed=0,previous=null,paused=matchMedia('(prefers-reduced-motion: reduce)').matches,visible=false;
  const paint=()=>{
    const phase=Math.min(4,Math.floor(elapsed/2400)), progress=(elapsed%2400)/2400;
    phases.forEach(p=>p.classList.toggle('active',phase===+p.dataset.phase));
    flow.querySelectorAll('.model-block').forEach((b,i)=>b.classList.toggle('active-block',phase===2&&Math.floor(progress*11)===i));
    flow.querySelectorAll('.feature-cell').forEach(b=>b.classList.toggle('lit',(phase===1||phase===3)&&+b.dataset.col===Math.floor(progress*5)));
  };
  function updateMotion(){paused?svg.pauseAnimations():svg.unpauseAnimations();flow.classList.toggle('paused',paused);motion.textContent=paused?'Play animation':'Pause animation';motion.setAttribute('aria-pressed',String(paused));}
  motion.addEventListener('click',()=>{paused=!paused;previous=null;updateMotion()});
  matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change',e=>{paused=e.matches;previous=null;updateMotion()});
  new IntersectionObserver(([e])=>{visible=e.isIntersecting;previous=null;if(!visible)svg.pauseAnimations();else if(!paused)svg.unpauseAnimations()}).observe(flow);
  function frame(t){if(!paused&&visible&&!document.hidden){if(previous!==null)elapsed=(elapsed+t-previous)%12000;previous=t;paint()}else previous=null;requestAnimationFrame(frame)}
  updateMotion();paint();requestAnimationFrame(frame);
  const check=document.getElementById('score-differences'), graphic=document.getElementById('score-graphic');
  function toggle(){graphic.classList.toggle('hide-differences',!check.checked);document.querySelector('.score-legend').hidden=!check.checked}
  check.addEventListener('change',toggle);
  // Inline only this local SVG so differences can be hidden without changing the notation.
  if (!graphic.querySelector('svg')) fetch('assets/hero_score.svg').then(r=>{if(!r.ok)throw Error(r.status);return r.text()}).then(text=>{
    const doc=new DOMParser().parseFromString(text,'image/svg+xml');const root=doc.documentElement;
    if(root.localName!=='svg')throw Error('Invalid score');graphic.replaceChildren(document.importNode(root,true));toggle();
  }).catch(()=>{check.disabled=true;check.closest('label').title='Serve this folder over HTTP to toggle score markings';});
  document.getElementById('bib-copy').addEventListener('click',async e=>{
    const text=document.getElementById('bib').textContent;
    try {await navigator.clipboard.writeText(text)}catch(_){const t=document.createElement('textarea');t.value=text;document.body.append(t);t.select();document.execCommand('copy');t.remove()}
    e.target.textContent='Copied';setTimeout(()=>e.target.textContent='Copy BibTeX',1800);
  });
})();
