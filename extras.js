"use strict";
(() => {
  const metrics = {
    notes: {text: "Correct pitch, starting within 0.05 seconds of the recorded note. The score accounts for missed and extra notes.",unit:"Note recognition (F1) · PianoVid-R test set", rows:[["PianoLite",92.6],["V2N",78.4],["PPAN",68.4],["S2S",70.3],["V2R",59.3],["Lee et al.",26.3]]},
    fingers: {text:"Correct hand and finger, checked at each labelled note start.",unit:"Correct finger (%) · PianoVid-R test set",rows:[["PianoLite",80.9],["Lee et al.",47.4]]}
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
  const flow=document.querySelector('.method-flow');
  const progress=document.getElementById('flow-progress');
  const back=document.getElementById('flow-back'), next=document.getElementById('flow-next');
  const status=document.getElementById('flow-stage');
  const steps=[
    {node:'input',label:'Input video'},
    {node:'columns',label:'Key columns'},
    {node:'strip',label:'G♯3 across five frames'},
    {node:'projection',label:'Projection'},
    {node:'embedding',label:'Key + time embedding'},
    ...Array.from({length:5},(_,row)=>({node:'features',row,label:`Key features · row ${row+1}`})),
    ...[...'CCTCCTCCTCC'].map((kind,block)=>({node:'blocks',block,kind,label:`${kind==='C'?'Cross-key':'Temporal'} block · ${block+1} / 11`})),
    {node:'norm',label:'LayerNorm'},
    ...Array.from({length:5},(_,row)=>({node:'output-features',row,label:`Output features · row ${row+1}`})),
    {node:'notes',label:'Note predictions'},
    {node:'fingers',label:'Finger predictions'},
    {node:'heads',label:'Notes and fingers'}
  ];
  flow.dataset.mode='manual';
  progress.max=String(steps.length-1);
  function paint(){
    const index=Math.max(0,Math.min(steps.length-1,Number(progress.value))), step=steps[index];
    progress.value=String(index);
    progress.style.setProperty('--progress',`${index/(steps.length-1)*100}%`);
    progress.setAttribute('aria-valuetext',`${index+1} of ${steps.length}: ${step.label}`);
    status.textContent=step.label;
    flow.dataset.step=String(index);
    flow.dataset.blockKind=step.kind||'';
    flow.querySelectorAll('[data-node]').forEach(n=>{
      const current=step.node===n.dataset.node||(step.node==='heads'&&['notes','fingers'].includes(n.dataset.node));
      n.classList.toggle('active',current);
      n.querySelectorAll('.feature-row').forEach(row=>row.classList.toggle('active-row',current&&Number(row.dataset.row)===step.row));
      n.querySelectorAll('.model-block').forEach(block=>block.classList.toggle('active-block',current&&Number(block.dataset.block)===step.block));
    });
    back.disabled=index===0;next.disabled=index===steps.length-1;
    // On narrow screens, a reader's step change also brings that location
    // into view. The diagram never advances or scrolls on its own.
    if(flow.scrollWidth>flow.clientWidth){
      const target=flow.querySelector('.active-block')||flow.querySelector('.active-row')||flow.querySelector('.flow-node.active');
      const box=target.getBoundingClientRect(), viewport=flow.getBoundingClientRect();
      flow.scrollLeft+=box.left+box.width/2-viewport.left-viewport.width/2;
    }
  }
  progress.addEventListener('input',paint);
  back.addEventListener('click',()=>{progress.value=String(Number(progress.value)-1);paint()});
  next.addEventListener('click',()=>{progress.value=String(Number(progress.value)+1);paint()});
  paint();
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
