"use strict";
(() => {
  const flow=document.querySelector('.method-flow'), motion=document.getElementById('flow-motion');
  const reduce=matchMedia('(prefers-reduced-motion: reduce)');
  const stages=[
    {node:'input',duration:3600},
    {node:'strip',duration:3600},
    {node:'projection',duration:2800},
    {node:'embedding',duration:2800},
    {node:'features',duration:3600},
    ...[...'CCTCCTCCTCC'].map((kind,block)=>({node:'blocks',kind,block,duration:850})),
    {node:'norm',duration:2800},
    {node:'output-features',duration:3600},
    {node:'heads',duration:4500}
  ];
  const total=stages.reduce((t,s)=>t+s.duration,0);
  let elapsed=0, last=null, phase=-1, visible=false, userPaused=false;
  flow.dataset.mode='animated';
  function paint(){
    let t=elapsed,index=0;
    while(index<stages.length-1&&t>=stages[index].duration)t-=stages[index++].duration;
    if(index===phase)return;
    phase=index;
    const step=stages[index];
    flow.dataset.phase=String(index);flow.dataset.node=step.node;flow.dataset.blockKind=step.kind||'';
    flow.classList.toggle('column-revealed',index>0);
    flow.querySelectorAll('[data-node]').forEach(n=>{
      const active=n.dataset.node===step.node||(step.node==='heads'&&['notes','fingers'].includes(n.dataset.node));
      n.classList.toggle('active',active);
      n.querySelectorAll('.model-block').forEach(b=>b.classList.toggle('active-block',active&&Number(b.dataset.block)===step.block));
    });
  }
  function sync(){
    const paused=userPaused||reduce.matches;
    flow.dataset.running=String(visible&&!paused&&!document.hidden);
    flow.classList.toggle('paused',paused);
    motion.textContent=paused?'Play animation':'Pause animation';
    motion.setAttribute('aria-pressed',String(paused));motion.disabled=reduce.matches;
    last=null;
  }
  motion.addEventListener('click',()=>{userPaused=!userPaused;sync()});
  reduce.addEventListener('change',sync);
  document.addEventListener('visibilitychange',sync);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()},{threshold:.18}).observe(flow);
  function frame(now){
    if(flow.dataset.running==='true'){
      if(last!==null)elapsed=(elapsed+Math.min(now-last,100))%total;
      last=now;paint();
    }else last=null;
    requestAnimationFrame(frame);
  }
  paint();sync();requestAnimationFrame(frame);
  const check=document.getElementById('score-differences'), graphic=document.getElementById('score-graphic');
  function toggle(){graphic.classList.toggle('hide-differences',!check.checked);document.querySelector('.score-legend').hidden=!check.checked}
  check.addEventListener('change',toggle);
  toggle();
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
