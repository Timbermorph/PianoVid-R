"use strict";
(() => {
  const flow=document.querySelector('.method-flow'), replay=document.getElementById('flow-motion');
  const reduce=matchMedia('(prefers-reduced-motion: reduce)');
  const stages=[
    {node:'input',duration:1100},
    {node:'grid',duration:1300},
    {node:'strip',duration:1400},
    {node:'projection',duration:1000},
    {node:'embedding',duration:1000},
    {node:'features',duration:1400},
    ...[...'CCTCCTCCTCC'].map((kind,block)=>({node:'blocks',kind,block,duration:500})),
    {node:'norm',duration:1000},
    {node:'output-features',duration:1300},
    {node:'heads',duration:1600}
  ];
  const total=stages.reduce((t,s)=>t+s.duration,0);
  const first=node=>stages.findIndex(s=>s.node===node);
  const revealAt={...Object.fromEntries(stages.map(s=>[s.node,first(s.node)])),C:first('blocks'),T:stages.findIndex(s=>s.kind==='T')};
  let elapsed=reduce.matches?total:0,last=null,phase=-1,visible=false,completed=reduce.matches;
  flow.dataset.mode='progressive';
  replay.setAttribute('aria-label','Replay method animation');
  function paint(){
    let t=elapsed,index=0;
    while(index<stages.length-1&&t>=stages[index].duration)t-=stages[index++].duration;
    if(index===phase)return;
    phase=index;
    const step=stages[index];
    flow.dataset.phase=String(index);flow.dataset.node=step.node;flow.dataset.blockKind=step.kind||'';
    flow.querySelectorAll('[data-node]').forEach(n=>{
      const key=['notes','fingers'].includes(n.dataset.node)?'heads':n.dataset.node;
      n.classList.toggle('revealed',index>=revealAt[key]);
      n.classList.toggle('active',key===step.node||(key==='input'&&step.node==='grid'));
    });
    flow.querySelectorAll('[data-reveal]').forEach(n=>{
      n.classList.toggle('revealed',index>=revealAt[n.dataset.reveal]);
      n.classList.toggle('active',n.dataset.reveal===step.node);
    });
    flow.querySelectorAll('.model-block').forEach(n=>{
      n.classList.toggle('revealed',index>=first('blocks')+Number(n.dataset.block));
      n.classList.toggle('active-block',step.node==='blocks'&&Number(n.dataset.block)===step.block);
    });
  }
  function sync(){
    flow.dataset.completed=String(completed);
    flow.dataset.running=String(visible&&!completed&&!reduce.matches&&!document.hidden);
    replay.disabled=reduce.matches;last=null;
  }
  function reset(){
    elapsed=0;phase=-1;completed=false;last=null;
    flow.scrollLeft=0;paint();sync();
  }
  replay.addEventListener('click',()=>{
    reset();flow.scrollIntoView({block:'center',behavior:'smooth'});
  });
  reduce.addEventListener('change',()=>{
    if(reduce.matches){elapsed=total;phase=-1;completed=true;paint();sync()}else reset();
  });
  document.addEventListener('visibilitychange',sync);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync()},{threshold:.18}).observe(flow);
  function frame(now){
    if(flow.dataset.running==='true'){
      if(last!==null)elapsed=Math.min(total,elapsed+2*Math.min(now-last,100));
      last=now;paint();
      if(elapsed>=total){completed=true;sync()}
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
