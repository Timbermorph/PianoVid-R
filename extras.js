"use strict";
(() => {
  const check=document.getElementById('score-differences'), graphic=document.getElementById('score-graphic');
  const original=document.getElementById('score-original'), prediction=document.getElementById('score-prediction'), edition=document.getElementById('score-edition');
  // The original score replaces the prediction in place; differences belong to the prediction only.
  function toggle(){
    const showOriginal=original.checked;
    prediction.classList.toggle('inactive',showOriginal);edition.classList.toggle('inactive',!showOriginal);
    check.disabled=showOriginal;
    graphic.classList.toggle('hide-differences',!check.checked);
    document.querySelector('.score-legend').hidden=!check.checked||showOriginal;
  }
  check.addEventListener('change',toggle);original.addEventListener('change',toggle);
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
