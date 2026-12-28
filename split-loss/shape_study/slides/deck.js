const $ = s=>document.querySelector(s);
const $$ = s=>Array.from(document.querySelectorAll(s));
const slides=$$('.slides section'), pad=n=>String(n).padStart(2,'0');
const deck = new Reveal($('.reveal'),{embedded:true,disableLayout:true,controls:false,progress:false,center:false,hash:true,overview:false,transition:'none',keyboard:true,touch:false,help:false,slideNumber:false,disableIframeSelfFocus:true});
function show(){
  const k=deck.getIndices().h;
  $('#counter').innerHTML='<b>'+pad(k+1)+'</b> / '+pad(slides.length);
  $('#prev').disabled=k===0;
  $('#next').textContent=k===slides.length-1?'Restart':'Next';
  for(const loc of ['#rail','#items']) $$(loc+' button').forEach((b,i)=>{
    b.classList.toggle('done',i<k);if(i===k)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');
  });
  const canvas=slides[k].querySelector('canvas');
  if(canvas){if(!canvas.redraw)bindSurface(canvas);else canvas.redraw()}
  slides[k].scrollTop=0;
}
slides.forEach((s,i)=>{
  const name=s.dataset.title, t=pad(i+1)+' '+name;
  const b=document.createElement('button');b.title=t;b.setAttribute('aria-label',t);
  b.onclick=()=>deck.slide(i);$('#rail').append(b);
  const c=document.createElement('button');c.innerHTML='<span>'+pad(i+1)+'</span>'+name;
  c.onclick=()=>{$('#menu').close();deck.slide(i)};$('#items').append(c);
});
$('#prev').onclick=()=>deck.prev();
$('#next').onclick=()=>deck.getIndices().h===slides.length-1?deck.slide(0):deck.next();
$('#open').onclick=()=>{$('#menu').showModal();$('#menu [aria-current]').focus()};
$('#close').onclick=()=>$('#menu').close();
$('#menu').addEventListener('click',e=>{if(e.target===$('#menu'))e.target.close()});
$('#menu').addEventListener('keydown',e=>e.stopPropagation());
if(!document.fullscreenEnabled) $('#full').hidden=true;
$('#full').onclick=async()=>{if(document.fullscreenElement) await document.exitFullscreen();else await document.documentElement.requestFullscreen()};
document.addEventListener('fullscreenchange',()=>$('#full').setAttribute('aria-label',document.fullscreenElement?'Exit full screen':'Full screen'));
let touch;
$('main').addEventListener('touchstart',e=>{touch=e.target.closest('canvas,button,a')?null:e.touches[0]},{passive:true});
$('main').addEventListener('touchend',e=>{if(!touch)return;const dx=e.changedTouches[0].clientX-touch.clientX,dy=e.changedTouches[0].clientY-touch.clientY;if(Math.abs(dx)>60&&Math.abs(dx)>Math.abs(dy)*1.6)dx>0?deck.prev():deck.next();touch=null},{passive:true});
deck.on('slidechanged',show);deck.initialize().then(show);

const {radii,n,m,roughness}=window.phantom;
const ring=Array.from({length:n},(_,i)=>{
 const a=2*Math.PI*i/n,r=radii[0][m/2*n+i]/100;
 return [r*Math.cos(a),r*Math.sin(a)].map(x=>x.toFixed(3)).join(',');
}).join(' ');
$('#outlinePlot').innerHTML='<svg viewBox="-39 -34 78 68" role="img" aria-label="Central cross-section of a synthetic lobed shape and its left-right reflection"><path d="M-39 0H39 M0 -34V34" stroke="#64858b" stroke-dasharray=".9 1.15" stroke-width=".22"/><polygon points="'+ring+'" fill="#92e5cc25" stroke="#92e5cc" stroke-width=".62"/><polygon points="'+ring+'" transform="scale(-1 1)" fill="#ffae7e20" stroke="#ffae7e" stroke-width=".62"/></svg>';
for(let k=0;k<5;k++) $('#foldGrid').insertAdjacentHTML('beforeend','<div class="fold"><span>Fold '+(k+1)+'</span>'+Array.from({length:20},(_,i)=>'<i class="'+(Math.floor(i/4)===k?'hold':'train')+'"></i>').join('')+'</div>');
function toggles(id,action){
 const choices=$$(id+' button');
 const select=b=>{choices.forEach(c=>c.setAttribute('aria-pressed',String(c===b)));action(b.dataset.value)};
 choices.forEach(b=>b.onclick=()=>select(b));select(choices.find(b=>b.getAttribute('aria-pressed')==='true')||choices[0]);
}
toggles('#grid',v=>{const c=$('#splits canvas');c.dataset.grid=v;c.redraw?.()});
toggles('#smooth',v=>{
 const c=$('#roughness canvas');c.dataset.level=v;c.redraw?.();
 $('#smoothCaption').innerHTML='<span>Synthetic surface</span><span>'+(v==='1'?'1 mm reference':(100*roughness[+v-2]).toFixed(2)+'% less area')+'</span>';
});

const measures=[
 ['dice','Whole-tumor Dice','Dice',4,true],
 ['surface_dice_2mm','Surface Dice','Surface Dice',4,true,'2 mm'],
 ['hd95_mm','HD95','HD95',2,false,'mm'],
 ['local_error','Local shape error','Local shape',4,false],
 ['rough_error','Roughness error','Roughness',2,false,'percentage points'],
 ['detached_fp_ml','Detached false positives','Detached volume',2,false,'mL'],
 ['curvature_error','Curvature error (post hoc)','Curvature',5,false,'mm⁻¹']
];
const names=['Local splits','Curvature','Roughness'],arms=['split','curvature','roughness'];
function display(study){
 const {stats}=study;
 $('#resultTitle').textContent=study.heading;$('#resultNote').textContent=study.note;
 $('#conclusionTitle').textContent=study.conclusion;$('#conclusionBody').textContent=study.interpretation;$('#replayNote').textContent=study.audit;
 $('#source').href=study.url;
 $('#resultsTable').innerHTML='<table><thead><tr><th>Measure</th>'+names.map(n=>'<th>'+n+'</th>').join('')+'</tr></thead><tbody>'+measures.slice(0,6).map(([key,label,short,dec,higher,unit])=>{
  const vals=arms.map(a=>stats.arms[a][key].mean),best=(higher?Math.max:Math.min)(...vals);
  return '<tr><td>'+label+(unit?' <small>('+unit+')</small>':'')+'</td>'+vals.map(v=>'<td class="'+(v===best?'best':'')+'">'+v.toFixed(dec)+'</td>').join('')+'</tr>';
 }).join('')+'</tbody></table>';
 $('#metric').innerHTML=measures.map(([key,label,short])=>'<button data-value="'+key+'">'+short+'</button>').join('');
 toggles('#metric',key=>{
   const [,label,,dec,higher,unit]=measures.find(d=>d[0]===key);
   const report=arms.slice(1).map(a=>stats[a+'_minus_split'][key]);
   const lim=1.14*Math.max(...report.flatMap(row=>row.ci95.map(Math.abs)))||1;
   const pct=v=>50+50*v/lim;
   const fmt=v=>(v>0?'+':'')+v.toFixed(dec).replace('-','−');
   $('#plot').innerHTML='<div class="metricLabel">'+label+(unit?' ('+unit+')':'')+' · '+(higher?'increase':'reduction')+' versus local splits</div><div class="plotHead"><div></div><span><span>Favors splits</span><span>Favors alternative</span></span><small>Mean gain [95% interval]</small></div>'+report.map((d,i)=>{
     const [lo,hi]=higher?d.ci95:[-d.ci95[1],-d.ci95[0]],v=higher?d.mean:-d.mean;
     return '<div class="plotrow"><div>'+names[i+1]+'</div><div class="bar" aria-hidden="true"><div class="interval" style="left:'+pct(lo)+'%;width:'+(pct(hi)-pct(lo))+'%"></div><div class="point" style="left:'+pct(v)+'%"></div></div><div class="estimate">'+fmt(v)+' ['+fmt(lo)+', '+fmt(hi)+']<small>Better in '+d.wins+' of '+d.n+' patients</small></div></div>';
   }).join('');
 });
}
if(window.study) display(window.study);
