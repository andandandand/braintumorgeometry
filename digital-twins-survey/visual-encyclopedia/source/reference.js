
const asText=v=>String(v||'').replaceAll('_',' '),listify=s=>s.split(' ');
function citation(p){return esc(p.first_author)+' et al. · '+p.year}
function rowPaper(p,open=false){
 const tr=A.trials.find(x=>x.evidence_key===p.key),m=A.methods.find(x=>x.key===p.key);
 let use=terms.filter(t=>t.refs.includes(p.key));
 return `<details class="paper" ${open?'open':''}><summary><span>${esc(p.title)}</span><small>${esc(p.first_author)}${p.authors.includes(' | ')?' et al.':''} · ${p.year} · ${esc(p.venue)}</small></summary>
 <div class="tags">${[p.role,p.capability!=='NA'?'L'+p.capability:null,p.molecular,p.design_code].filter(v=>v&&v!=='NA').map(v=>`<span>${esc(v)}</span>`).join('')}</div>
 ${fields(p,['design','cohort','input','endpoint','finding','limitation'])}
 ${m?`<details><summary>Computational method</summary>${fields(m,Object.keys(m).slice(1))}</details>`:''}
 ${tr?`<p><a href="${esc(tr.registration_url)}" target="_blank" rel="noopener">${tr.nct_id}</a> · ${esc(tr.how_used)}</p>`:''}
 ${use.length?`<div class="row wrap chips">${use.map(t=>link(t.id)).join('')}</div>`:'<p class="quiet">Contextual reference for the survey.</p>'}
 <div class="row wrap"><a target="_blank" rel="noopener" href="${esc(p.url)}">DOI ${esc(p.doi)} ${icon('external',15)}</a>${btn('bib','BibTeX','small').replace('data-action','data-key="'+p.key+'" data-action')}${tr?.pubmed_url?`<a href="${esc(tr.pubmed_url)}" target="_blank" rel="noopener">PubMed</a>`:''}</div></details>`
}
function fields(obj,keys){
 return `<dl>${keys.filter(k=>obj[k]).map(k=>`<dt>${esc(asText(k))}</dt><dd>${String(obj[k]).startsWith('https://')?`<a href="${esc(obj[k])}" target="_blank" rel="noopener">${esc(obj[k])}</a>`:esc(obj[k])}</dd>`).join('')}</dl>`
}
function bibAction(){action.bib=b=>dl(b.dataset.key+'.bib',A.bib[b.dataset.key]+'\n','application/x-bibtex')}
const comparePairs=A.guides.pairs;
const tiers=['','Foundational','Advanced reference','Essential terminology'];
function dictionary(d='all',q=''){
 const domain=d==='all'?-1:Number(d);
 $main.innerHTML=pageHead('Dictionary',`${terms.length} concepts in ${domains.length} domains. Search by name, acronym, symbol or a phrase from a definition.`,routeBtn('notation','Notation & acronyms '+icon('arrow')))+`
 <div class="filters"><input type="search" id="lookup" autocomplete="off" placeholder="Search the dictionary" aria-label="Search the dictionary" value="${esc(q)}"><select id="domain" aria-label="Scientific domain"><option value="-1">All domains</option>${opts(domains,domain)}</select><select id="tier" aria-label="Depth"><option value="0">All depths</option>${opts(tiers.slice(1),-1).replace(/value="(\d+)"/g,(_,n)=>'value="'+(+n+1)+'"')}</select>${btn('clear','Clear')}</div>
 <div id="alphabet" class="row wrap"></div><p class="quiet" id="resultcount" role="status"></p><div id="results"></div>`;
 let letter='';
 function show(){
 const q=$('#lookup').value,d=+$('#domain').value,l=+$('#tier').value;let sub=search(q).filter(t=>(d===-1||d===t.domain)&&(!l||l===t.tier));
 const initial=t=>/^[a-z]/i.test(t.term)?t.term[0].toUpperCase():'#';
 $('#alphabet').innerHTML=['All','#',...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map(a=>`<button data-letter="${a}" class="${a===(letter||'All')?'selected':''}" ${a!=='All'&&!sub.some(t=>initial(t)===a)?'disabled':''}>${a}</button>`).join('');
 if(letter)sub=sub.filter(t=>initial(t)===letter);$('#resultcount').textContent=sub.length+' matching '+(sub.length===1?'entry':'entries');
 $('#results').innerHTML=sub.length?sub.map(t=>`<a class="defrow" href="#term/${t.id}"><div><strong>${esc(t.term)}</strong><small>${esc(domains[t.domain])}</small></div><span>${esc(t.definition)}</span>${icon('chev',18)}</a>`).join(''):'<p class="empty">No matching terms. Clear a filter or use a shorter phrase.</p>'
 }
 $('#alphabet').onclick=e=>{let v=e.target.dataset.letter;if(v){letter=v==='All'?'':v;show()}};
 for(let i of ['lookup','domain','tier'])$('#'+i).oninput=()=>{letter='';show()};action.clear=()=>{letter='';$('#lookup').value='';$('#domain').value=-1;$('#tier').value=0;show()};show()
}
function badges(t){
 let b=['Established knowledge'];
 if([6,7,8,9,10].includes(t.domain))b=['Mathematical result','Modeling assumption'];
 if([11,12].includes(t.domain))b=['Modeling assumption','Computational evidence'];
 if(hasFramework(t.id))b=['Survey contribution'];
 if(t.refs.some(k=>['E4','E5','E6','E3'].includes(P[k].design_code)))b.push('Clinical evidence');
 if(t.refs.some(k=>P[k].design_code==='E2'))b.push('Preclinical evidence');
 if(t.refs.some(k=>P[k].design_code==='E1')&&!b.includes('Computational evidence'))b.push('Computational evidence');
 if(['molecular-conditioning','regional-model','molecular-evolution','surrogate-model','counterfactual'].includes(t.id))b.push('Research hypothesis');
 return `<div class="tags">${b.map(x=>`<span>${x}</span>`).join('')}</div>`
}
function hasFramework(id){return ['benchmark-suite','anatomical-twin','updated-twin','validated-forecast','molecular-annotation','molecular-stratification','molecular-conditioning','regional-model','molecular-evolution','policy-evaluation'].includes(id)}
function equationUI(t,e){
 if(!e)return t.math?`<section class="formula"><h3>Mathematical notation</h3><div class="math">${esc(t.math)}</div></section>`:'';
 return `<section class="formula"><h3>${esc(e.title)}</h3><div class="math">${e.markup||esc(e.latex)}</div><div class="symbols row wrap">${e.symbols.map(([s],i)=>`<button class="btn small ${!i?'active':''}" data-symbol="${i}">${esc(s)}</button>`).join('')}</div><p class="symbol-read" aria-live="polite">${esc(e.symbols[0][1])}</p>
 <details ${state.mode==='Research'?'open':''}><summary>Work through the equation</summary><ol>${e.steps.map(s=>`<li>${esc(s)}</li>`).join('')}</ol><p>${esc(e.limit)}</p></details>
 <div class="row wrap">${btn('copy','Copy LaTeX','small')}${routeBtn('lab/'+e.lab,'Experiment with this model '+icon('arrow',15),'small')}</div><div id="copy-area"></div></section>`
}
function wireEquation(e){
 if(!e)return;$('.symbols').onclick=ev=>{let b=ev.target.closest('[data-symbol]');if(!b)return;$$('.symbols button').forEach(x=>x.classList.toggle('active',x===b));$('.symbol-read').textContent=e.symbols[b.dataset.symbol][1]};
 action.copy=async()=>{try{await navigator.clipboard.writeText(e.latex);notice('LaTeX copied')}catch{$('#copy-area').innerHTML=`<textarea readonly aria-label="LaTeX source">${esc(e.latex)}</textarea>`;$('#copy-area textarea').select()}}
}
function labLink(id){let n=labFor(id);return routeBtn('lab/'+n,labNames[n-1]+' '+icon('arrow',16),'small')}
function relatedIds(t){return [...new Set([...t.related,...A.guides.cross.flatMap(([a,rel,b])=>a===t.id?[b]:b===t.id?[a]:[]),...comparePairs.flatMap(([a,b])=>a===t.id?[b]:b===t.id?[a]:[])])].filter(s=>T[s])}
function articleControl(t){return `<div class="row wrap">${btn('save',icon('mark',16)+(state.marks.includes(t.id)?'Saved':'Save'),'small')}${routeBtn('graph/'+t.id,'Graph','small')}${routeBtn('compare/'+t.id+'/'+(comparePairs.find(x=>x[0]===t.id)?.[1]||t.related[0]),'Compare','small')}${mini('print','Print entry','book')}</div>`}
function entry(id){
 let t=T[id];if(!t){dictionary();return}
 state.history=[id,...state.history.filter(x=>x!==id)].slice(0,100);save();let e=eqIndex[id],rd=relatedIds(t),paired=comparePairs.find(x=>x.slice(0,2).includes(id)),supp=(A.sources||[]).filter(s=>s.topics.includes(id));
 let next=pathOrders.map((p,j)=>({p,j,i:p.ids.indexOf(id)})).filter(x=>x.i>=0),fig=describe(t),info=next[0];
 let ds=A.datasets.find(x=>x.dataset.toLowerCase().replaceAll(/[^a-z0-9]/g,'').startsWith(id.replaceAll('-',''))&&t.domain===15);
 let row=(i)=>`<div class="row spread wrap">${routeBtn('paths/'+i.j,i.p.title,'small')}${i.i<i.p.ids.length-1?link(i.p.ids[i.i+1],'Next · '+T[i.p.ids[i.i+1]].term+' →'):routeBtn('practice/path/'+i.j,'Take the assessment','small')}</div>`;
 $main.innerHTML=`<div class="crumb row wrap"><a href="#dictionary">Dictionary</a>${icon('chev',14)}<a href="#dictionary/${t.domain}">${esc(domains[t.domain])}</a>${icon('chev',14)}<span>${tiers[t.tier]}</span></div>
 <div class="row spread wrap article-head"><h1>${esc(t.term)}</h1>${articleControl(t)}</div>
 ${t.aliases.length?`<p class="aliases">${t.aliases.map(esc).join(' · ')}</p>`:''}
 <div class="articlegrid"><article><p class="lede">${esc(t.definition)}</p>
 <div class="mobilefig"></div>${plateText(t)}<h3>How it works</h3><p>${esc(t.detail)}</p>
 <h3>In practice</h3><p>${esc(t.example)}</p>
 ${equationUI(t,e)}
 <h3>Where interpretation can go wrong</h3><p>${esc(t.limit)}</p>
 ${paired?`<div class="distinction"><a href="#compare/${paired[0]}/${paired[1]}">${esc(T[paired[0]].term)} & ${esc(T[paired[1]].term)} ${icon('arrow',16)}</a><p>${esc(paired[2])}</p></div>`:''}
 ${ds?`<details><summary>Dataset access, linkage and evaluation</summary>${fields(ds,Object.keys(ds).slice(1))}</details>`:''}
 <div id="knowledgecheck"></div>
 <h3>Read the evidence</h3>${badges(t)}<p class="quiet">Labels describe the concept and designs of linked sources. They do not grade clinical readiness.</p>
 ${t.refs.map(k=>rowPaper(P[k])).join('')}${supp.map(x=>`<p><a href="${esc(x.url)}" target="_blank" rel="noopener">${esc(x.title)} ${icon('external',16)}</a><br>${esc(x.why)}</p>`).join('')}
 <p class="surveyref"><a href="${surveyPDF}#page=${pages[t.section-1]}" target="_blank" rel="noopener">Survey §${t.section} · ${esc(A.sections[t.section-1])} ${icon('external',16)}</a></p>
 <h3>Continue learning</h3><div class="row wrap chips">${rd.map(x=>link(x)).join('')}</div>${next.map(row).join('')}
 <div class="row wrap" style="margin-top:1.3rem">${btn('done',state.done.includes(id)?icon('check')+' Completed':'Mark as read','solid')}${labLink(id)}${routeBtn('practice/flash/'+id,'Review flashcard','small')}</div>
 <details class="notes"><summary>Private notes on this device</summary><textarea aria-label="Personal notes" placeholder="Write an observation or a question…">${esc(state.notes[id])}</textarea><p class="quiet">${persist?'Saved locally in this browser.':'Storage unavailable. Export notes from My library before closing.'}</p></details></article>
 <aside class="article-side"><figure class="termfig"><div class="figcap row spread"><strong>Interactive 3D view</strong>${mini('enlarge','Enlarge figure','expand')}</div>
 <div id="art">${sceneHTML(t)}</div><label for="diagramValue" class="adjustment">${esc(fig.knob)}</label><input id="diagramValue" aria-label="${esc(fig.knob)}" value="50" type="range" min="0" max="100">
 <figcaption>${esc(fig.caption)}</figcaption><div class="row wrap">${btn('svg','SVG','small')}${btn('png','PNG','small')}${labLink(id)}</div>
 </figure><div class="context"><h3>Connections</h3><div class="row wrap chips">${rd.slice(0,5).map(x=>link(x)).join('')}</div>${t.domain<6?routeBtn('anatomy','Open anatomy viewer '+icon('arrow'),'small'):''}</div></aside></div>`;
 let figel=$('.termfig'),move=()=>{(matchMedia('(max-width: 800px)').matches||state.mode==='Reading'?$('.mobilefig'):$('.article-side')).prepend(figel)};move();window.addEventListener('resize',move);dispose=()=>window.removeEventListener('resize',move);
 const scene=attachScene($('.scene',figel),t);$('#diagramValue').oninput=e=>{scene.sync(+e.target.value)};
 action.enlarge=()=>{let u=+$('#diagramValue').value;openBox(t.term,sceneHTML(t,u)+'<p>'+esc(fig.caption)+'</p>',true);let bigger=attachScene($('.scene',dia),t,u);bigger.camera({...scene.view});const opacity=$('.see-through input',figel).value;
 $('.see-through input',dia).value=opacity;bigger.opacity(+opacity/100);dia.addEventListener('close',bigger.dispose,{once:true})};
 action.svg=()=>diagramExport(scene.cv,id,true);action.png=()=>diagramExport(scene.cv,id);
  action.save=b=>{let a=state.marks,i=a.indexOf(id);if(i<0)a.push(id);else a.splice(i,1);save();b.innerHTML=icon('mark',16)+(i<0?'Saved':'Save');notice(i<0?'Added to My library':'Bookmark removed')};
 action.done=b=>{let a=state.done,i=a.indexOf(id);if(i<0)a.push(id);else a.splice(i,1);save();b.innerHTML=i<0?icon('check')+' Completed':'Mark as read'};
 $('.notes textarea').oninput=b=>{state.notes[id]=b.target.value;save()};
 bibAction();wireEquation(e);oneQuiz($('#knowledgecheck'),quizFor(t),'Check your understanding')
}
function compare(a='adc',b='diffusivity'){
 if(!T[a]||!T[b]){compare();return}
 let pair=comparePairs.find(x=>x.includes(a)&&x.includes(b)&&a!==b);
 let c=T[a],d=T[b];
 $main.innerHTML=pageHead('Compare terms','Choose a curated distinction or put any two concepts side by side.')+
 `<div class="compareselect"><label class="formlabel">Curated comparisons<select id="pair"><option value="">All ${comparePairs.length} pairings</option>${comparePairs.map(([a,b],i)=>`<option value="${i}" ${pair===comparePairs[i]?'selected':''}>${esc(T[a].term)} / ${esc(T[b].term)}</option>`).join('')}</select></label>
 <div class="two"><label class="formlabel">First concept ${picker('first',a)}</label><label class="formlabel">Second concept ${picker('second',b)}</label></div></div>
 ${pair?`<p class="lede">${esc(pair[2])}</p>`:''}
 <div class="compare-body two">${[c,d].map(t=>`<div><h2>${link(t.id)}</h2><p>${esc(t.definition)}</p><div class="compart"></div><p class="quiet compnote"></p></div>`).join('')}</div>
 <label class="range shared">Explore both illustrations <output>50%</output><input type="range" id="sync" min="0" max="100" value="50"></label><p class="quiet">Linked control positions are relative to each diagram. They are not equal physical quantities.</p>
 ${['detail','math','example','limit'].map((key,i)=>`<div class="comparow"><h3>${['Mechanism','Notation','Example','Limit of interpretation'][i]}</h3><div class="two">${[c,d].map(t=>`<div><strong>${esc(t.term)}</strong><p>${esc(t[key]||'Defined in words for this entry.')}</p></div>`).join('')}</div></div>`).join('')}`;
 $('#pair').onchange=e=>{let x=comparePairs[+e.target.value];if(x)go('compare/'+x[0]+'/'+x[1])};
 $('#first').onchange=$('#second').onchange=()=>go('compare/'+$('#first').value+'/'+$('#second').value);
 const views=[c,d].map((t,i)=>{let g=$$('.compart')[i];g.innerHTML=sceneHTML(t);$$('.compnote')[i].textContent=describe(t).caption;return attachScene($('.scene',g),t)});
 $('#sync').oninput=e=>{let v=+e.target.value;$('.shared output').textContent=v+'%';views.forEach(o=>o.sync(v))};
}
