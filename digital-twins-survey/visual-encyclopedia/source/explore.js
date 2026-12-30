
const scales={capability:{L1:'Individual anatomy',L2:'Personalized simulation',L3:'Sequential updating',L4:'Forecast tested on an unseen observation',L5:'Clinically evaluated policy using individual alternatives'},
 molecular:{M0:'Annotation after fitting',M1:'Stratification',M2:'Parameter conditioning',M3:'Regional modeling',M4:'Molecular evolution'},
 design_code:{E0:'Theory',E1:'Numerical simulation',E2:'Preclinical evaluation',E3:'Retrospective human analysis',E4:'External or temporal testing',E5:'Prospective observation',E6:'Intervention'}};
const scaleName={capability:'Capability',molecular:'Molecular role',design_code:'Evaluation design'};
const codeFor=(p,field)=>field==='capability'&&p[field]!=='NA'?'L'+p[field]:p[field];
function referenceTable(parent){
 parent.innerHTML=`<div class="filters"><input id="papersearch" type="search" aria-label="Search studies" placeholder="Find an author, DOI, study or outcome…"><select aria-label="Survey role" id="role"><option value="">All roles</option>${['core','enabling','contextual'].map(r=>`<option value="${r}">${r[0].toUpperCase()+r.slice(1)}</option>`).join('')}</select>
 <select aria-label="Order studies by" id="sort"><option value="recent">Newest first</option><option value="author">First author</option><option value="early">Oldest first</option></select>${btn('resetfilters','Reset')}</div>
 <div class="three filters">${Object.keys(scales).map(f=>`<label class="formlabel">${scaleName[f]}<select id="${f}"><option value="">All</option>${Object.entries(scales[f]).map(([code,text])=>`<option value="${code}">${code} · ${text}</option>`).join('')}<option value="NA">Unassigned</option></select></label>`).join('')}</div>
 <div class="row spread wrap"><div id="found" role="status"></div><div class="row wrap">${btn('exportbib','Save BibTeX','small')}${btn('exportcsv','Save CSV','small')}</div></div><div id="refs"></div>`;
 let list;function filter(){
 let q=norm($('#papersearch').value),sort=$('#sort').value;
 list=A.papers.filter(p=>(!$('#role').value||$('#role').value===p.role)&&Object.keys(scales).every(k=>!$('#'+k).value||$('#'+k).value===codeFor(p,k))&&(!q||norm(Object.values(p).join(' ')).includes(q))).sort((a,b)=>sort==='author'?a.first_author.localeCompare(b.first_author):(sort==='recent'?1:-1)*(+b.year-a.year)||a.title.localeCompare(b.title));
 $('#found').textContent=list.length+' of '+A.papers.length+' survey sources';$('#refs').innerHTML=list.length?list.map(p=>rowPaper(p)).join(''):'<p class="empty">No selected report has this combination. This does not establish that no such study exists.</p>';
 for(let a of ['exportcsv','exportbib'])$('[data-action='+a+']').disabled=!list.length
 }
 $$('select,input',parent).forEach(i=>i.oninput=filter);
 action.resetfilters=()=>{$$('select',parent).forEach(i=>i.selectedIndex=0);$('#papersearch').value='';filter()};
 action.exportbib=()=>dl('selected-references.bib',list.map(p=>A.bib[p.key]).join('\n\n'),'application/x-bibtex');
 action.exportcsv=()=>{let cols=Object.keys(list[0]);dl('selected-studies.csv',[cols,...list.map(p=>cols.map(c=>p[c]))].map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n'),'text/csv')};
 bibAction();filter()
}
function references(tab='survey'){
 $main.innerHTML=pageHead('Reference explorer','Trace an entry to a study, examine its limitations and export the selected bibliography.')+
 `<div class="row wrap tabs">${[['survey','Survey · 155'],['added','Additional sources · '+A.sources.length],['datasets','Data resources · 12'],['trials','Trial links · 20']].map(([id,t])=>routeBtn('references/'+id,t,id===tab?'active':'')).join('')}</div><div id="collection"></div>`;
 let r=$('#collection');
 if(tab==='added')r.innerHTML='<p class="lede">These resources support background definitions and were added after the survey. They are excluded from the survey counts.</p>'+A.sources.map(p=>`<div class="resource"><h3><a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(p.title)} ${icon('external')}</a></h3><p>${esc(p.why)}</p><div class="chips row wrap">${p.topics.map(x=>link(x)).join('')}</div></div>`).join('');
 else if(tab==='datasets')r.innerHTML=`<p class="lede">Check who has the right observations on both sides of a forecast. Publication counts and archive releases can differ.</p>`+A.datasets.map(d=>`<details class="paper"><summary>${esc(d.dataset)}<small>${esc(d.patients_or_participants)}</small></summary>${fields(d,Object.keys(d).slice(2))}</details>`).join('');
 else if(tab==='trials')r.innerHTML='<p class="lede">Twenty reports link to sixteen registrations. Shared trial identifiers flag possible participant overlap.</p>'+A.trials.map(t=>`<details class="paper"><summary>${esc(t.nct_id)} · ${esc(t.report_title)}</summary>${fields(t,['registry_brief_title','how_used','link_evidence','registration_url','report_url','pubmed_url'])}</details>`).join('');
 else referenceTable(r)
}
function framework(){
 $main.innerHTML=pageHead('Research frameworks','Three independent questions describe a published claim. A fourth framework specifies the benchmark that could test it.')+
 `<div class="three scalegrid">${Object.keys(scales).map((field,i)=>`<section><h3>${['What can the model do?','Where does biology enter?','How was the claim tested?'][i]}</h3>
 ${Object.entries(scales[field]).map(([key,title])=>`<button data-code="${key}" data-field="${field}"><strong>${key}</strong><span>${title}</span><b>${A.papers.filter(p=>codeFor(p,field)===key).length}</b></button>`).join('')}</section>`).join('')}</div>
 <p class="quiet">Counts refer to focal claims in the selected reports. A capability code does not imply all earlier steps were implemented. An intervention can score E6 without evaluating a twin. Unassigned dimensions are omitted from these counts.</p>
 <details class="benchmark"><summary>Six benchmark tasks · B1–B6</summary>${A.tasks.map(t=>`<details><summary>${t.task_id} · ${esc(t.task)}</summary>${fields(t,Object.keys(t).slice(2))}</details>`).join('')}</details>
 <h2 id="filterhead">Explore the evidence</h2><p>Select a code above or combine filters. A small count may reflect how the survey selected and coded studies.</p><div id="collection"></div>`;
 referenceTable($('#collection'));$$('[data-code]').forEach(x=>x.onclick=()=>{let s=$('#'+x.dataset.field);s.value=x.dataset.code;s.dispatchEvent(new Event('input'));$('#filterhead').scrollIntoView()})
}
function notation(tab='equations'){
 let list=[];
 if(tab==='acronyms')list=terms.flatMap(t=>[...new Set([t.term,...t.aliases])].filter(v=>/[A-Z]{2}|[A-Z]\d/.test(v)&&v.length<45).map(v=>({id:t.id,title:v,body:t.term})));
 else if(tab==='symbols')list=eqs.flatMap(e=>e.symbols.map(([s,b])=>({id:e.id,title:s,body:b})));
 else list=eqs.map(e=>({id:e.id,title:e.title,body:e.latex,markup:e.markup}));
 if(tab!=='equations')list.sort((a,b)=>a.title.localeCompare(b.title));
 $main.innerHTML=pageHead('Notation & acronyms','Symbols are scoped to a model. Select a row to inspect the definition, assumptions and linked experiment.',routeBtn('practice/math','Practice equations '+icon('arrow')))+`<div class="tabs row wrap">${[['equations','Equations'],['symbols','Symbols & units'],['acronyms','Acronyms']].map(([v,n])=>routeBtn('notation/'+v,n,v===tab?'active':'')).join('')}</div>
 <label class="formlabel">Filter entries <input type="search" id="symbolquery" placeholder="Term, symbol or abbreviation"></label><div id="notation"></div>`;
 function show(){let q=norm($('#symbolquery').value);$('#notation').innerHTML=list.filter(x=>norm(x.title+' '+x.body+' '+T[x.id].term).includes(q)).map(x=>`<a class="defrow" href="#term/${x.id}"><div><strong>${esc(x.title)}</strong><small>${esc(T[x.id].term)}</small></div><span class="${x.markup?'math':''}">${x.markup||esc(x.body)}</span>${icon('arrow')}</a>`).join('')||'<p class="empty">No matching notation.</p>'}
 $('#symbolquery').oninput=show;show()
}
function about(){
 $main.innerHTML=pageHead('About the encyclopedia','From Images to Digital Twins — A Visual Encyclopedia of Computational Neuro-Oncology')+
 `<article class="prose"><p class="lede">An English-language companion to the 30 December 2026 critical survey. Explore ideas across clinical imaging, radiogenomics, mathematics and treatment planning.</p>
 <h2>Scope and evidence</h2><p>The survey screened 250 ranked records representing 236 distinct works. It combined 57 from that sample with 98 targeted additions. The 155 records describe a selected literature. Counts are not estimates of research prevalence. The additional background resources are listed separately.</p>
 <p>Source links identify studies informing a term or illustrating its context. A study may support only part of an entry. Definitions, teaching examples and questions are editorial interpretations. Read the original report before citing a finding. This resource was built with OpenAI Codex. Independent clinical review remains pending.</p>
 <p><a href="${surveyPDF}" target="_blank" rel="noopener">Survey PDF ${icon('external',16)}</a> · <a href="${surveyRoot}README.md" target="_blank" rel="noopener">Companion repository</a> · <a href="#references/added">Background sources</a></p>
 <h2>Anatomy and simulation</h2><p>The MRI viewer uses the population-averaged <a href="https://www.mcgill.ca/bic/software/tools-data-analysis/anatomical-mri/atlases/icbm152-non-linear-2009" target="_blank" rel="noopener">ICBM 152 nonlinear symmetric 2009a template</a> from the Montreal Neurological Institute, McGill University, as distributed by Nilearn. The reference surfaces are derived from tissue maps. Orange and other diagnostic-looking overlays are synthetic. They do not represent individual patients.</p>
 <p>The template and tissue maps are described in <a href="https://doi.org/10.1016/j.neuroimage.2010.07.033" target="_blank" rel="noopener">Fonov et al. (2011)</a> and <a href="https://doi.org/10.1016/S1053-8119(09)70884-5" target="_blank" rel="noopener">Fonov et al. (2009)</a>.</p>
 <p>Experiments are educational. Archived runs use the survey CSV outputs. Browser models use simplified equations and synthetic geometries. No output is a clinical recommendation or a basis for a treatment decision.</p>
 <h2>Using the offline edition</h2><p>Drag a figure to rotate it. Scroll or pinch to zoom. With the figure focused, use the arrow keys to rotate, + and − to zoom and Home to reset. The anatomy viewer also supports Shift-drag to pan and a separate opacity slider for each tissue. Press / to search. Use the display controls to change theme, text size, contrast and presentation mode. In Teaching mode, left and right arrows navigate the dictionary. Search, illustrations, experiments, note taking and study summaries work locally. Only external sources require an internet connection.</p>
 <p>Browser storage for a local file depends on the browser and location. Export your progress before moving the file or clearing storage. Keep personal medical information out of notes and exported files.</p><h2>Credits and licenses</h2>
 ${Object.entries(A.licenses).map(([k,v])=>`<details ${k==='MNI'?'open':''}><summary>${esc(k)}</summary><pre>${esc(v)}</pre></details>`).join('')}</article>`
}
