
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)], esc=v=>String(v??'').replace(/[<>"'&]/g,k=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[k]));
const A=window.ATLAS, terms=A.terms.sort((a,b)=>a.term.localeCompare(b.term,'en')), T=Object.fromEntries(terms.map(t=>[t.id,t])),P=Object.fromEntries(A.papers.map(p=>[p.key,p])),$main=$('#main'),dia=$('#dialog');
const domains=['Neuroanatomy & physiology','Tumor biology','Molecular biology & genomics','MRI & medical imaging','Image analysis & segmentation','Radiomics & radiogenomics','Computational geometry','Mathematical tumor models','Numerical methods','Inverse problems','Probability & uncertainty','Machine learning','Digital twins & assimilation','Treatment planning','Clinical evaluation','Datasets & infrastructure'];
const labNames=['Tumor growth','Anisotropic invasion','MRI observation','Tumor geometry','Mass effect','Identifiability','Bayesian inference','Radiogenomic integration','Spatial heterogeneity','Radiotherapy','Treatment planning','Sequential updating'];
const labIds='fisher-kpp anisotropy segmentation curvature mass-effect-model identifiability bayes-rule molecular-conditioning radiogenomics linear-quadratic target-volume data-assimilation'.split(' ');
const domainLabs=[5,1,8,3,3,9,4,1,2,6,7,7,12,10,11,12];
const surveyRoot='https://github.com/andandandand/braintumorgeometry/blob/7e609be0e4741633c211f950ef556384a743376d/digital-twins-survey/';
const pages=[1,2,3,4,6,9,14,15,16,20,21,22,26,27,29,29], surveyPDF=surveyRoot.replace('github.com','raw.githubusercontent.com').replace('/blob/','/')+'manuscript/main.pdf';
const icons={search:'M20 20l-5-5 M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0',book:'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',mark:'M6 3h12v18l-6-4-6 4z',moon:'M20 15a9 9 0 0 1-11-11 9 9 0 1 0 11 11z',sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0',arrow:'M3 12h17m-6-6 6 6-6 6',chev:'M8 5l7 7-7 7',down:'M5 9l7 7 7-7',close:'M5 5l14 14m0-14L5 19',menu:'M3 6h18M3 12h18M3 18h18',expand:'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',reset:'M4 11a8 8 0 1 1 2 7M4 4v7h7',move:'M3 12h18M12 3v18M6 9l-3 3 3 3m12 0 3-3-3-3M9 6l3-3 3 3M9 18l3 3 3-3',rotate:'M6 7c-8 2-6 9 6 9s14-7 6-9M9 12l4 4-4 4M12 8V3',layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',external:'M9 5H4v15h15v-6m-8-1 9-9m-7 0h7v7',settings:'M3 6h9m5 0h4M3 12h4m5 0h9M3 18h10m5 0h3M12 4h5v4h-5zM7 10h5v4H7zM13 16h5v4h-5z',check:'M4 12l5 5L20 6',upload:'M12 16V3m-5 5 5-5 5 5M3 16v5h18v-5',download:'M12 3v13m-5-5 5 5 5-5M3 16v5h18v-5',plus:'M4 12h16M12 4v16',minus:'M4 12h16',play:'M6 4l13 8L6 20z',pause:'M8 4v16M16 4v16'};
const icon=(name,size=18)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
const logo=`<svg aria-hidden="true" viewBox="0 0 44 44" width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.65">${[0,1,2,3].map(i=>`<path transform="translate(${i*3.65} ${i*3.55}) scale(${1-i*.167})" d="M22 3Q13 1 8 10C3 14 0 21 4 28Q5 40 17 40C23 43 26 37 31 37C40 36 44 25 39 17Q37 6 29 6Q26 3 22 3Z"/>`).join('')}<circle fill="var(--rust)" stroke="none" cx="23" cy="21" r="3.5"/></svg>`;
const mini=(a,label,ico=a)=>`<button class="icon" title="${esc(label)}" aria-label="${esc(label)}" data-action="${a}">${icon(ico,20)}</button>`;
const link=(id,text)=>`<a href="#term/${id}">${esc(text||T[id]?.term||id.replaceAll('-',' '))}</a>`;
const btn=(a,t,c='')=>`<button class="btn ${c}" data-action="${esc(a)}">${t}</button>`;
const routeBtn=(path,t,c='')=>`<a class="btn ${c}" href="#${path}">${t}</a>`;
const go=loc=>{if(location.hash==='#'+loc)render();else location.hash=loc};
const opts=(arr,v)=>arr.map((x,i)=>`<option value="${i}" ${String(i)===String(v)?'selected':''}>${esc(x)}</option>`).join('');
const picker=(id,select)=>`<select aria-label="${esc(id.replaceAll('-',' '))}" id="${id}">${terms.map(t=>`<option value="${t.id}" ${t.id===select?'selected':''}>${esc(t.term)}</option>`).join('')}</select>`;
const storeKey='neuroatlas.en.v1', defaults={theme:'light',mode:'Standard',scale:1,contrast:false,reduced:matchMedia('(prefers-reduced-motion: reduce)').matches,marks:[],history:[],done:[],notes:{},scores:{},review:{},answers:{}};
let state={...defaults},persist=true,dispose=()=>{},action={},labState={},historyIndex=0;
try{state={...state,...JSON.parse(localStorage.getItem(storeKey)||'{}')}}catch{persist=false}
function save(){try{localStorage.setItem(storeKey,JSON.stringify(state))}catch{persist=false}}
let nt;function notice(text){$('#notice').textContent=text;$('#notice').classList.add('visible');clearTimeout(nt);nt=setTimeout(()=>$('#notice').classList.remove('visible'),2800)}
function dl(name,content,type='text/plain'){const a=document.createElement('a');a.href=URL.createObjectURL(content instanceof Blob?content:new Blob([content],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
function withAnatomyCredit(cv){
 const id=cv.closest('.scene')?.dataset.scene;
 if(cv.id!=='brain'&&(!id||sceneType(T[id])!=='anatomy'))return cv;
 const out=document.createElement('canvas'),ctx=out.getContext('2d'),credit=ATLAS.licenses.MNI.split('Permission')[0].trim();
 const lines=['MNI ICBM 152 2009a · Educational view · Any lesion is synthetic',...credit.split('\n')];
 out.width=Math.max(500,cv.width);const size=Math.max(12,Math.floor(out.width/58)),h=size*1.45;
 out.height=cv.height+Math.ceil((lines.length+.7)*h);
 ctx.drawImage(cv,(out.width-cv.width)/2,0);
 ctx.fillStyle='#f6faf9';ctx.fillRect(0,cv.height,out.width,out.height-cv.height);
 ctx.fillStyle='#14364a';ctx.font=size+'px sans-serif';
 lines.forEach((s,i)=>ctx.fillText(s,12,cv.height+(1.05+i)*h,out.width-24));
 return out
}
function canvasSave(cv,name='atlas.png'){withAnatomyCredit(cv).toBlob(b=>b&&dl(name,b))}
function style(){document.documentElement.dataset.theme=state.theme;document.documentElement.style.fontSize=state.scale*100+'%';document.body.className=state.mode.toLowerCase()+(state.reduced?' reduced':'')+(state.contrast?' contrast':'')}
function openBox(title,html,wide=false){
 dia.className=wide?'wide':'';dia.innerHTML=`<div class="row spread"><h2>${esc(title)}</h2>${mini('close','Close dialog')}</div>${html}`;
 if(!dia.open)dia.showModal()
}
const pageHead=(title,desc='',right='')=>`<div class="pagehead"><div><h1>${esc(title)}</h1>${desc?`<p>${esc(desc)}</p>`:''}</div>${right}</div>`;
const allRoutes=[['home','Explore'],['dictionary','Dictionary'],['graph','Graph'],['paths','Learning paths'],['lab','Laboratory'],['anatomy','Anatomy viewer'],['compare','Compare terms'],['framework','Research frameworks'],['references','References'],['notation','Notation & acronyms'],['practice','Practice & flashcards'],['library','My library'],['about','About & credits']];
function header(page){
 let h=page==='term'?'dictionary':page;
 const nav=([i,label])=>`<a class="navlink" href="#${i}" ${i===h?'aria-current="page"':''}>${label}</a>`;
 $('#top').innerHTML=`<div class="topin"><a class="brand" href="#home" aria-label="NeuroAtlas home">${logo}<span>Neuro<span>Atlas</span></span></a><nav aria-label="Primary">${allRoutes.slice(0,5).map(nav).join('')}<button class="navlink" data-action="more">More ${icon('down',15)}</button></nav><div class="row tools">${mini('search','Search the encyclopedia')}${mini('library','Bookmarks and history','mark')}${mini('theme','Switch color theme',state.theme==='dark'?'sun':'moon')}${mini('settings','Reading, teaching and research settings')}${mini('menu','Navigation')}</div></div>`;
 $('#foot').innerHTML=`<div class="row spread wrap"><div class="row">${logo}<span>NeuroAtlas · English edition 1.0</span></div><div class="row wrap"><a href="#about">Sources & licenses</a><a href="#references">Bibliography</a><a href="#framework">Survey frameworks</a><a href="#practice">Practice</a></div></div><p>For research education. Simulated scenarios do not guide patient care.</p>`
}
const norm=v=>String(v).normalize('NFD').replace(/\p{Diacritic}/gu,'').toLowerCase().replace(/[-/\s–_]+/g,' ').trim();
const searchIndex=terms.map(t=>({t,labels:[t.term,...t.aliases,t.id].map(norm),body:norm([t.definition,t.detail,t.math,domains[t.domain]].join(' '))}));
function search(q){
 q=norm(q);if(!q)return terms;
 return searchIndex.map(({t,labels,body})=>[t,labels.includes(q)?5:labels.some(v=>v.startsWith(q))?4:labels.some(v=>v.includes(q))?3:body.includes(q)?2:q.split(' ').every(k=>body.includes(k)||labels.some(l=>l.includes(k)))?1:0]).filter(x=>x[1]).sort((a,b)=>b[1]-a[1]).map(x=>x[0])
}
function searchResults(q){let res=search(q).slice(0,7);return res.length?res.map(t=>`<a class="hit" href="#term/${t.id}"><span>${esc(t.term)}</span><small>${domains[t.domain]}</small>${icon('chev',15)}</a>`).join('')+`<a class="hit" href="#dictionary/all/${encodeURIComponent(q)}">Browse matching terms ${icon('arrow')}</a>`:`<p class="quiet">No match found. Try a shorter word, an acronym or a mathematical symbol.</p>`}
function searchBox(home=false){return `<div class="searchbox"><div class="searchbar">${icon('search',22)}<input type="search" aria-label="Search terms, acronyms and symbols" placeholder="Search terms, acronyms, equations…" autocomplete="off">${home?'<kbd>/</kbd>':''}</div><div class="hits" aria-live="polite"></div></div>`}
function wireSearch(parent){
 let box=$('.searchbox',parent),inp=$('input',box),hits=$('.hits',box);
 function fill(){hits.innerHTML=inp.value?searchResults(inp.value):''}
 inp.oninput=fill;inp.onfocus=fill;inp.onkeydown=e=>{if(e.key==='Escape'){hits.innerHTML='';inp.blur()}if(e.key==='Enter'||e.key==='ArrowDown'){e.preventDefault();let a=$('a',hits);if(a)e.key==='Enter'?a.click():a.focus()}}
 box.onfocusout=e=>{if(!box.contains(e.relatedTarget))setTimeout(()=>{if(!box.contains(document.activeElement))hits.innerHTML=''},180)}
}
