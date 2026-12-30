
const hash=s=>[...String(s)].reduce((a,c)=>(a*31+c.codePointAt(0))>>>0,71);
const shuffle=a=>{a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
function quizFor(t){
 if(t.question)return {question:t.question,wrong:t.wrong,answer:t.answer,why:t.why,id:t.id};
 let pool=terms.filter(x=>x.domain===t.domain&&x.id!==t.id&&!t.related.includes(x.id));
 let offset=hash(t.id)%pool.length;
 return {question:'Which definition matches '+t.term+'?',answer:t.definition,wrong:pool[offset].definition,extra:pool[(offset+1)%pool.length].definition,why:t.example,id:t.id}
}
const quizzes={terms:terms.map(quizFor),math:eqs.map(e=>({...e,question:e.exercise})),visual:A['visual-questions'],lab:A.teaching};
function oneQuiz(root,item,title,next){
 let choices=shuffle([item.answer,item.wrong,item.extra].filter(Boolean)),t=T[item.id];
 root.innerHTML=`<div class="qbox"><p class="qtitle">${esc(title)}</p>${item.visual?sceneHTML(t,item.position,true):''}${item.latex?`<div class="math">${item.markup}</div>`:''}<h3>${esc(item.question)}</h3><div class="choices">${choices.map((s,i)=>`<button data-choice="${i}"><strong>${'ABC'[i]}</strong> ${esc(s)}</button>`).join('')}</div><div class="feedback" aria-live="polite"></div></div>`;
 if(item.visual){for(const v of [...atlasViews])if(!v.cv.isConnected)v.dispose();attachScene($('.scene',root),t,item.position)}
 $('.choices',root).onclick=ev=>{
 const a=ev.target.closest('[data-choice]');if(!a||a.disabled)return;
 let correct=choices[+a.dataset.choice]===item.answer;
 $$('[data-choice]',root).forEach(b=>{b.disabled=true;if(choices[+b.dataset.choice]===item.answer)b.classList.add('right');else if(a===b)b.classList.add('wrong')});
 let key=hash(item.question);state.answers[key]={id:item.id,correct};save();
 $('.feedback',root).innerHTML=`<p><b>${correct?'Correct.':'Review the highlighted answer.'}</b> ${esc(item.why)}</p><div class="row wrap">${link(item.id,'Review '+t.term)}${item.lab?routeBtn('lab/'+item.lab,'Open lab','small'):''}${next?'<button class="btn small solid advance">Continue '+icon('arrow',15)+'</button>':''}</div>`;
 if(next)$('.advance',root).onclick=()=>next(correct)
 }
}
function paths(num){
 if(num===undefined||!pathOrders[num]){
 $main.innerHTML=pageHead('Learning paths','Follow a question across disciplines. Each path includes a numerical experiment and a self-assessment.',routeBtn('practice','Open practice '+icon('arrow')))+`<div class="pathlist">${pathOrders.map((p,j)=>{
 let cnt=p.ids.filter(i=>state.done.includes(i)).length;return `<a class="pathrow" href="#paths/${j}"><span class="pathnum">${String(j+1).padStart(2,'0')}</span><div><h2>${esc(p.title)}</h2><p>${esc(p.goal)}</p></div><div class="qprogress"><span>${cnt} of ${p.ids.length} read · ≈ ${p.ids.length*3+8} min</span><progress max="${p.ids.length}" value="${cnt}"></progress></div>${icon('arrow',22)}</a>`}).join('')}</div>`;return}
 const p=pathOrders[num];
 let requirements=['No prior oncology training','No programming required','Basic MRI terminology','Derivatives and elementary algebra','Cell biology and basic genetics','Model parameters and probability','Introductory oncology','Prediction and basic statistics'];
 $main.innerHTML=`<div class="crumb"><a href="#paths">All learning paths</a> / ${+num+1} of 8</div>`+pageHead(p.title,p.goal,routeBtn('term/'+(p.ids.find(i=>!state.done.includes(i))||p.ids[0]),'Continue reading '+icon('arrow'),'solid'))+
 `<p class="quiet">${requirements[num]} · About ${p.ids.length*3+8} minutes at three minutes per entry plus the experiment</p>
 <div class="pathlist">${p.ids.map((id,j)=>`<div class="step"><input type="checkbox" aria-label="Mark ${esc(T[id].term)} as read" data-done="${id}" ${state.done.includes(id)?'checked':''}><div>${link(id,j+1+'. '+T[id].term)}<p>${esc(T[id].definition)}</p></div></div>`).join('')}</div><div class="row wrap">${routeBtn('lab/'+p.lab,'Experiment · '+labNames[p.lab-1])}${routeBtn('practice/path/'+num,'Take the assessment '+icon('arrow'),'solid')} ${state.scores[num]?'Last score '+esc(state.scores[num]):''}</div>`;
 $$('[data-done]').forEach(x=>x.onchange=()=>{let id=x.dataset.done;state.done=state.done.filter(t=>t!==id);if(x.checked)state.done.push(id);save()})
}
function practice(mode='menu',arg){
 if(mode==='menu'){
 const modes=[['terms','Concepts',terms.length,'Distinguish mechanisms, measurements and model assumptions.'],['visual','Read a figure',quizzes.visual.length,'Interpret the features of a diagram or MRI slice.'],['math','Work an equation',quizzes.math.length,'Use the displayed formula with a new set of values.'],['lab','Predict the result',quizzes.lab.length,'Make a prediction before opening a simulation.'],['flash','Flashcards',terms.length,'Recall the definition and schedule the next review.']];
 let results=Object.values(state.answers);$main.innerHTML=pageHead('Practice & flashcards','Choose a ten-question session or work through a deck. Progress stays in this browser.',routeBtn('paths','Path assessments '+icon('arrow')))+`<p>${results.filter(x=>x.correct).length} correct on the latest attempt across ${results.length} attempted questions.</p><div class="pathlist">${modes.map(([id,n,count,q])=>`<a class="pathrow" href="#practice/${id}"><span>${icon(id==='flash'?'book':'play',24)}</span><div><h2>${n}</h2><p>${q}</p></div><small>${count} ${id==='flash'?'cards':'questions'}</small>${icon('arrow',22)}</a>`).join('')}</div>`;return}
 $main.innerHTML='<div class="crumb"><a href="#practice">Practice & flashcards</a></div><div class="practice"><div id="session"></div><div id="question"></div></div>';
 let head=$('#session'),root=$('#question'),idx=0,score=0,errors=[];
 if(mode==='flash'){
 let deck=terms.filter(t=>!state.review[t.id]||state.review[t.id].due<=Date.now()),all=shuffle(deck);
 if(arg&&T[arg])all=[T[arg],...all.filter(t=>t.id!==arg)];
 function flip(){
 const t=all[idx];if(!t){root.innerHTML=`<h2>Review queue complete</h2><p>You reviewed ${idx} cards. Your scheduled cards return when their review dates arrive.</p>${btn('again','Practice all cards')}`;action.again=()=>{all=shuffle(terms);idx=0;flip()};return}
 head.innerHTML=`<p class="quiet">${idx+1} of ${all.length} · ${domains[t.domain]}</p>`;
 root.innerHTML=`<div class="flash"><h1>${esc(t.term)}</h1><p>What does this term mean, and what could it be confused with?</p>${btn('reveal','Reveal definition','solid')}<div id="back" hidden><p class="lede">${esc(t.definition)}</p><p>${esc(t.limit)}</p>${link(t.id,'Read entry')}<p>Schedule this card again</p><div class="row wrap">${[1,3,7,21].map(d=>btn('due'+d,d===1?'Tomorrow':d+' days')).join('')}</div></div></div>`;
 action.reveal=b=>{b.hidden=true;$('#back').hidden=false};
 for(let d of [1,3,7,21])action['due'+d]=()=>{state.review[t.id]={due:Date.now()+d*86400000,interval:d};idx++;save();flip()}
 }flip();return
 }
 let path=mode==='path'?pathOrders[arg]:null,qs=path?path.ids.map(i=>quizFor(T[i])):shuffle(quizzes[mode]||quizzes.terms).slice(0,10);
 function turn(){
 head.innerHTML=`<h2>${esc(path?.title||({terms:'Concepts',visual:'Read a figure',math:'Work an equation',lab:'Predict the result'}[mode]||'Practice'))}</h2><p class="quiet">${idx} of ${qs.length} completed · ${score} correct</p><progress value="${idx}" max="${qs.length}"></progress>`;
 if(idx>=qs.length){if(path)state.scores[arg]=score+'/'+qs.length;save();root.innerHTML=`<h2>Session complete</h2><p>${score} of ${qs.length} correct.</p>${errors.length?`<p>Revisit these concepts</p><div class="chips row wrap">${[...new Set(errors)].map(i=>link(i)).join('')}</div>`:''}<div class="row wrap">${btn('restart','New session','solid')}${routeBtn(path?'paths/'+arg:'practice',path?'Return to path':'All practice')}</div>`;action.restart=render;return}
 oneQuiz(root,qs[idx],'Question '+(idx+1),ok=>{if(ok)score++;else errors.push(qs[idx].id);idx++;turn();window.scrollTo(0,0)})
 }turn()
}
function laboratory(number){
 if(!number||!labNames[number-1]){
 $main.innerHTML=pageHead('Interactive laboratory','Twelve experiments with synthetic data. Explore assumptions or replay the paper’s archived numerical outputs.',routeBtn('practice/lab','Predict before simulating '+icon('arrow')))+
 `<div class="lablist">${labNames.map((name,i)=>`<a href="#lab/${i+1}"><strong class="labnum">${String(i+1).padStart(2,'0')}</strong><div><small>Experiment${[0,2,7].includes(i)?' · Paper results included':''}</small><h2>${name}</h2><p>${['Can identical images lead to different futures?','Which direction favors cell movement?','What does changing a contour do to the forecast?','How does shape change surface area?','Where does a displacement move tissue?','Can one observation identify two rates?','How much should a measurement change a prior?','When does a molecular measurement mislead?','What changes when the biopsy moves?','How does fraction size change modeled survival?','What does a fixed target volume leave uncovered?','Can the next scan correct the forecast?'][i]}</p></div></a>`).join('')}</div>`;return
 }
 const n=+number;
 $main.innerHTML=`<div class="crumb row wrap spread"><a href="#lab">All experiments</a><select aria-label="Choose another laboratory" id="labpick">${opts(labNames.map((x,i)=>(i+1)+' · '+x),n-1)}</select></div>
 <h1>${labNames[n-1]}</h1><details id="pred"><summary>Predict before simulating · three questions</summary><div id="predictions"></div></details><div id="labhost"></div>
 <div class="row wrap chips">${terms.filter(t=>labFor(t.id)===n&&t.tier===1).slice(0,8).map(t=>link(t.id)).join('')}</div>
 <div class="row spread wrap">${routeBtn('lab/'+(n===1?12:n-1),'Previous lab')}${routeBtn('lab/'+(n%12+1),'Next lab '+icon('arrow'),'solid')}</div>`;
 $('#labpick').onchange=e=>go('lab/'+(+e.target.value+1));
 quizzes.lab.filter(t=>t.lab===n).forEach((item,i)=>{let root=document.createElement('div');$('#predictions').append(root);oneQuiz(root,item,'Prediction '+(i+1))});
 dispose=window.AtlasLab.mount($('#labhost'),n,{research:state.mode==='Research',teaching:state.mode==='Teaching',state:labState[n],onStateChange:s=>labState[n]=s,onTerm:id=>go('term/'+id)})
}
function library(){
 let item=(id,desc='')=>T[id]?`<div class="saved">${link(id)}${desc?`<p>${esc(desc)}</p>`:''}</div>`:'';
 $main.innerHTML=pageHead('My library',persist?'Bookmarks, recent entries, assessments and notes stay in this browser. Export a copy to move them to another device.':'Browser storage is disabled. Download your progress before closing the page.')+
 `<div class="row wrap">${btn('backup',icon('download')+' Export progress')}${btn('restore',icon('upload')+' Import progress')}<input type="file" id="upload" accept=".json" hidden>${routeBtn('practice','Practice & flashcards')}</div><p id="upload-status" role="status"></p>
 <div class="two section library"><div><h2>Saved entries</h2>${state.marks.map(i=>item(i)).join('')||'<p>Select Save in an entry to keep it here.</p>'}
 <h2>Personal notes</h2>${Object.entries(state.notes).filter(([id,d])=>d).map(([id,d])=>item(id,d)).join('')||'<p>Open any entry to write a private note.</p>'}</div>
 <div><h2>Recently viewed</h2>${state.history.map(i=>item(i)).join('')||'<p>Terms you open will appear here.</p>'}</div></div>`;
 action.backup=()=>dl('neuroatlas-progress.json',JSON.stringify({version:1,state},null,2),'application/json');
 action.restore=()=>$('#upload').click();
 $('#upload').onchange=async e=>{try{
 let file=e.target.files[0];if(!file||file.size>5000000)throw Error();
 let packet=JSON.parse(await file.text()),s=packet.state;if(packet.version!==1||!s)throw Error();
 const next={...state};
 for(let k of ['marks','done','history']){if(!Array.isArray(s[k])||!s[k].every(v=>typeof v==='string'&&Object.hasOwn(T,v)))throw Error();next[k]=[...new Set([...s[k],...state[k]])]}
 for(let [k,v] of Object.entries(s.notes||{})){if(!Object.hasOwn(T,k)||typeof v!=='string')throw Error();next.notes={...next.notes,[k]:state.notes[k]&&state.notes[k]!==v?state.notes[k]+'\n'+v:v}}
 for(let [k,v] of Object.entries(s.review||{})){if(!Object.hasOwn(T,k)||!Number.isFinite(v.due)||!Number.isInteger(v.interval))throw Error();next.review={...next.review,[k]:v}}
 for(let [k,v] of Object.entries(s.scores||{})){if(!/^[0-7]$/.test(k)||!/^\d+\/\d+$/.test(v))throw Error();next.scores={...next.scores,[k]:v}}
 for(let [k,v] of Object.entries(s.answers||{})){if(!/^\d+$/.test(k)||!Object.hasOwn(T,v.id)||typeof v.correct!=='boolean')throw Error();next.answers={...next.answers,[k]:v}}
 state=next;save();render();notice('Progress merged with this library.')
 }catch{$('#upload-status').textContent='Could not read the file. Choose an exported NeuroAtlas progress file.'}}
}
