
function settings(){
 openBox('Display & tools',`<div class="controls"><label>Mode<select id="mode">${['Standard','Reading','Teaching','Research'].map(v=>`<option ${state.mode===v?'selected':''}>${v}</option>`).join('')}</select></label><p class="quiet">Reading enlarges text and hides secondary navigation. Teaching enlarges visuals and reveals answers on demand. Research opens technical details and laboratory diagnostics.</p><label class="range">Text size<output>${Math.round(state.scale*100)}%</output><input type="range" min="90" max="135" value="${state.scale*100}" step="5" id="scale"></label>${[['contrast','High contrast'],['reduced','Reduce motion']].map(([k,t])=>`<label class="row"><input type="checkbox" id="${k}" ${state[k]?'checked':''}> ${t}</label>`).join('')}<div class="row wrap">${btn('apply','Apply settings','solid')}${btn('print','Print page')}${btn('full','Full screen')}</div></div>`);
 $('#scale').oninput=e=>$('#dialog output').value=e.target.value+'%';
 action.apply=()=>{Object.assign(state,{mode:$('#mode').value,scale:+$('#scale').value/100,contrast:$('#contrast').checked,reduced:$('#reduced').checked});save();dia.close();render()}
}
function menu(more){openBox(more?'More tools':'Navigate',allRoutes.slice(more?5:0).map(([id,t])=>`<a class="hit" href="#${id}">${t}${icon('arrow',15)}</a>`).join('')+btn('settings',icon('settings')+' Display & modes','plain'))}
function find(){openBox('Search the atlas',searchBox());wireSearch(dia);$('input',dia).focus()}
function render(){
 dispose();clearScenes();dispose=()=>{};action={};dia.close();style();
 let [page,...args]=location.hash.slice(1).split('/').map(q=>{try{return decodeURIComponent(q)}catch{return ''}});if(!page||page==='main')page='home';
 header(page);
 let target=({home,anatomy,dictionary:()=>dictionary(...args),term:()=>entry(...args),graph:()=>graph(...args),compare:()=>compare(...args),paths:()=>paths(...args),lab:()=>laboratory(...args),framework:()=>framework(...args),references:()=>references(...args),notation:()=>notation(...args),practice:()=>practice(...args),library:()=>library(),about:()=>about()})[page];
 if(typeof target!=='function')target=home;
 if(page==='home')home();else if(page==='anatomy')anatomy();else target();
 if(state.mode!=='Standard')$main.insertAdjacentHTML('afterbegin',`<div class="modebar row spread"><button data-action="settings">${state.mode} mode ${icon('settings',15)}</button><div class="row">${state.mode==='Teaching'?btn('full','Full screen','small'):''}${btn('standard','Exit mode','small')}</div></div>`);
 document.title=($('h1')?.innerText.replaceAll('\n',' ')||'Explore')+' — '+(page==='home'?'A Visual Encyclopedia of Computational Neuro-Oncology':'NeuroAtlas');
 window.scrollTo(0,0)
}
document.addEventListener('click',e=>{
 let a=e.target.closest('a[href^="#"]');if(a){if(a.classList.contains('skip')){e.preventDefault();$main.focus();return}if(dia.open)dia.close();if(a.hash===location.hash){e.preventDefault();render()}return}
 let b=e.target.closest('[data-action]');if(!b)return;
 const key=b.dataset.action,sys={menu:()=>menu(false),more:()=>menu(true),settings,standard:()=>{state.mode='Standard';save();render()},search:find,theme:()=>{state.theme=state.theme==='dark'?'light':'dark';style();save();header(location.hash.slice(1).split('/')[0]||'home');document.dispatchEvent(new Event('atlastheme'))},library:()=>go('library'),close:()=>dia.close(),print:()=>{dia.close();window.print()},full:()=>{dia.close();if(document.fullscreenElement)document.exitFullscreen();else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>notice('Use your browser’s full-screen command.'));else notice('Use your browser’s full-screen command.')}};
 (action[key]||sys[key])?.(b,e)
});
document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)||e.target.isContentEditable)return;if(e.key==='/'||((e.ctrlKey||e.metaKey)&&e.key==='k')){e.preventDefault();find()}else if(!dia.open&&state.mode==='Teaching'&&['ArrowRight','ArrowLeft'].includes(e.key)&&!e.target.closest('canvas')){let i=terms.findIndex(t=>t.id===location.hash.split('/')[1]);if(i>=0)go('term/'+terms[(i+(e.key==='ArrowRight'?1:-1)+terms.length)%terms.length].id)}});
window.addEventListener('hashchange',()=>{render();$main.focus({preventScroll:true})});render()
