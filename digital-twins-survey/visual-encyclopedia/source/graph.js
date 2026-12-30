/* Perspective projection of two layouts of the same directed relation graph.
   World coordinates are dimensionless. Distance encodes layout, not evidence strength. */
function graph(id='digital-twin'){
  if(!Object.hasOwn(T,id))id='digital-twin';
  const t=T[id],edges=[],seen=new Set();
  function add(a,rel,b){
    const key=[a,rel,b].join('|');
    if(!T[a]||!T[b]||a===b||seen.has(key))return;
    seen.add(key);edges.push({a,b,rel});
  }
  for(const [a,rel,b] of A.guides.cross)add(a,rel,b);
  for(const [a,b] of comparePairs)add(a,'contrast with',b);
  for(const p of pathOrders)p.ids.slice(1).forEach((v,i)=>add(p.ids[i],'leads to',v));
  for(const x of terms)x.related.forEach(v=>add(x.id,'related to',v));
  const local=edges.filter(e=>e.a===id||e.b===id),other=e=>e.a===id?e.b:e.a;
  const rels=[...new Set(local.map(e=>e.rel))];
  const cameraButton=(k,label,glyph)=>`<button type="button" class="icon" data-action="${k}" title="${label}" aria-label="${label}">${glyph}</button>`;
  const controls=[['yawLeft','Rotate left','←'],['yawRight','Rotate right','→'],['tiltUp','Rotate up','↑'],['tiltDown','Rotate down','↓'],['minus','Zoom out',icon('minus')],['plus','Zoom in',icon('plus')],['reset','Reset graph',icon('reset')]];
  $main.innerHTML=pageHead('Knowledge graph','Follow a connection or explore the full network. Each node represents one entry. Select a neighbor to make it the focus.',routeBtn('term/'+id,'Read entry '+icon('arrow'),'solid'))+
    `<section class="kg" aria-label="Interactive knowledge graph">
      <div class="kg-select">
        <label class="formlabel">Focus term${picker('graph-center',id)}</label>
        <label class="formlabel">Relationship<select id="rel"><option value="">All relationships</option>${rels.map(v=>`<option>${esc(v)}</option>`).join('')}</select></label>
        <button class="btn" data-action="global" aria-pressed="false">Global view</button>
      </div>
      <div class="kg-layout"><div class="kg-stage">
        <div class="kg-topline"><span id="kgCount"></span><span id="kgCamera"></span></div>
        <div id="graphmap" tabindex="0" role="group" aria-label="Rotatable 3D network" aria-describedby="kgHelp"></div>
        <div class="kg-bar">${controls.map(a=>cameraButton(...a)).join('')}<label>Opacity<input aria-label="Connection opacity" id="kgOpacity" type="range" min="5" max="100" step="5" value="65"></label></div>
        <p id="kgHelp" class="quiet">Drag or use arrow keys to rotate. Pinch, scroll or press + and − to zoom. Home resets the view. Depth separates nodes for readability.</p>
      </div>
      <aside class="kg-side"><div class="kg-summary"><div class="kg-domain">${esc(domains[t.domain])}</div><h2>${link(t.id)}</h2><p>${esc(t.definition)}</p></div>
        <div class="kg-outline"><h3>Connections <span id="kgRelated"></span></h3><p class="quiet">Arrows show reading direction. “Leads to” follows the order of a learning path.</p></div>
        <div id="neighborlist" aria-label="Connected terms"></div>
      </aside></div>
    </section>`;
  const map=$('#graphmap'),filter=$('#rel'),list=$('#neighborlist'),globalButton=$('.kg [data-action=global]');
  const maxMin=(x,a,b)=>Math.max(a,Math.min(x,b)), tau=Math.PI*2;
  const num=x=>Math.round(x*10)/10;
  const teal='var(--teal)',rust='var(--rust)',ink='var(--ink)',paper='var(--paper)';
  let wide=false,yaw=0,pitch=0,zoom=1,opacity=.65,focus='',frame=0,destroyed=false;
  let points=[],wire=[],clusters=[],groups=[],listItems=[],adjacent=new Set(),lastPointer=null;
  const pointer=new Map();
  const cloud=(j,n)=>{
    const y=1-2*(j+.5)/n,r=Math.sqrt(1-y*y),a=2.39996323*j+.42;
    return [r*Math.cos(a),y,r*Math.sin(a)];
  };
  // Each background arc is sampled in a world-space plane and then projected through the same camera as the nodes.
  const hoops=[0,.78,-.78].map((tilt,k)=>Array.from({length:73},(_,j)=>{
    const a=tau*j/72,x=.98*Math.cos(a),y=.98*Math.sin(a);
    return k?[x*Math.cos(tilt),y,x*Math.sin(tilt)]:[x,y*.3,y*.954];
  }));
  function configure(){
    groups=local.filter(e=>!filter.value||e.rel===filter.value);
    const ids=[...new Set(groups.map(other))];adjacent=new Set(ids);
    points=[];clusters=[];wire=wide?edges.filter(e=>!filter.value||e.rel===filter.value):groups;
    if(wide){
      // Sixteen world-space clouds. Cube-root radius avoids placing every member on a shell.
      domains.forEach((name,i)=>{
        const center=cloud(i,domains.length).map(x=>.85*x),arr=terms.filter(v=>v.domain===i);
        clusters.push({name,i,xyz:center});
        arr.forEach((v,j)=>{
          const w=cloud(j,arr.length),s=.21*Math.cbrt(((j*17)%arr.length+.5)/arr.length);
          points.push({id:v.id,domain:i,xyz:center.map((x,k)=>x+s*w[k])});
        });
      });
    }else{
      points.push({id,domain:t.domain,xyz:[0,0,0]});
      ids.forEach((v,i)=>{
        const a=tau*i/ids.length-Math.PI/2+.24;
        const r=ids.length>12&&i%2?.62:.87;
        points.push({id:v,domain:T[v].domain,xyz:[r*Math.cos(a),r*Math.sin(a),.44*Math.sin(3*a+.28)+.12*Math.cos(2*a)]});
      });
    }
    const label=wide?'Global view':'Local view';
    map.setAttribute('aria-label',label+' of '+points.length+' terms in 3D. '+t.term+' selected.');
    $('#kgCount').textContent=label+' · '+points.length+' terms';
    $('#kgRelated').textContent=ids.length;
    globalButton.textContent=wide?'Local view':'Global view';globalButton.setAttribute('aria-pressed',String(wide));
    list.innerHTML=ids.map(v=>{
      const relations=groups.filter(e=>other(e)===v).map(e=>(e.a===id?'→ ':'← ')+e.rel);
      return `<a data-peer="${v}" href="#graph/${v}"><small>${esc([...new Set(relations)].join(' · '))}</small><span>${esc(T[v].term)}</span></a>`;
    }).join('')||'<p class="quiet">No connections match the selected relationship.</p>';
    listItems=$$('[data-peer]',list);list.scrollTop=0;focus='';draw();
  }
  function queue(){if(!frame&&!destroyed)frame=requestAnimationFrame(()=>{frame=0;draw()})}
  function highlight(v){
    if(focus===v)return;
    focus=v;
    for(const n of listItems)n.classList.toggle('kg-lit',n.dataset.peer===v);
    queue();
  }
  function draw(){
    if(destroyed)return;
    const w=map.clientWidth,h=map.clientHeight;if(!w||!h)return;
    const cx=w/2,cy=h/2,xs=Math.sin(yaw),xc=Math.cos(yaw),ys=Math.sin(pitch),yc=Math.cos(pitch);
    const unit=Math.min(w*.406,h*.446)*zoom;
    function project([x,y,z]){
      const a=xc*x+xs*z,b=xc*z-xs*x,c=yc*y-ys*b,d=ys*y+yc*b,k=3.55/(3.55-d);
      return {x:num(cx+a*unit*k),y:num(cy+c*unit*k),z:d,k};
    }
    const nodes=points.map(v=>({...v,...project(v.xyz)})).sort((a,b)=>a.z-b.z);
    const positions=new Map(nodes.map(v=>[v.id,v]));
    const out=[`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc((wide?'All domains':'Neighbors')+' around '+t.term)}"><defs>`];
    for(const [name,color] of [['focus',rust],['peer',teal],['far',ink]]){
      out.push(`<radialGradient id="kg-${name}" cx="30%" cy="24%" r="80%"><stop stop-color="${paper}" stop-opacity=".85"/><stop offset=".32" stop-color="${color}" stop-opacity=".65"/><stop offset="1" stop-color="${color}"/></radialGradient>`);
    }
    out.push(`<radialGradient id="kg-haze"><stop stop-color="${teal}" stop-opacity=".016"/><stop offset=".86" stop-color="${teal}" stop-opacity=".037"/><stop offset="1" stop-color="${teal}" stop-opacity=".015"/></radialGradient></defs>
      <circle cx="${cx}" cy="${cy}" r="${unit*1.03}" fill="url(#kg-haze)"/>`);
    for(const ring of hoops){
      const ps=ring.map(project);
      for(const front of [false,true]){
        const ds=ps.slice(1).map((v,j)=>(v.z>=0)===front?'M'+ps[j].x+' '+ps[j].y+'L'+v.x+' '+v.y:'').join('');
        out.push(`<path d="${ds}" fill="none" stroke="${teal}" opacity="${(front?.25:.12)*opacity}" ${front?'':'stroke-dasharray="3 4"'}/>`);
      }
    }
    // Bundle faint distant links in a few paths. Draw connections to the focus separately.
    const stacks=['','','',''],links=[];
    for(const e of wire){
      const a=positions.get(e.a),b=positions.get(e.b);if(!a||!b)continue;
      const emph=focus&&(focus===e.a||focus===e.b),center=e.a===id||e.b===id;
      const d='M'+a.x+' '+a.y+'L'+b.x+' '+b.y;
      if(wide&&!center&&!emph){stacks[maxMin(Math.floor((a.z+b.z+2)),0,3)]+=d;continue}
      const color=wide||e.rel==='contrast with'||emph?rust:teal;
      const alpha=opacity*(emph?1:focus?.34:(.68+.12*(a.z+b.z)));
      links.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="${emph?2.45:wide?1.1:1.55}" opacity="${alpha}"/>`);
      if(!wide){
        const angle=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI;
        links.push(`<path transform="translate(${num(a.x*.43+b.x*.57)} ${num(a.y*.43+b.y*.57)}) rotate(${angle})" d="M-5 -3.4L2 0L-5 3.4" fill="none" stroke="${color}" stroke-width="1.6" opacity="${alpha}"/>`);
      }
    }
    stacks.forEach((d,i)=>{if(d)out.push(`<path d="${d}" fill="none" stroke="${teal}" stroke-width=".76" opacity="${opacity*(.034+.017*i)}"/>`)});
    out.push(...links);
    const domainCenters=clusters.map(v=>({...v,...project(v.xyz)}));
    for(const a of domainCenters)out.push(`<circle cx="${a.x}" cy="${a.y}" r="${num(unit*.235*a.k)}" fill="${teal}" fill-opacity="${.04*a.k}" stroke="${teal}" stroke-opacity=".14" stroke-width=".8"/>`);
    for(const p of nodes){
      const main=p.id===id,active=focus===p.id,near=adjacent.has(p.id);
      const r=num((main?wide?9:15:wide?near?5.2:3.85:8.6)*p.k*(active?1.32:1)*Math.sqrt(zoom));
      const key=main||active?'focus':near||!wide?'peer':'far';
      const alpha=main||active?1:maxMin((.57+.27*opacity)*p.k*(wide&&!near?.85:1),.29,.99);
      out.push(`<a data-v="${p.id}" tabindex="-1" href="#${main?'term':'graph'}/${p.id}" aria-label="${esc(T[p.id].term)}"><title>${esc(T[p.id].term)}</title>`);
      if(main||active)out.push(`<circle cx="${p.x}" cy="${p.y}" r="${r+5}" fill="${rust}" fill-opacity=".09" stroke="${rust}" stroke-opacity=".6"/>`);
      out.push(`<circle cx="${p.x}" cy="${p.y}" r="${r}" fill="url(#kg-${key})" opacity="${alpha}"/><circle cx="${p.x}" cy="${p.y}" r="${Math.max(r,wide?6:15)}" fill="transparent"/></a>`);
      p.r=r;
    }

    // Place screen-space labels after depth sorting so they stay upright as the scene turns.
    const occupied=[],compact=w<530;
    const label=(p,str,href,who,priority=false)=>{
      if(!p||p.x<0||p.x>w||p.y<0||p.y>h)return;
      const fs=compact?11.2:wide?12:13.6;
      const widthLimit=compact?113:wide?140:168;
      const nchar=Math.floor(widthLimit/(fs*.54));
      const rows=[''];for(let word of str.split(' ')){
        if(rows.at(-1)&&rows.at(-1).length+word.length+1>nchar)rows.push('');
        rows[rows.length-1]+=(rows.at(-1)?' ':'')+word;
      }
      const longest=Math.max(...rows.map(s=>s.length));
      const size=Math.max(9,Math.min(fs,(w-20)/(.62*longest))),lw=Math.min(w-8,longest*size*.57+10),lh=rows.length*(size+2.6)+6;
      const gap=(p.r||4)+5;
      const opts=[[0,1],[0,-1],[p.x>=cx?1:-1,0],[p.x>=cx?-1:1,0],[1,1],[-1,-1],[1,-1],[-1,1]];
      let x,y,bounds;
      for(const [dx,dy] of opts){
        x=maxMin(p.x+dx*(lw/2+gap),lw/2+3,w-lw/2-3);
        y=maxMin(p.y+dy*(lh/2+gap),lh/2+2,h-lh/2-2);
        const box=[x-lw/2,y-lh/2,x+lw/2,y+lh/2];
        if(occupied.some(b=>box[0]<b[2]&&box[2]>b[0]&&box[1]<b[3]&&box[3]>b[1]))continue;
        if(!wide&&nodes.some(n=>n.x>box[0]-n.r&&n.x<box[2]+n.r&&n.y>box[1]-n.r&&n.y<box[3]+n.r))continue;
        bounds=box;break;
      }
      if(!bounds&&!priority)return;
      occupied.push(bounds||[x-lw/2,y-lh/2,x+lw/2,y+lh/2]);
      const focused=who&&[id,focus].includes(who),color=focused?rust:ink;
      out.push(`<a href="#${href}" tabindex="-1" ${who?'data-v="'+who+'"':''}><text text-anchor="middle" fill="${color}" font-family="Inter,Arial,sans-serif" font-size="${size}" font-weight="${focused?700:550}" stroke="${paper}" stroke-width="4" stroke-linejoin="round" paint-order="stroke">`);
      rows.forEach((s,i)=>out.push(`<tspan x="${num(x)}" y="${num(y+size*.35+(i-(rows.length-1)/2)*(size+2.6))}">${esc(s)}</tspan>`));
      out.push('</text></a>');
    };
    if(focus&&focus!==id)label(positions.get(focus),T[focus].term,'graph/'+focus,focus,true);
    label(positions.get(id),t.term,'term/'+id,id,true);
    if(wide){
      for(const a of domainCenters.sort((a,b)=>b.z-a.z)){
        label({...a,r:num(unit*.17*a.k)},a.name,'dictionary/'+a.i,'');
      }
    }else{
      for(const a of nodes.toReversed()){
        if(a.id!==id&&a.id!==focus)label(a,T[a.id].term,'graph/'+a.id,a.id);
      }
    }
    out.push('</svg>');
    map.innerHTML=out.join('');
    $('#kgCamera').textContent=Math.round(zoom*100)+'%  ·  '+Math.round(yaw*360/tau)%360+'° / '+Math.round(pitch*360/tau)%360+'°';
  }
  function orbit(dx,dy){yaw+=dx;pitch+=dy;queue()}
  function magnify(ratio){zoom=maxMin(zoom*ratio,.45,3.8);queue()}
  function reset(){
    yaw=pitch=0;zoom=1;opacity=.65;$('#kgOpacity').value=65;
    highlight('');queue();
  }
  const ops={
    yawLeft:()=>orbit(-.22,0),yawRight:()=>orbit(.22,0),tiltUp:()=>orbit(0,-.22),tiltDown:()=>orbit(0,.22),
    plus:()=>magnify(1.2),minus:()=>magnify(1/1.2),reset,
    global:()=>{wide=!wide;reset();configure()}
  };
  Object.assign(action,ops);
  $('#graph-center').onchange=e=>go('graph/'+e.target.value);
  filter.onchange=configure;
  $('#kgOpacity').oninput=e=>{opacity=e.target.value/100;queue()};
  const keys={ArrowLeft:'yawLeft',ArrowRight:'yawRight',ArrowUp:'tiltUp',ArrowDown:'tiltDown','+':'plus','=':'plus','-':'minus',Home:'reset','0':'reset'};
  map.onkeydown=e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||!Object.hasOwn(keys,e.key))return;
    e.preventDefault();e.stopPropagation();ops[keys[e.key]]();
  };
  map.addEventListener('wheel',e=>{
    if(!e.deltaY)return;e.preventDefault();
    const dy=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?map.clientHeight:1);
    magnify(Math.exp(-maxMin(dy,-150,150)*.0027));
  },{passive:false});
  const getGesture=()=>{
    const [a,b]=pointer.values();
    return !a?null:b?{x:(a.x+b.x)/2,y:(a.y+b.y)/2,d:Math.hypot(a.x-b.x,a.y-b.y)}:{...a,d:0};
  };
  let dragged=false,start=null;
  map.onpointerdown=e=>{
    if(e.button!==0)return;
    map.focus({preventScroll:true});
    const p={x:e.clientX,y:e.clientY};
    if(!pointer.size){
      start={...p,href:e.target.closest('a')?.getAttribute('href')};dragged=false;
    }else dragged=true;
    pointer.set(e.pointerId,p);lastPointer=getGesture();
    map.setPointerCapture(e.pointerId);map.classList.add('kg-drag');
    e.preventDefault();
  };
  map.onpointermove=e=>{
    if(!pointer.has(e.pointerId)){
      if(!pointer.size&&e.pointerType==='mouse')highlight(e.target.closest('[data-v]')?.dataset.v||'');
      return;
    }
    pointer.set(e.pointerId,{x:e.clientX,y:e.clientY});
    const next=getGesture(),prev=lastPointer;
    if(!dragged&&Math.hypot(next.x-start.x,next.y-start.y)<4)return;
    dragged=true;lastPointer=next;highlight('');
    const factor=3.3/Math.min(map.clientWidth,map.clientHeight);
    orbit((next.x-prev.x)*factor,(next.y-prev.y)*factor);
    if(next.d>1&&prev.d>1)magnify(next.d/prev.d);
  };
  const end=e=>{
    if(!pointer.delete(e.pointerId))return;
    lastPointer=getGesture();
    if(pointer.size)return;
    map.classList.remove('kg-drag');
    if(e.type==='pointerup'&&!dragged&&start?.href?.startsWith('#'))go(start.href.slice(1));
    start=null;
  };
  map.onpointerup=map.onpointercancel=map.onlostpointercapture=end;
  // Pointer activation is handled above, while keyboard and assistive activation keep native links.
  map.addEventListener('click',e=>{if(e.detail){e.preventDefault();e.stopPropagation()}},true);
  map.onpointerleave=()=>{if(!pointer.size)highlight('')};
  list.onpointerover=list.onfocusin=e=>highlight(e.target.closest('[data-peer]')?.dataset.peer||'');
  list.onpointerleave=list.onfocusout=()=>highlight('');
  const ro=new ResizeObserver(queue);ro.observe(map);
  dispose=()=>{destroyed=true;ro.disconnect();cancelAnimationFrame(frame);pointer.clear()};
  configure();
}
