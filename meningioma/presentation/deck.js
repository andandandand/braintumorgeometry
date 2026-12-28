(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const surfaceBlue = '#94bcff', orange = '#ff895f', grey = '#a7b9d1';
  const data = window.VOLUME_DATA, results = window.RESULTS;
  const slides = Array.from(document.querySelectorAll('.slides > section'));
  const two = n => String(n).padStart(2,'0');
  const menu = $('index'), next = $('next');
  const defaultChevron = next.innerHTML;
  const showMenu = () => {
    menu.showModal();
    $('contents').querySelector('[aria-current]')?.focus();
  };
  const full = $('full');
  async function toggleScreen(){
    try{
      if(document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    }catch{ full.hidden = true; }
  }
  full.hidden = !document.fullscreenEnabled;
  full.onclick = toggleScreen;
  document.addEventListener('fullscreenchange', () => {
    const active = Boolean(document.fullscreenElement);
    full.setAttribute('aria-label',active ? 'Exit fullscreen':'Enter fullscreen');
    full.title = active ? 'Exit fullscreen (F)' : 'Fullscreen (F)';
    full.querySelector('path').setAttribute('d',active?'M3 9h6V3M21 9h-6V3M9 21v-6H3M15 21v-6h6':'M9 3H3v6M15 3h6v6M3 15v6h6M21 15v6h-6');
  });
  $('open').onclick = showMenu;
  $('close').onclick = () => menu.close();
  menu.onclick = e => {
    if(e.target === menu){
      const r = menu.getBoundingClientRect();
      if(e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) menu.close();
    }
  };
  $('prev').onclick = () => Reveal.prev();
  next.onclick = () => Reveal.isLastSlide() ? Reveal.slide(0) : Reveal.next();
  $('total').textContent = two(slides.length);
  for (const [i, slide] of slides.entries()){
    for(const id of ['contents','rail']){
      const button = document.createElement('button');
      const name = slide.dataset.name;
      if(id==='contents') button.innerHTML = `<span>${two(i+1)}</span>${name}`;
      button.setAttribute('aria-label',`Slide ${i+1}, ${name}`);
      button.title = `${two(i+1)}  ${name}`;
      button.addEventListener('click',()=>{
        if(menu.open) menu.close();
        Reveal.slide(i);
      });
      $(id).appendChild(button);
    }
  }
  function update(){
    const i = Reveal.getIndices().h, end = i === slides.length-1;
    $('number').textContent = two(i+1);
    $('prev').disabled = i===0;
    next.title = end?'Restart presentation':'Next slide';
    next.setAttribute('aria-label',next.title);
    next.innerHTML = end?'<svg viewBox="0 0 24 24"><path d="M4 10a8 8 0 1 1 2 8M4 4v6h6"/></svg>':defaultChevron;
    slides.forEach((s,j) => {
      s.inert = i!==j;
      if(j===i) s.scrollTop=0;
      for(const id of ['contents','rail']){
        const el = $(id).children[j];
        if(i===j) el.setAttribute('aria-current','step');
        else el.removeAttribute('aria-current');
        el.classList.toggle('done',j<i);
      }
    });
    $('announce').textContent = `Slide ${i+1} of ${slides.length}. ${slides[i].dataset.name}`;
    document.title = `${slides[i].dataset.name} — Brain Tumor Geometry`;
  }
  Reveal.on('slidechanged',update);
  Reveal.initialize({
    controls:false,progress:false,hash:true,history:true,center:false,disableLayout:true,
    touch:false,overview:false,transition:matchMedia('(prefers-reduced-motion: reduce)').matches?'none':'fade',
    transitionSpeed:'fast',backgroundTransition:'none',margin:0,help:false,
    keyboardCondition:e=>!menu.open && !(e.key===' ' && e.target.closest?.('button,a')),
    keyboard:{79:showMenu,70:toggleScreen},plugins:[RevealNotes]
  }).then(update);
  // Only horizontal gestures change slides. Small screens retain vertical scrolling.
  let start;
  const main = document.querySelector('main');
  main.addEventListener('touchstart',e=>{
    start = e.touches.length===1 && !e.target.closest('button,a') ? e.touches[0]:null;
  },{passive:true});
  main.addEventListener('touchend',e=>{
    if(!start) return;
    const dx=e.changedTouches[0].clientX-start.clientX, dy=e.changedTouches[0].clientY-start.clientY;
    if(Math.abs(dx)>55 && Math.abs(dx)>1.65*Math.abs(dy)) dx<0?Reveal.next():Reveal.prev();
    start=null;
  },{passive:true});
  function options(name,action){
    const choices = Array.from($(name).querySelectorAll('button'));
    function set(button){
      for(const b of choices) b.setAttribute('aria-pressed',String(b===button));
      action(button.dataset.value);
    }
    for(const b of choices) b.onclick=()=>set(b);
    set(choices.find(b=>b.getAttribute('aria-pressed')==='true'));
  }
  const context = id => $(id).getContext('2d');
  function path(ctx,coords,stroke,width=1,fill=null){
    ctx.beginPath();
    for(const [x,y] of coords) ctx.lineTo(x,y);
    if(fill){ ctx.fillStyle=fill;ctx.fill(); }
    if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
  }
  // Exact level sets of the logistic initial field from simulate.py.
  function surface(level){
    const ctx=context('surface');
    ctx.clearRect(0,0,1200,780);
    const project=(x,y,z)=>[598+24*(x*.88-y*.475),300+6.6*(x*.475+y*.88)+z*23];
    const radius=1-.065*Math.log(level/(1-level));
    for(let i=-16;i<=16;i+=2){
      path(ctx,[project(i,-16,0),project(i,16,0)],'#304766',1.25);
      path(ctx,[project(-16,i,0),project(16,i,0)],'#304766',1.25);
    }
    const corner=[[-16,-16],[16,-16],[16,16],[-16,16],[-16,-16]].map(([x,y])=>project(x,y,0));
    path(ctx,corner,'#6483ab',2,'#18335725');
    const point=(u,t,r=radius)=>project(11*r*Math.cos(t)*Math.cos(u),9*r*Math.sin(t)*Math.cos(u),7*r*Math.sin(u));
    const ring=(u,r)=>Array.from({length:181},(_,i)=>point(u,i*Math.PI/90,r));
    const g=ctx.createRadialGradient(620,367,35,600,370,370);
    g.addColorStop(0,'#366dc1');g.addColorStop(.7,'#102854');g.addColorStop(1,'#060c1c');
    for(let j=40;j>=0;j--){
      const u=Math.PI*j/80;
      path(ctx,ring(u,radius),`rgba(147,196,255,${.33+.36*j/40})`,1.7,g);
    }
    for(let i=0;i<80;i++){
      const t=i*Math.PI/40;
      if(Math.sin(t+.49)<-.05)continue;
      path(ctx,Array.from({length:50},(_,j)=>point(j*Math.PI/98,t)),'#9cc9ff80',1.45);
    }
    path(ctx,ring(0,radius),orange,4,'#fe87543a');
    for(let j=1;j<=6;j++)path(ctx,ring(0,radius*j/7),'#ffb48c59',1.25);
    ctx.font='36px Plex, monospace';ctx.fillStyle=grey;
    const a=project(-13,-12,0);
    path(ctx,[a,[a[0]-75,a[1]-65],[122,a[1]-65]],'#869fbe',2);
    ctx.fillText('Dura',122,a[1]-84);
    const b=point(.83,1.14);
    path(ctx,[b,[b[0]+103,b[1]+114],[1078,b[1]+114]],surfaceBlue,2);
    ctx.fillStyle=surfaceBlue;ctx.textAlign='right';
    ctx.fillText(`${Math.round(level*100)}% surface`,1078,b[1]+164);
    ctx.textAlign='left';
  }
  let level=.5;
  options('levels',v=>{level=Number(v);surface(level);});
  const stops=[[7,14,26],[19,41,83],[40,85,157],[97,158,253],[170,205,255],[234,244,255]];
  const palette=Array.from({length:256},(_,i)=>{
    const x=i/255*5,j=Math.min(4,Math.floor(x));
    return stops[j].map((v,k)=>Math.round(v+(stops[j+1][k]-v)*(x-j)));
  });
  function section(id,field,mode='field'){
    const ctx=context(id),w=ctx.canvas.width,h=ctx.canvas.height;
    const raw=atob(field.data), solver=atob(data.reference.data);
    const tile=document.createElement('canvas');
    tile.width=data.width;tile.height=data.height;
    const c=tile.getContext('2d'),im=c.createImageData(tile.width,tile.height);
    for(let i=0;i<raw.length;i++){
      let color=palette[raw.charCodeAt(i)];
      if(mode==='mask'){
        color=solver.charCodeAt(i)>=128?[148,188,255]:raw.charCodeAt(i)>=128?[255,137,95]:[7,14,26];
      }
      im.data.set([...color,255],i*4);
    }
    c.putImageData(im,0,0);
    ctx.imageSmoothingEnabled=mode!=='mask';
    ctx.imageSmoothingQuality='high';
    // Isotropic pixels, with z=0 at the upper face.
    const span=mode==='mask'?64:72, k=w/span;
    ctx.drawImage(tile,(data.width-span)/2,0,span,h/k,0,0,w,h);
    path(ctx,[[0,1],[w,1]],'#7c9bc8',2);
    if(mode==='width'){
      const x=w/2+k*.5,y0=field.z90*k*2,y1=field.z10*k*2;
      ctx.setLineDash([6,7]);path(ctx,[[x,0],[x,h-12]],'#91a8cb',1.8);ctx.setLineDash([]);
      for(const stroke of ['#070f20',id==='adv'?surfaceBlue:orange]){
        path(ctx,[[x,y0],[x,y1]],stroke,stroke==='#070f20'?10:5);
        for(const y of [y0,y1])path(ctx,[[x-15,y],[x+15,y]],stroke,stroke==='#070f20'?10:5);
      }
      path(ctx,[[w-173,h-52],[w-173+k*10,h-52]],'#d0dfff',4);
      ctx.fillStyle='#d0dfff';ctx.font='29px Plex, monospace';ctx.textAlign='center';ctx.fillText('5 mm',w-173+k*5,h-17);
    }
  }
  let currentYear;
  function showYear(value){
    currentYear=Number(value);
    const a=data.advection[currentYear],d=data.combined[currentYear];
    section('adv',a,'width');section('dif',d,'width');
    $('advWidth').textContent=`${a.widthMm.toFixed(2)} mm`;
    $('difWidth').textContent=`${d.widthMm.toFixed(2)} mm`;
    $('volume').textContent=`Both volumes ≈ ${a.volumeMl.toFixed(3)} mL · Width from 90% to 10%`;
  }
  options('years',showYear);
  document.fonts.ready.then(()=>{surface(level);showYear(currentYear);});
  section('start',data.advection[0]);
  section('end',data.prediction);
  section('mask',data.prediction,'mask');
  const freq=context('operator');
  for(let k=0;k<4;k++){
    const p=(u,v)=>[78+126*k+u*200,v*245+97-u*75-54*Math.exp(-8*(u-.5)**2)*Math.sin(v*Math.PI*2+k)];
    const ink=k===3?orange:surfaceBlue;
    path(freq,[p(0,0),p(1,0),p(1,1),p(0,1),p(0,0)],ink,2,'#0e1e37e8');
    for(let j=0;j<=16;j++){
      path(freq,Array.from({length:41},(_,i)=>p(i/40,j/16)),ink+'bc',1.7);
      path(freq,Array.from({length:41},(_,i)=>p(j/16,i/40)),ink+'7c',1.2);
    }
  }
  $('refWidth').textContent=data.reference.widthMm.toFixed(2)+' mm';
  $('netWidth').textContent=data.prediction.widthMm.toFixed(2)+' mm';
  function profile(mode){
    const x=d=>66+((d-4)/9)*568, y=c=>28+(1-c)*285;
    const parts=[];
    const text=(u,v,s,anchor='middle')=>`<text x="${u}" y="${v}" text-anchor="${anchor}" fill="${grey}" font-family="Plex, monospace" font-size="21">${s}</text>`;
    const line=(u,v,a,b,ink,dash='')=>`<path d="M${u},${v}L${a},${b}" stroke="${ink}" stroke-width="1.5" stroke-dasharray="${dash}"/>`;
    const thresholds=mode==='width'?[.9,.1]:[.5];
    for(const c of [0,.1,.5,.9,1]){
      if(!thresholds.includes(c)&&c!==0&&c!==1)continue;
      parts.push(line(66,y(c),634,y(c),thresholds.includes(c)?'#7691b3':'#2e405b','5 6'));
      parts.push(text(54,y(c)+6,Math.round(c*100)+'%','end'));
    }
    for(let d=4;d<=12;d+=2)parts.push(text(x(d),342,d));
    parts.push(text(350,380,'Depth from the dura (mm)'));
    for(const [field,ink] of [[data.reference,surfaceBlue],[data.prediction,orange]]){
      const pts=field.profile.map((c,i)=>[data.z0Mm+i*data.spacingMm,c]).filter(([z])=>z>4 && z<13);
      parts.push(`<polyline points="${pts.map(([z,c])=>x(z)+','+y(c)).join(' ')}" fill="none" stroke="${ink}" stroke-width="4" stroke-linejoin="round"/>`);
      for(const c of thresholds){
        const i=field.profile.findIndex(v=>v<c),a=field.profile[i-1],b=field.profile[i];
        const z=data.z0Mm+data.spacingMm*(i-1+(c-a)/(b-a));
        parts.push(`<circle cx="${x(z)}" cy="${y(c)}" r="6" fill="${ink}" stroke="#060a12" stroke-width="2"/>`);
      }
    }
    $('chart').innerHTML=parts.join('');
  }
  options('profileMode',profile);

  const names={mse:'MSE only',global:'Global',aligned:'Aligned',split:'Local split',band:'Width control'};
  for(const name of ['global','aligned','split','band']){
    const ctx=context(name);
    const curve=(x,offset=0)=>[x,169-90*Math.cos((x-210)/146)+offset+11*Math.sin(x/54)];
    const arc=off=>Array.from({length:421},(_,i)=>curve(i+40,off));
    path(ctx,[...arc(-17),...arc(17).reverse()],null,0,'#366bb44d');
    if(name==='band'){
      path(ctx,[...arc(-24),...arc(24).reverse()],null,0,'#ff81552a');
      for(const d of [-24,24])path(ctx,arc(d),orange,3);
      path(ctx,arc(0),surfaceBlue,2);
      path(ctx,[curve(235,-24),curve(235,24)],orange,4);
    }else{
      const box=(x,y,n,highlight)=>{
        const ink=highlight?orange:'#7499cf';
        ctx.fillStyle=highlight?'#ff8b5b36':'#18305740';ctx.fillRect(x,y,n,n);
        ctx.strokeStyle=ink;ctx.lineWidth=1.6;ctx.strokeRect(x,y,n,n);
      };
      for(let y=23;y<220;y+=70)for(let x=40;x<459;x+=70){
        const hit=Math.abs(curve(x+35)[1]-y-35)<38;
        if(name==='global'&&x>=250){
          for(let j=0;j<2;j++)for(let k=0;k<2;k++)box(x+j*35,y+k*35,35,false);
        }else if(name==='split'&&hit){
          for(let j=0;j<2;j++)for(let k=0;k<2;k++){
            const cx=x+j*35,cy=y+k*35;
            box(cx,cy,35,Math.abs(curve(cx+17)[1]-cy-17)<17.5);
          }
        }else box(x,y,70,name==='aligned'&&hit);
      }
      path(ctx,arc(0),surfaceBlue,4.5);
      if(name==='global')for(let j=0;j<=20;j++){
        ctx.fillStyle=orange;ctx.beginPath();ctx.arc(...curve(40+21*j),4,0,Math.PI*2);ctx.fill();
      }
    }
  }
  let metric='ray_mae_mm',spacing='0.5';
  const get=(arm,d='all',h='0.5')=>results.find(r=>r.arm===arm&&r.h_mm===h&&r.diffusivity===d);
  function rank(){
    const rows=Object.keys(names).map(a=>get(a,'all',spacing)),base=rows[0][metric];
    const best=rows.reduce((a,b)=>a[metric]<b[metric]?a:b);
    const gain=a=>100*(1-get(a,'all',spacing)[metric]/base);
    $('ranking').innerHTML=`<div class="r-row" role="row"><span role="columnheader">Loss</span><span role="columnheader">Mean absolute width error</span><span role="columnheader">MAE (mm)</span><span role="columnheader">Dice</span></div>`+
      rows.map(row=>`<div class="r-row ${row===best?'best':''}" role="row"><span role="rowheader">${names[row.arm]}</span><span role="cell"><i aria-hidden="true" style="--w:${100*row[metric]/.4}%"></i></span><span role="cell">${row[metric].toFixed(3)}</span><span role="cell">${row.dice.toFixed(4)}</span></div>`).join('');
    $('basis').textContent=metric==='ray_mae_mm'?
      'We measured width error along 128 rays from the center of the dural surface and averaged the absolute errors.':
      'We measured the absolute width error on a single line perpendicular to the dura, near the center.';
    $('verdict').textContent=metric==='ray_mae_mm'?
      `Global reduced radial error by ${gain('global').toFixed(1)}%. The width control reduced it by ${gain('band').toFixed(1)}%.`:
      `The width control reduced centerline error by ${gain('band').toFixed(1)}%. Local split increased it by ${(-gain('split')).toFixed(1)}%.`;
  }
  options('metric',v=>{metric=v;rank();});
  options('spacing',v=>{spacing=v;rank();});
  $('biasrows').innerHTML=['mse','global','band'].map(arm=>{
    const bars=['0.35','0.0'].map(d=>{
      const v=get(arm,d).ray_bias_mm;
      return `<i class="${v>0?'positive':''}" style="--w:${Math.abs(v)*75}%"><b>${v>0?'+':'−'}${Math.abs(v).toFixed(3)}</b></i>`;
    });
    return `<div class="biasline"><span>${names[arm]}</span><div class="bars">${bars.join('')}</div></div>`;
  }).join('');
  options('histories',v=>{
    $('historyValues').innerHTML=`<div><span>Diffusion D<sub>w</sub></span><span>${(.1*v).toFixed(1)} mm²/day</span></div><div><span>Proliferation ρ</span><span>${(.01*v).toFixed(2)} / day</span></div>`;
  });
})();
