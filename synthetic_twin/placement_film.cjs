// Render saved volumes at fixed scale. Keep output files in a private directory.
// node placement_film.cjs VIEWER.html BUNDLE.gtv PRIVATE_DIRECTORY [--sample|--frames-only] [--arm=M4]
// Use "-" for the bundle to render an embedded trajectory.
const {browserForQA}=require('./placement_check.cjs');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const fs=require('node:fs');
const [html,bundle,out,...options]=process.argv.slice(2);
const sample=options.includes('--sample'),frames=sample||options.includes('--frames-only');
const arm=(options.find(s=>s.startsWith('--arm='))||'--arm=M2').split('=')[1];
const step=Number(process.env.RAY_STEP||1),fps=Number(process.env.FILM_FPS||4);
const ensure=(value,message)=>{if(!value)throw Error(message);};

// Runs entirely in the offline page. The 3D drawing buffers contain only the
// ray cast. UI overlays and viewport pixel ratios never enter the scale bars.
async function renderFrame({day,arm,step}){
  await qa.setDay(day);
  const {days,metricDays}=qa.stats(),last=metricDays.at(-1),metrics=metricDays.map(d=>qa.metrics(d)[arm]);
  const c=document.createElement('canvas');c.width=1920;c.height=1080;
  const g=c.getContext('2d'),white='#edf5ff',muted='#a9bfd5',lineColor='#324356',accent='#74e0cf';
  const text=(s,x,y,px,color=white,weight=500,align='left')=>{
    g.font=weight+' '+px+'px -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif';
    g.textAlign=align;g.fillStyle=color;g.fillText(s,x,y);
  };
  const line=(x,y,u,v,col,width=1)=>{
    g.strokeStyle=col;g.lineWidth=width;g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.stroke();
  };
  const dot=(x,y,r,col)=>{g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=col;g.fill();};
  const fixed=v=>Number(v.toPrecision(4)).toString();
  g.fillStyle='#0a111c';g.fillRect(0,0,c.width,c.height);
  text('PRIVATE RESEARCH COMPOSITE',60,52,21,'#ffd184',650);
  text('Model '+arm,1860,52,23,accent,600,'right');
  text('Simulated glioma evolution',58,120,54,white,650);
  text('Day '+day+' / '+last,1860,115,44,white,600,'right');
  const current=60+1800*day/last;
  line(60,158,1860,158,lineColor,3);line(60,158,current,158,accent,4);dot(current,158,6,accent);
  const views=[
    ['brain','Brain context',null,'',accent,'Anatomy'],
    ['tumor','Viable tumor','viable','mL','#ff6872','P + I'],
    ['edema','Edema index','edema','index·mL','#ffdb5b','E'],
    ['necrosis','Necrotic material','necrotic','mL','#c18aff','N']
  ];
  const spans=[];
  for(const [j,[preset,title,field,unit,color,symbol]] of views.entries()){
    const x=60+j*456,w=432,y=237;
    await qa.setPreset(preset);
    qa.setCamera(.53,.69,preset==='brain'?1.09:1);
    qa.finish();
    const s=qa.stats(),canvas=document.getElementById('volume');
    if(s.day!==day||s.arm!==arm||s.preview||s.pair||s.step!==step||s.width!==s.height)
      throw Error('Unexpected date, model or render settings');
    if(canvas.getContext('webgl2').getError()!==0)throw Error('WebGL rejected a frame');
    dot(x+7,209,6,color);text(title,x+24,218,29,white,620);
    text(symbol,x+w,216,20,muted,550,'right');
    g.drawImage(canvas,x,y,w,w);
    const span=s.spanMm[0];spans.push(span);
    const mm=[50,20,10,5,2,1].find(m=>m/span<=.24)||1,bar=mm*w/span;
    const bx=x+20,by=y+w-22;
    line(bx,by,bx+bar,by,'#0a111c',5);line(bx,by,bx+bar,by,white,2.5);
    for(const xx of [bx,bx+bar])line(xx,by-4,xx,by+4,white,2);
    text(mm+' mm',bx,by-12,17);
    if(!field){
      text('Generated anatomy',x,730,31,white,620);
      text('Fixed lesion placement',x,769,22,muted);
      text('160 × 160 × 160 voxels',x,839,23);
      text('1 mm isotropic grid',x,873,22,muted);
      text(days.length+' saved volumes',x,928,23);
      text('One paired model draw',x,962,22,muted);
      continue;
    }
    const values=metrics.map(m=>m[field]),v=values[metricDays.indexOf(day)],base=values[0];
    text(fixed(v)+' '+unit,x,730,34,color,620);
    const change=v-base;
    text((change>=0?'+':'')+fixed(change)+' '+unit+' from day 0',x,769,21,muted);
    const max=Math.max(...values,1e-12),px=d=>x+5+422*d/last,py=n=>938-117*n/max;
    for(const f of [0,.5,1])line(x+5,py(max*f),x+w-5,py(max*f),lineColor,1);
    for(let i=1;i<values.length;i++)line(px(metricDays[i-1]),py(values[i-1]),px(metricDays[i]),py(values[i]),
        metricDays[i]<=day?color:'#53677b',3);
    dot(px(day),py(v),6,color);
    text('0',x,966,19,muted);text(last+' days',x+w,966,19,muted,500,'right');
  }
  line(60,995,1860,995,lineColor);
  text('Full-grid integrals. Fixed camera and transfer settings across saved dates.',60,1043,21,muted);
  text('Simulation only · No clinical interpretation',1860,1043,21,'#ffd184',550,'right');
  return {image:c.toDataURL('image/png').split(',')[1],spans};
}

async function makeFilm(){
  ensure(html&&bundle&&out,'Usage: placement_film.cjs VIEWER.html BUNDLE.gtv PRIVATE_DIRECTORY');
  ensure(['M2','M4'].includes(arm)&&[.25,.5,1,2].includes(step)&&fps>0&&fps<=24,'Invalid arm, step or frame rate');
  process.umask(0o077);
  fs.mkdirSync(out,{recursive:true,mode:0o700});
  const browser=await browserForQA();
  let context,encoder,completion;
  try {
    context=await browser.newContext({viewport:{width:1440,height:900},deviceScaleFactor:1});
    await context.setOffline(true);
    const page=await context.newPage();page.setDefaultTimeout(240000);
    let errors=0;
    page.on('pageerror',()=>errors++);page.on('websocket',()=>errors++);
    page.on('request',req=>{if(!req.url().startsWith('file:'))errors++;});
    await page.goto(pathToFileURL(path.resolve(html)).href);
    const embedded=await page.evaluate(async()=>Boolean(await qa.ready));
    if(bundle!=='-'){
      await page.setInputFiles('#bundle',path.resolve(bundle));
      await page.waitForFunction(()=>!document.querySelector('#app').inert||!document.querySelector('#errorBox').hidden);
      ensure(await page.locator('#errorBox').isHidden(),'Trajectory failed to load');
    }else ensure(embedded,'No embedded data found');
    const days=await page.evaluate(async({step,arm})=>{
      if(qa.stats().arm!==arm)await qa.swap();
      qa.resize(480,480);qa.setStep(step);return qa.stats().days;
    },{step,arm});
    const selected=sample?[...new Set([days[0],days[Math.floor(days.length/2)],days.at(-1)])]:days;
    if(!frames) {
      const file=path.join(out,'private-evolution-'+arm+'.mp4');
      ensure(!fs.existsSync(file),'Output movie already exists. Choose a new output directory.');
      encoder=spawn(process.env.FFMPEG||'ffmpeg',['-hide_banner','-loglevel','error','-n','-f','image2pipe',
        '-framerate',String(fps),'-vcodec','png','-i','pipe:0','-an','-vf','fps=24,tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=2',
        '-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',file],
        {stdio:['pipe','ignore','inherit']});
      completion=once(encoder,'close').catch(()=>[-1]);
      encoder.stdin.on('error',()=>errors++);
    }
    let spans;
    for(const day of selected){
      const result=await page.evaluate(renderFrame,{day,arm,step});
      ensure(!errors,'Browser or encoder error while rendering a frame');
      if(!spans)spans=result.spans;
      ensure(result.spans.every((x,i)=>x===spans[i]&&x>0),'Camera scale changed during the trajectory');
      const png=Buffer.from(result.image,'base64');
      if(frames)fs.writeFileSync(path.join(out,'private-'+arm+'-day'+String(day).padStart(3,'0')+'.png'),png,{mode:0o600});
      else if(!encoder.stdin.write(png))await once(encoder.stdin,'drain');
    }
    if(encoder){encoder.stdin.end();const [code]=await completion;ensure(code===0,'Movie encoding failed');}
    console.log('Rendered '+selected.length+' saved dates. Keep these outputs private.');
  }finally{
    if(encoder&&encoder.exitCode===null)encoder.kill();
    if(context)await context.close();
    if(!process.env.CDP_URL)await browser.close();
  }
}
makeFilm().then(()=>{if(process.env.CDP_URL)process.exit(0);}).catch(e=>{console.error(e.message);process.exit(1);});
