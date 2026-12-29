// Three ray-cast views of each of the 57 real saved simulation states.
// node synthetic_twin/evolution_film.cjs HTML DAILY_GTV DESTINATION [--sample]
const {chromium}=require('playwright');
const {spawnSync}=require('node:child_process');
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const [html,bundle,out]=process.argv.slice(2);
const sample=process.argv.includes('--sample');
const frames=path.join(out,'frames');
fs.mkdirSync(frames,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true,
   args:process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu']});
 try{
  const page=await browser.newPage({viewport:{width:1512,height:960}});
  const failures=[];page.on('pageerror',e=>failures.push(e.message));
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(path.resolve(html)).href);
  await page.evaluate(()=>qa.ready);
  await page.setInputFiles('#bundle',path.resolve(bundle));
  await page.waitForFunction(()=>qa.stats().days.length===57);
  await page.evaluate(()=>{qa.resize(570,520);qa.setStep(.25)});
  const days=sample?[0,14,56]:Array.from({length:57},(_,i)=>i);
  for(const d of days){
   const url=await page.evaluate(async day=>{
     await qa.setDay(day);
     if(qa.probe().arm!=='M2'||qa.stats().day!==day)throw Error('Incorrect arm or date');
     const c=document.createElement('canvas');c.width=1920;c.height=1080;
     const g=c.getContext('2d');
     const white='#edf4fa',muted='#a9bed1',faint='#35495f',teal='#7de5d1';
     const txt=(s,x,y,px,color=white,weight=500,align='left')=>{
       g.font=weight+' '+px+'px -apple-system, BlinkMacSystemFont, Arial, sans-serif';
       g.fillStyle=color;g.textAlign=align;g.fillText(s,x,y);
     };
     const line=(x,y,X,Y,col,w=1)=>{
       g.strokeStyle=col;g.lineWidth=w;g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke();
     };
     const dot=(x,y,r,col)=>{g.fillStyle=col;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill()};
     g.fillStyle='#0a111c';g.fillRect(0,0,c.width,c.height);
     txt('SYNTHETIC PHANTOM     /     M2 LOCAL CELLULAR AUTOMATON     /     DGX SPARK',64,51,21,teal,650);
     txt('Six-field glioma evolution',60,121,54,white,650);
     txt('Day '+String(day).padStart(2,'0')+' / 56',1856,106,47,white,600,'right');
     line(64,155,1856,155,faint,2);line(64,155,64+1792*day/56,155,teal,4);dot(64+1792*day/56,155,6,teal);
     const layers=[
       ['tumor','Viable tumor','viable','mL','#ff6872','P + I'],
       ['edema','Edema index','edema','index·mL','#f9d459','E'],
       ['necrosis','Necrotic material','necrotic','µL','#c18aff','N']
     ];
     for(const [j,[key,title,measure,unit,color,symbol]] of layers.entries()){
       const left=64+j*611;
       await qa.setPreset(key);qa.setCamera(.53,.81,1.04);qa.finish();
       if(qa.stats().day!==day||qa.stats().preview)throw Error('Stale or preview frame');
       const scale=measure==='necrotic'?1000:1;
       const series=Array.from({length:57},(_,i)=>qa.metrics(i).M2[measure]*scale);
       dot(left+7,207,7,color);txt(title,left+26,216,31,white,630);
       txt(symbol,left+570,216,24,muted,580,'right');
       g.drawImage(document.querySelector('#volume'),left,238,570,520);
       const bar=5*520*1.04/36;
       line(left+24,724,left+24+bar,724,muted,3);txt('5 mm',left+24,709,17,muted);
       const f=val=>val.toFixed(j===2?2:3);
       txt(f(series[day])+' '+unit,left,818,35,color,620);
       const delta=(series[day]/series[0]-1)*100;
       txt((delta>0?'+':'')+delta.toFixed(1)+'% vs day 0',left+570,816,22,muted,500,'right');
       const min=Math.min(...series),max=Math.max(...series);
       const px=i=>left+6+558*i/56,py=i=>943-90*(series[i]-min)/(max-min);
       for(let i=1;i<=56;i++)line(px(i-1),py(i-1),px(i),py(i),i<=day?color:faint,3);
       dot(px(day),py(day),6,color);
       txt('0',left,980,19,muted);txt('56 days',left+570,980,19,muted,500,'right');
     }
     line(64,1004,1856,1004,faint,1);
     txt('Fixed view and opacity per field. Daily values cover the full 64 mm cube.',64,1048,22,muted);
     txt('One simulated trajectory   /   Research use only',1856,1048,22,muted,500,'right');
     return c.toDataURL('image/png');
   },d);
   fs.writeFileSync(path.join(frames,'day'+String(d).padStart(3,'0')+'.png'),Buffer.from(url.split(',')[1],'base64'));
  }
  assert.deepEqual(failures,[]);
 }finally{await browser.close()}
 if(!sample){
   const status=spawnSync('ffmpeg',['-hide_banner','-loglevel','error','-y','-framerate','4','-i',
     path.join(frames,'day%03d.png'),'-vf','fps=24,tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=2',
     '-an','-vcodec','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',
     path.join(out,'evolution.mp4')],{stdio:'inherit'});
   if(status.status!==0)throw Error('ffmpeg encoding failed');
 }
})().catch(err=>{console.error(err);process.exitCode=1});
