/* Run from visual-encyclopedia with Playwright and local Chrome. */
'use strict';
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
async function exercise(mode){
 const gl=mode==='webgl',faults=[];
 const browser=await chromium.launch({channel:'chrome',headless:true,args:gl?['--enable-unsafe-swiftshader','--use-angle=swiftshader']:['--disable-webgl']});
 try{
  const c=await browser.newContext({offline:true,viewport:{width:1360,height:970},hasTouch:true}),p=await c.newPage();
  p.on('pageerror',e=>faults.push(e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))faults.push(r.url())});
  const file=pathToFileURL(path.resolve('index.html')).href;
  const settle=()=>p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true)))));
  const ctl=n=>p.locator('[data-action="'+n+'"]'),cv=p.locator('#brain');
  const metrics=()=>cv.evaluate(c=>{
   const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
   let ink=0,hash=1,levels=new Set();
   for(let i=0;i<d.length;i+=16){if(d[i+3]){ink++;levels.add(d[i])}hash=Math.imul(hash^d[i]^d[i+3],16777619)}
   return {ink,hash,levels:levels.size,pose:c.dataset.pose,renderer:c.dataset.engine}
  });
  const start=Date.now();await p.goto(file+'#home');await p.evaluate(()=>document.fonts.ready);await settle();
  const elapsed=Date.now()-start;
  const base=await metrics();assert.equal(base.renderer,mode);assert.ok(base.ink>3000);
  const bench=await p.evaluate(async()=>{
   const q=document.querySelector('.searchbar input'),v=[];
   for(let s of ['MRI','Fisher','Glioblastoma','radiogenomics','tumor','uncertainty','growth','MGMT','IDH','geometry']){
    let t=performance.now();q.value=s;q.dispatchEvent(new Event('input',{bubbles:true}));v.push(performance.now()-t)
   }
   q.value='';q.dispatchEvent(new Event('input',{bubbles:true}));q.blur();
   const c=document.querySelector('#brain'),raf=()=>new Promise(r=>requestAnimationFrame(r));await raf();
   let t0=performance.now();
   for(let i=0;i<12;i++){c.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));await raf()}
   return {medianInputMs:v.sort((a,b)=>a-b)[4].toFixed(2),rotationMsPerFrame:((performance.now()-t0)/12).toFixed(1)}
  });
  assert.notEqual((await metrics()).hash,base.hash);await cv.press('Home');await settle();assert.equal((await metrics()).pose,base.pose);
  await p.goto(file+'#anatomy');await p.locator('[data-vis=gray]').waitFor();await settle();
  const clinical=await metrics();
  const cdp=await c.newCDPSession(p),r=await cv.boundingBox();
  const centerX=r.x+r.width/2,centerY=r.y+r.height/2;
  const pinch=(type,delta)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints:delta?[-1,1].map((s,j)=>({x:centerX+s*delta,y:centerY,id:j+1})):[]});
  await pinch('touchStart',40);await pinch('touchMove',61);await pinch('touchMove',74);await pinch('touchEnd',0);await settle();
  const pinched=await metrics();assert.ok(Number(pinched.pose.split('/')[2])>1.3&&pinched.hash!==clinical.hash,'Two-finger zoom failed');
  await cv.press('Home');await settle();assert.equal((await metrics()).pose,clinical.pose);
  await cv.hover();await p.mouse.wheel(0,-120);await p.waitForFunction(()=>Number(document.querySelector('#brain').dataset.pose.split('/')[2])>1);
  await cv.press('Home');await settle();
  for(let n of ['healthy','lesion','mri','density','target']){
   let i=['','healthy','lesion','mri','density','target'].indexOf(n);
   await ctl('preset'+i).click();await settle();const m=await metrics();assert.ok(m.ink>1000&&m.hash!==clinical.hash,n);
   if(process.env.ATLAS_SNAPSHOTS)await cv.screenshot({path:'.build/'+mode+'-'+n+'.png'});
   if(n==='mri'){
    await p.evaluate(()=>{for(let k of ['cortex','enhancing','plane1','plane2'])document.querySelector('[data-vis='+k+']').click();document.querySelector('[data-action=point]').click()});
    await settle();const isolated=await metrics();
    assert.ok(isolated.levels>60,'T1 texture must show a range of gray values. Got '+isolated.levels);
    const step=p.locator('#coord0');await step.press('ArrowRight');await settle();assert.notEqual((await metrics()).hash,isolated.hash);
   }
  }
  await ctl('preset0').click();await settle();
  const stamp=()=>metrics().then(x=>x.hash);
  for(const k of ['cortex','white','gray','ventricles','necrosis','nonenhancing','enhancing','infiltration','edema','molecular','target','volume','plane0','plane1','plane2']){
   let old=await stamp();const box=p.locator('[data-vis='+k+']');
   await box.click();await settle();assert.notEqual(await stamp(),old,'Invisible layer toggle '+k);await box.click();await settle()
  }
  assert.deepEqual(faults,[]);console.log('PASS',mode,'15 independent layers, 6 presets, T1 texture, two-finger pinch, wheel, camera reset and zero external requests.',{loadMs:elapsed,...bench});
 }finally{await browser.close()}
}
(async()=>{fs.mkdirSync('.build',{recursive:true});for(let mode of ['software','webgl'])await exercise(mode)})().catch(e=>{console.error(e);process.exitCode=1});
