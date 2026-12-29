// Run with Playwright, Chrome and Node 22. All inputs are generated synthetic files.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]||'out');
const file=n=>path.join(out,n);
const perf=process.argv.includes('--benchmark');
const write=(name,doc)=>fs.writeFileSync(file(name),JSON.stringify(doc,null,2)+'\n');
const launchArgs=process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu'];
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true,args:launchArgs});
 try {
  const page=await browser.newPage({viewport:{width:1512,height:960},deviceScaleFactor:1});
  const requests=[],errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',req=>{if(/^https?:/.test(req.url())) requests.push('http')});
  page.on('websocket',()=>requests.push('socket'));
  await page.context().setOffline(true);
  await page.addInitScript(()=>{
    window.reads=0;
    const original=Blob.prototype.slice;
    Blob.prototype.slice=function(...args){window.reads++;return original.apply(this,args)};
  });
  const start=performance.now();
  await page.goto(pathToFileURL(file('GliomaLab.html')).href);
  const firstFrame=async()=>page.evaluate(async()=>{
    await qa.ready;
    const gl=document.querySelector('#volume').getContext('webgl2');
    gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
    if(gl.getError()!==gl.NO_ERROR)throw Error('Initial frame readback failed');
  });
  await firstFrame();
  const report={browser:'Chrome '+browser.version(),platform:os.type()+' '+os.release()+' '+os.arch(),
    headless:true,launchArgs,offline:true,launchMs:performance.now()-start};
  const checkOffline=async()=>{
    report.httpOrSocketRequests=requests.length;
    report.uncaughtErrors=errors.length;
    report.storedKeys=await page.evaluate(async()=>({
      local:localStorage.length,session:sessionStorage.length,indexedDB:(await indexedDB.databases()).length,
      cacheStorage:(await caches.keys()).length}));
    assert.deepEqual(requests,[]);assert.deepEqual(errors,[]);
    assert(Object.values(report.storedKeys).every(x=>x===0));
  };
  if(!perf){
    await page.screenshot({path:file('start.png')});
    report.tests=await page.evaluate(async()=>{
      const check=(v,why)=>{if(!v)throw Error(why)};
      const shell=[17.5,-4.5,2.5];
      const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
      const canvas=document.querySelector('#volume'),gl=canvas.getContext('webgl2');
      function sample(){
        const a=new Uint8Array(4);gl.readPixels(gl.drawingBufferWidth>>1,gl.drawingBufferHeight>>1,1,1,gl.RGBA,gl.UNSIGNED_BYTE,a);
        return Array.from(a);
      }
      const full=qa.probe(), first=sample();
      check(same(full.xyz,shell)&&same(full.index,[49,27,34])&&full.value===1,'day zero');
      const landmarks=[[-23.5,10.5,14.5],[6.5,-4.5,2.5],[12.5,-4.5,2.5],shell];
      const indices={full:[[8,42,46],[38,27,34],[44,27,34],[49,27,34]],
                     crop:[[2,28,26],[32,13,14],[38,13,14],[43,13,14]]};
      for(const id of ['full','crop']){
        await qa.setDataset(id);
        landmarks.forEach((v,i)=>{qa.pin(v);const p=qa.probe();check(same(p.index,indices[id][i])&&same(p.xyz,v),'RAS '+id+' '+i)});
      }
      const crop=qa.probe();check(crop.value===full.value,'crop');
      await qa.setDataset('full');
      const race=await Promise.all([qa.setDay(7),qa.setDay(0)]);
      check(!race[0]&&race[1]&&qa.probe().day===0,'stale load');
      await qa.setDay(7);await qa.setPair(true);await qa.setMode('change');
      const left=qa.probe();check(left.value===.75&&left.change===-.25,'change');
      await qa.setMode('difference');
      check(qa.probe().difference===-.125,'M2 minus M4');
      await qa.swap();const right=qa.probe();
      check(right.difference===.125&&right.value===.875,'M4 minus M2');
      qa.setCamera(.2,.1,.7);qa.setClip('x',5);qa.setOpacity('brain',0);
      const clipped=qa.probe();
      check(clipped.clipped&&same({...right,clipped:true},clipped),'clip changed measurement');
      const saved=qa.save();await qa.setDataset('pulse');await qa.restore(saved);
      check(same(saved,qa.save())&&same(qa.probe(),clipped),'view replay');
      let rejected=0;
      for(const bad of [{...saved,version:0},{...saved,dataId:'wrong'}]){
        try {await qa.restore(bad)} catch{rejected++}
      }
      check(rejected===2,'wrong view accepted');
      await qa.setDataset('fluid');await qa.setDay(.125);
      const uniform=qa.probe(),exact=Math.exp(-10.8*.125),relativeError=Math.abs(uniform.value/exact-1);
      check(relativeError<.01&&uniform.other===null,'uniform clearance');
      check(!Array.from(document.querySelector('#field').options).some(o=>o.value==='N'),'missing field available');
      await qa.setDataset('pulse');qa.pin([6.5,-4.5,2.5]);await qa.setDay(.125);
      const pulse=qa.probe();check(pulse.value>0&&pulse.change<0,'diffusion');
      await qa.setDataset('full');await qa.setField('O');
      const oxygen=qa.probe();check(document.querySelector('#source').textContent.includes('float64'),'source precision');
      await qa.preset('core');const core=sample();qa.setOpacity('N',0);const hidden=sample();
      check(!same(core,hidden),'opacity has no effect on canvas');
      await qa.preset('pair');
      const slab=await qa.slab();
      check(slab.length===8&&slab.every(r=>r.error<=.005),'opacity integration');
      check(gl.getError()===gl.NO_ERROR,'WebGL error');
      return {full,crop,landmarks,indices,race,left,right,clipped,replay:true,wrongViewsRejected:rejected,
        uniform,exact,relativeError,pulse,oxygen,centerRgba:{first,core,hidden},slab,renderer:qa.stats().renderer};
    });
    const numerical=JSON.parse(fs.readFileSync(file('numerics.json')));
    assert.equal(report.tests.uniform.value,numerical.checks.fast_fluid.probe_float32);
    await page.screenshot({path:file('paired.png')});
    const old=await page.evaluate(()=>qa.save().dataId);
    for(const input of [file('broken.gtv'),{name:'bad.gtv',mimeType:'application/octet-stream',buffer:Buffer.from('bad')}]){
      await page.setInputFiles('#bundle',input);
      await page.locator('#error').waitFor({state:'visible',timeout:5000});
      assert.equal(await page.evaluate(()=>qa.save().dataId),old);
      await page.click('#dismiss');
    }
    await page.setInputFiles('#bundle',file('phantom.gtv'));
    await page.waitForFunction(()=>qa.stats().day===0&&!qa.stats().pair);
    await page.locator('#next').click();
    await page.waitForFunction(()=>qa.probe().day===7);
    await page.keyboard.press('ArrowLeft');
    await page.waitForFunction(()=>qa.probe().day===0);
    report.tests.rejectedImports=2;
    await checkOffline();write('browser.json',report);
    console.log('Offline controls, probes, saved views, optical integration and failure fixtures passed.');
    return;
  }
  const before=performance.now();
  await page.setInputFiles('#bundle',file('stress.gtv'));
  await page.waitForFunction(()=>qa.stats().dataset==='stress',null,{timeout:60000});
  await firstFrame();
  report.coldImportMs=performance.now()-before;
  report.protocol='1280x720. rAF, new camera angle, completed WebGL readback. 2 mm motion, 1 mm still. Nearest-rank p95. Warmed both dates. Single view unless marked paired.';
  report.performance=await page.evaluate(async()=>{
    const waitFrame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
    const canvas=document.querySelector('#volume'),gl=canvas.getContext('webgl2'),pixel=new Uint8Array(4);
    const complete=()=>{gl.readPixels(640,360,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);if(gl.getError())throw Error('GL error')};
    const p95=x=>[...x].sort((a,b)=>a-b)[Math.ceil(.95*x.length)-1];
    qa.resize(1280,720);
    const config=qa.save(),initial=qa.stats();
    if(initial.width!==1280||initial.height!==720)throw Error('Buffer size');
    for(const day of [7,0]){await qa.setDay(day);complete()}
    async function run(paired,duration){
      await qa.setPair(paired);
      qa.setStep(1);qa.setCamera(0,.43,1);
      for(const day of [7,0]){await qa.setDay(day);complete()}
      const warm=qa.stats();const intervals=[],switches=[];
      const t0=performance.now();let last=t0,t=t0,frames=0;
      while(t-t0<duration){
        await waitFrame();t=performance.now();
        if(t-t0>=duration)break;
        qa.preview();qa.setCamera(2*Math.PI*(t-t0)/duration,.43,1);
        complete();t=performance.now();intervals.push(t-last);last=t;
        if(t-t0<=duration)frames++;
      }
      const motion=qa.stats();
      if(last-t0<duration)intervals.push(duration-(last-t0));
      while(qa.stats().preview)await waitFrame();
      complete(); const refinedMs=performance.now()-last;
      const still=qa.stats();
      if(still.step!==1||!pixel.some((x,i)=>i<3&&x>30))throw Error('No refined still');
      const readsBefore=window.reads;
      for(let i=0;i<20;i++){
        const day=i%2?0:7,start=performance.now();
        await qa.setDay(day);complete();await waitFrame();
        const p=qa.probe();
        if(p.day!==day||p.value!==(day ? .75 : 1))throw Error('Incorrect cached date');
        switches.push(performance.now()-start);
      }
      const end=qa.stats();
      if(window.reads!==readsBefore||warm.cachedBlocks!==end.cachedBlocks||warm.textures!==end.textures)throw Error('Cache miss');
      return {paired,duration,frames,p95FrameMs:p95(intervals),maxFrameMs:Math.max(...intervals),
        cachedChanges:switches.length,p95ChangeMs:p95(switches),maxChangeMs:Math.max(...switches),
        refinedMs,peakTextureBytes:end.peakTextureBytes,peakCpuBytes:end.peakCpuBytes,
        cachedBlocks:end.cachedBlocks,motionStepMm:motion.step,stillStepMm:still.step};
    }
    const runs=[];for(let i=0;i<3;i++)runs.push(await run(false,15000));
    const paired=await run(true,15000);
    return {initial,config,runs,paired,passed:runs.every(r=>r.frames>=300&&r.p95FrameMs<=50&&
      r.p95ChangeMs<=500&&r.peakTextureBytes<=512*2**20&&r.motionStepMm===2)};
  });
  await page.screenshot({path:file('stress.png')});
  await checkOffline();write('performance.json',report);
  console.log(JSON.stringify(report.performance.runs),report.performance.passed);
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
