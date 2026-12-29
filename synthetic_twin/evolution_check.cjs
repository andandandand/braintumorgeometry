// Run with Node 22, Playwright and local Chrome.
// node evolution_check.cjs GliomaEvolution.html [daily.gtv|-] [browser.json]
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {gunzipSync}=require('node:zlib');
const {createHash}=require('node:crypto');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const [html,daily,output]=process.argv.slice(2);
assert(html,'Supply the generated evolution HTML file.');
const report={offline:true};
const args=process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu'];

// Independent Node readback of source arrays. The external bundle is never
// copied into a single buffer, including during the cache eviction test.
function independent(input) {
  function range(at,size) {
    if(Buffer.isBuffer(input))return input.subarray(at,at+size);
    const bytes=Buffer.alloc(size),fd=fs.openSync(input,'r');
    try{assert.equal(fs.readSync(fd,bytes,0,size,at),size);}finally{fs.closeSync(fd);}
    return bytes;
  }
  const header=range(0,40),length=header.readUInt32LE(4),data=range(40,length);
  assert.equal(header.toString('ascii',0,4),'GTV1');assert.equal(hash(data),header.subarray(8).toString('hex'));
  const manifest=JSON.parse(data),s=manifest.sets[0];
  function value(arm,day,key,xyz) {
    if(key==='T')return value(arm,day,'P',xyz)+value(arm,day,'I',xyz);
    const b=manifest.blocks[s.refs[key][s.arms.indexOf(arm)][s.days.indexOf(day)]];
    const compressed=range(40+length+b.offset,b.length);
    assert.equal(hash(compressed),b.sha256);
    const raw=gunzipSync(compressed);assert.equal(hash(raw),b.sourceHash);
    const [x,y,z]=xyz.map((v,i)=>v-s.origin[i]),index=x+s.shape[2]*(y+s.shape[1]*z);
    return b.dtype==='<f8'?raw.readDoubleLE(8*index):raw.readFloatLE(4*index);
  }
  function check(p) {
    const {day,field,arm,xyz}=p;
    const a=value(arm,day,field,xyz),b=value(arm==='M2'?'M4':'M2',day,field,xyz),base=value(arm,0,field,xyz);
    assert.equal(p.value,a);assert.equal(p.other,b);assert.equal(p.baseline,base);
    assert.equal(p.change,a-base);assert.equal(p.difference,a-b);
    assert.deepEqual(p.index,xyz.map((v,i)=>v-s.origin[i]));
  }
  return {s,check,id:hash(data),value};
}
async function run(){
 const embedded=fs.readFileSync(html,'utf8').match(/const DEMO_BASE64="([A-Za-z0-9+/=]+)"/);
 const reference=independent(Buffer.from(embedded[1],'base64'));
 const browser=await chromium.launch({channel:'chrome',headless:true,args});
 try {
  const page=await browser.newPage({viewport:{width:1512,height:960},deviceScaleFactor:1});
  await page.context().setOffline(true);
  const external=[],errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',req=>{if(!req.url().startsWith('file:'))external.push(req.url().split(':')[0]);});
  page.on('websocket',()=>external.push('socket'));
  await page.goto(pathToFileURL(path.resolve(html)).href);
  report.browser=browser.version();
  report.initial=await page.evaluate(async()=>{await qa.ready;qa.finish();return qa.stats();});
  const saveShot=async name=>{if(output)await page.screenshot({path:path.join(path.dirname(output),name+'.png')});};
  await saveShot('evolution-start');
  assert.equal(await page.evaluate(()=>qa.save().dataId),reference.id);
  const initial=await page.evaluate(()=>qa.probe());
  reference.check(initial);report.initialPin=initial;
  await page.selectOption('#speed','2');
  await page.click('#play');
  await page.waitForFunction(()=>qa.stats().day>0);
  await page.click('#play');
  const stopped=await page.evaluate(()=>qa.stats().day);
  await page.waitForTimeout(420);
  assert.equal(await page.evaluate(()=>qa.stats().day),stopped);
  report.playPause=true;
  const last=reference.s.days.at(-1),middle=reference.s.days[Math.floor(reference.s.days.length/2)];
  const weekly=await page.evaluate(async([last,middle])=>{
    const race=await Promise.all([qa.setDay(last),qa.setDay(middle)]);
    await qa.setPair(true);
    const probes={};
    for(const k of ['P','I','N','E','O','V','T']){await qa.setField(k);probes[k]=qa.probe();}
    const measures=Array.from({length:last+1},(_,d)=>qa.metrics(d));
    const a=qa.probe();
    await qa.setMode('change');
    const beforeSwap=qa.probe();
    await qa.setMode('difference');
    await qa.swap();
    const afterSwap=qa.probe();
    qa.setCamera(.4,.8,1.1);qa.setClip('x',5);qa.setOpacity('brain',0);
    const cut=qa.probe(),saved=qa.save();
    await qa.setIndex(0);await qa.restore(saved);
    const replay=qa.save();
    let rejected=0;
    for(const wrong of [{...saved,version:99},{...saved,dataId:'wrong'}]){
      try{await qa.restore(wrong);}catch{rejected++;}
    }
    await qa.setPreset('edema');await qa.loadTrace();
    const trace=qa.trace();
    await qa.setPreset('necrosis');await qa.setDay(last);
    const necrosis=qa.probe();
    await qa.setPreset('tumor');
    const tumor=qa.probe();
    await qa.setPreset('cutaway');
    const gl=document.querySelector('#volume').getContext('webgl2');
    function center(){
      const pixel=new Uint8Array(4);gl.readPixels(gl.drawingBufferWidth>>2,gl.drawingBufferHeight>>1,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
      return Array.from(pixel);
    }
    const visible=center();
    for(const field of ['brain','P','I','N','E','O','V'])qa.setOpacity(field,0);
    const hidden=center();
    const slab=qa.slab(),glError=gl.getError();
    await qa.setPreset('cutaway');await qa.setMode('difference');
    return {race,probes,measures,a,beforeSwap,afterSwap,cut,replayed:JSON.stringify(saved)===JSON.stringify(replay),
      rejected,trace,necrosis,tumor,visible,hidden,slabMax:Math.max(...slab.map(t=>t.error)),glError};
  },[last,middle]);
  assert.deepEqual(weekly.race,[false,true]);
  Object.values(weekly.probes).forEach(reference.check);
  for(const p of [weekly.necrosis,weekly.tumor,weekly.cut])reference.check(p);
  assert.deepEqual(weekly.a,weekly.beforeSwap);
  assert.equal(weekly.afterSwap.difference,-weekly.beforeSwap.difference);
  assert.deepEqual(weekly.cut,{...weekly.afterSwap,clipped:true});
  assert(weekly.replayed);assert.equal(weekly.rejected,2);
  assert.equal(weekly.glError,0);assert(weekly.slabMax<=.005);assert.notDeepEqual(weekly.hidden,weekly.visible);
  for(const arm of reference.s.arms)for(const d of reference.s.days)
    assert.equal(weekly.trace[arm+'/'+d],reference.value(arm,d,'E',weekly.a.xyz));
  for(const [i,row] of weekly.measures.entries()) {
    for(const [j,arm] of reference.s.arms.entries())assert.deepEqual(row[arm],reference.s.metrics[j][i]);
  }
  report.weekly={...weekly,measures:weekly.measures.length,trace:Object.keys(weekly.trace).length};
  await page.click('#chartDelta');
  await saveShot('evolution-pair');
  await page.click('#reset');
  await page.waitForFunction(()=>qa.stats().day===0&&!qa.stats().pair);
  await page.selectOption('#landmark','0');reference.check(await page.evaluate(()=>qa.probe()));
  await page.click('#axial',{position:{x:65,y:65}});
  reference.check(await page.evaluate(()=>qa.probe()));
  await page.locator('#day').focus();await page.keyboard.press('End');
  await page.waitForFunction(day=>qa.stats().day===day,last);
  const old=await page.evaluate(()=>qa.save().dataId);
  await page.setInputFiles('#bundle',{name:'broken.gtv',mimeType:'application/octet-stream',buffer:Buffer.from('bad')});
  await page.locator('#errorBox').waitFor({state:'visible'});
  assert.equal(await page.evaluate(()=>qa.save().dataId),old);
  await page.click('#dismiss');report.invalidImportRejected=true;
  if(daily&&daily!=='-') {
    const source=independent(daily);
    const begin=performance.now();
    await page.setInputFiles('#bundle',daily);
    await page.waitForFunction(id=>qa.save().dataId===id,source.id,{timeout:60000});
    report.dailyImportMs=performance.now()-begin;
    const test=await page.evaluate(async()=>{
      qa.resize(420,280);await qa.setPair(true);
      const dates=qa.stats().days,values=[];
      for(const d of dates){
        await qa.setDay(d);
        if(qa.stats().day!==d)throw Error('Stale day shown');
        values.push(qa.probe().value);
      }
      const last=qa.probe(),stats=qa.stats();
      await qa.setDay(0);const back=qa.probe();await qa.setDay(17);
      await qa.setPreset('necrosis');await qa.setField('O');
      const oxygen=qa.probe();
      return {first:back,last,oxygen,stats,frames:values.length};
    });
    for(const p of [test.first,test.last,test.oxygen])source.check(p);
    assert.equal(test.first.value,initial.value);assert.equal(test.frames,source.s.days.length);
    assert(test.stats.peakCpuBytes<=test.stats.cpuBudget);assert(test.stats.peakTextureBytes<=test.stats.textureBudget);
    assert(test.stats.evictions>0);
    report.daily=test;
    await page.selectOption('#dataset','@demo');
    await page.waitForFunction(id=>qa.save().dataId===id,reference.id);
    report.returnedToEmbedded=true;
  }
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  report.uncaughtErrors=errors.length;report.networkRequests=external.length;
  report.savedKeys=await page.evaluate(async()=>[localStorage.length,sessionStorage.length,(await indexedDB.databases()).length,(await caches.keys()).length]);
  assert(report.savedKeys.every(n=>n===0));
  if(output)fs.writeFileSync(output,JSON.stringify(report,null,2)+'\n');
  console.log('Offline evolution, independent source values, comparison, UI, opacity and cache checks passed.');
 } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
