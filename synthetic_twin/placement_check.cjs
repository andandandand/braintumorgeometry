// Private offline smoke test. Keep screenshots and generated views out of Git.
// node synthetic_twin/placement_check.cjs VIEWER.html BUNDLE.gtv PRIVATE_DIRECTORY
// For an embedded viewer, use "-" instead of BUNDLE.gtv.
const {chromium}=require('playwright');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {gunzipSync}=require('node:zlib');
const {createHash}=require('node:crypto');
const [html,bundle,out]=process.argv.slice(2);
const check=(ok,message)=>{if(!ok)throw Error(message);};
const hash=a=>createHash('sha256').update(a).digest('hex');
const timeout=240000;

function localSource(file){
  // Independent range reads check measurements without writing them to the report.
  const read=(offset,length)=>{
    const fd=fs.openSync(file,'r'),data=Buffer.alloc(length);
    try{check(fs.readSync(fd,data,0,length,offset)===length,'Short source read');}
    finally{fs.closeSync(fd);}
    return data;
  };
  const header=read(0,40),length=header.readUInt32LE(4);
  check(length<=4194304,'Invalid source directory');
  const bytes=read(40,length);
  check(hash(bytes)===header.subarray(8).toString('hex'),'Invalid source directory digest');
  const doc=JSON.parse(bytes),s=doc.sets[0];
  function value(arm,day,key,xyz){
    if(key==='T')return value(arm,day,'P',xyz)+value(arm,day,'I',xyz);
    const block=doc.blocks[s.refs[key][s.arms.indexOf(arm)][s.days.indexOf(day)]];
    check(block.length<=34603008&&block.decoded<=33554432,'Invalid source block size');
    const compressed=read(40+length+block.offset,block.length);
    check(hash(compressed)===block.sha256,'Invalid compressed bytes');
    const raw=gunzipSync(compressed,{maxOutputLength:block.decoded});
    check(hash(raw)===block.sourceHash,'Invalid source bytes');
    const [x,y,z]=xyz.map((v,i)=>v-s.origin[i]),index=x+s.shape[2]*(y+s.shape[1]*z);
    return block.dtype==='<f8'?raw.readDoubleLE(8*index):raw.readFloatLE(4*index);
  }
  return p=>{
    const a=value(p.arm,p.day,p.field,p.xyz);
    const b=value(p.arm==='M2'?'M4':'M2',p.day,p.field,p.xyz);
    const base=value(p.arm,0,p.field,p.xyz);
    check(p.value===a&&p.other===b&&p.baseline===base,'Source measurement mismatch');
    check(p.change===a-base&&p.difference===a-b,'Source difference mismatch');
    check(p.xyz.every((v,i)=>v===s.origin[i]+p.index[i]),'Pin transform mismatch');
  };
}

async function browserForQA(){
  const url=process.env.CDP_URL;
  if(url){
    check(['127.0.0.1','localhost','[::1]'].includes(new URL(url).hostname),'Use a local CDP endpoint for private data');
    return chromium.connectOverCDP(url);
  }
  const executablePath=process.env.CHROME_EXECUTABLE||process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  const args=process.env.CHROME_ARGS?JSON.parse(process.env.CHROME_ARGS):
      process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu'];
  const options={headless:true,args};
  if(executablePath)options.executablePath=executablePath;
  else if(process.env.CHROME_CHANNEL!=='bundled')options.channel=process.env.CHROME_CHANNEL||'chrome';
  return chromium.launch(options);
}

async function inspect(){
  check(html&&bundle&&out,'Usage: placement_check.cjs VIEWER.html BUNDLE.gtv PRIVATE_DIRECTORY');
  process.umask(0o077);
  fs.mkdirSync(out,{recursive:true,mode:0o700});
  const browser=await browserForQA();
  let context;
  try{
    context=await browser.newContext({viewport:{width:1440,height:900},deviceScaleFactor:1});
    await context.setOffline(true);
    const page=await context.newPage();
    page.setDefaultTimeout(timeout);
    let errors=0,network=0;
    page.on('pageerror',()=>errors++);
    page.on('request',req=>{if(!req.url().startsWith('file:'))network++;});
    page.on('websocket',()=>network++);
    const snap=async name=>{
      if(process.env.QA_NO_SCREENSHOTS==='1')return;
      const image=await page.screenshot({type:'png'});
      fs.writeFileSync(path.join(out,'private-'+name+'.png'),image,{mode:0o600});
    };
    await page.goto(pathToFileURL(path.resolve(html)).href);
    const embedded=await page.evaluate(async()=>Boolean(await qa.ready));
    if(bundle!=='-'){
      await page.setInputFiles('#bundle',path.resolve(bundle));
      await page.waitForFunction(()=>!document.querySelector('#app').inert||!document.querySelector('#errorBox').hidden);
      check(await page.locator('#errorBox').isHidden(),'Bundle did not pass the viewer checks');
    }else check(embedded,'No embedded data found');
    const version=await page.evaluate(()=>qa.stats());
    check(String(version.shape)==='160,160,160','Unexpected volume dimensions');
    check((await page.locator('#origin').textContent()).includes('Private research'),'Missing private research label');
    const first=await page.evaluate(()=>qa.probe());
    await snap('cutaway');
    const last=version.days.at(-1),middle=version.days[Math.floor(version.days.length/2)];
    await page.evaluate(async()=>{await qa.setPreset('brain');qa.finish();});
    await snap('brain');
    const smoke=await page.evaluate(async({last,middle})=>{
      const check=(ok,message)=>{if(!ok)throw Error(message);};
      const canvas=document.querySelector('#volume'),gl=canvas.getContext('webgl2');
      qa.resize(640,420);
      const race=await Promise.all([qa.setDay(last),qa.setDay(middle)]);
      check(!race[0]&&race[1]&&qa.stats().day===middle,'Stale frame');
      const probes=[];
      for(const field of ['P','I','N','E','O','V','T']){
        await qa.setField(field);probes.push(qa.probe());
      }
      for(const preset of ['tumor','edema','necrosis']){
        await qa.setPreset(preset);
        check(qa.stats().day===middle,'Layer reset playback date');
        qa.finish();check(gl.getError()===gl.NO_ERROR,'WebGL layer error');
      }
      await qa.setPreset('cutaway');await qa.setPair(true);await qa.setIndex(1);await qa.setDay(last);
      await qa.setMode('change');
      const pin=qa.probe();
      await qa.setMode('difference');await qa.swap();
      const reverse=qa.probe();
      check(reverse.difference===-pin.difference,'Difference did not reverse');
      qa.setCamera(.24,.74,.92);qa.setClip('x',pin.xyz[0]-.5);qa.setOpacity('brain',0);
      const cut=qa.probe();
      check(cut.clipped&&reverse.value===cut.value&&String(reverse.xyz)===String(cut.xyz),'Cut changed the pin');
      const saved=qa.save();
      await qa.setDay(0);await qa.restore(saved);
      check(JSON.stringify(qa.save())===JSON.stringify(saved),'View did not replay');
      let rejected=false;try{await qa.restore({...saved,dataId:'wrong'});}catch{rejected=true;}
      check(rejected,'Mismatched data was accepted');
      const slab=qa.slab();check(slab.every(x=>x.error<=.005),'Slab integration error');
      await qa.setPreset('cutaway');await qa.setMode('difference');qa.resize();qa.finish();
      check(gl.getError()===gl.NO_ERROR,'WebGL comparison error');
      return {stats:qa.stats(),probes:[...probes,pin,reverse],slabError:Math.max(...slab.map(s=>s.error))};
    },{last,middle});
    await snap('difference');
    if(bundle!=='-'){
      const verify=localSource(bundle);
      for(const probe of [first,...smoke.probes])verify(probe);
    }
    await page.click('#reset');
    await page.waitForFunction(()=>qa.stats().day===0&&!qa.stats().pair);
    await page.click('#outline');
    await page.selectOption('#landmark','2');
    await page.click('#next');
    await page.waitForFunction(()=>qa.stats().day>0);
    await snap('annotation');
    const s=smoke.stats;
    check(s.peakCpuBytes<=s.cpuBudget&&s.peakTextureBytes<=s.textureBudget,'Cache exceeded budget');
    const storage=await page.evaluate(async()=>[localStorage.length,sessionStorage.length,(await indexedDB.databases()).length,(await caches.keys()).length]);
    check(!network&&!errors&&!storage.some(Boolean),'Unexpected network access, browser storage or page error');
    const report={browser:browser.version(),renderer:s.renderer,offline:true,embedded,volumeDates:s.days.length,
      independentSourceChecks:bundle==='-'?0:smoke.probes.length+1,sourceCachePeak:s.peakCpuBytes,
      texturePeak:s.peakTextureBytes,evictions:s.evictions,slabMaxError:smoke.slabError,
      signedSwap:true,clipInvariant:true,staleFrameRejected:true,replay:true,wrongVersionRejected:true,
      networkRequests:network,uncaughtErrors:errors,storageKeys:storage};
    fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});
    console.log('Private placement viewer checks passed. Keep the output directory private.');
  }finally{
    if(context)await context.close();
    if(!process.env.CDP_URL)await browser.close();
  }
}
module.exports={browserForQA};
if(require.main===module)inspect().then(()=>{if(process.env.CDP_URL)process.exit(0);}).catch(e=>{console.error(e.message);process.exit(1);});
