/* Cross-engine interactive smoke test for the assembled, local HTML edition.
   Prerequisites and invocation are given in documentation/browser-engines.md.
   Without --report the test does not write to the project. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname, '..');
process.env.PLAYWRIGHT_BROWSERS_PATH ||= path.join(root,'.build','pw');
const pw = require('playwright');
const version = require('playwright/package.json').version;
const html = path.join(root,'index.html');
const file = pathToFileURL(html).href;
const engines = [
  ['Chrome',pw.chromium,{channel:'chrome',args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']}],
  ['Firefox',pw.firefox,{}],
  ['WebKit',pw.webkit,{}]
];
const stepNames = ['Home','Anatomy','Entry','Compare','Lab','Graph','Offline'];
const clean = v => String(v).replace(/\x1b\[\d+m/g,'').replace(/\s+/g,' ').replaceAll('|','/').slice(0,240);
const pct = n => (n*100).toFixed(2)+'%';
const stepTimeout=60000;

// Compare uncompressed pixels, not camera metadata or encoded file bytes.
// The threshold ignores small differences from antialiasing and color rounding.
async function pixels(locator){
  const packed=await locator.evaluate(c=>{
    const temp=document.createElement('canvas');
    temp.width=112;temp.height=84;
    const brush=temp.getContext('2d',{willReadFrequently:true});
    brush.drawImage(c,0,0,temp.width,temp.height);
    return btoa(String.fromCharCode(...brush.getImageData(0,0,temp.width,temp.height).data));
  });
  const a=Buffer.from(packed,'base64');
  let nonempty=0;for(let i=3;i<a.length;i+=4)nonempty+=a[i]>8;
  assert.ok(nonempty>a.length*.0025,'Drawing is empty');
  return a;
}
function difference(a,b) {
  assert.equal(a.length,b.length);
  let changed=0;
  for(let i=0;i<a.length;i+=4){
    for(let k=0;k<4;k++)if(Math.abs(a[i+k]-b[i+k])>12){changed++;break}
  }
  return changed/(a.length/4);
}
function changed(a,b,description,minimum=.002){
  const delta=difference(a,b);
  assert.ok(delta>minimum,description+' only changed '+pct(delta)+' of sampled pixels');
  return delta;
}

async function probe([name,engine,options]){
  const errors=[],http=[],consoleErrors=[],status={},failures=[],measurements={};
  let browser,label=name;
  const check=async (key,f)=>{
    const start=Date.now();
    try{
      await f();status[key]='Pass';
      console.log(label,key,'PASS',((Date.now()-start)/1000).toFixed(1)+'s');
    }catch(e){
      status[key]='Fail';failures.push(key+' — '+clean(e.message));
      console.error(label,key,'FAIL',clean(e.message));
    }
  };
  try{
    browser=await engine.launch({headless:true,timeout:stepTimeout,...options});
    label=name+' '+browser.version();
    // WebKit's offline flag also blocks the initial file:// document. Block all
    // remote requests first, then switch WebKit to offline before any interaction.
    const ctx=await browser.newContext({offline:name!=='WebKit',reducedMotion:'reduce',
      viewport:{width:1260,height:910},deviceScaleFactor:1,serviceWorkers:'block'});
    ctx.on('request',req=>{if(/^https?:/i.test(req.url()))http.push(req.url())});
    await ctx.route(/^https?:/i,r=>r.abort('blockedbyclient'));
    const p=await ctx.newPage();
    p.setDefaultTimeout(stepTimeout);
    p.on('pageerror',e=>{errors.push(clean(e.message));console.error(label,'PAGE ERROR',clean(e.message))});
    p.on('console',m=>{if(m.type()==='error')consoleErrors.push(clean(m.text()))});
    const get=s=>p.locator(s).first();
    const act=s=>get('[data-action="'+s+'"]');
    const paint=()=>p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true)))));
    const slide=async (s,x)=>{await get(s).evaluate((v,x)=>{v.value=x;v.dispatchEvent(new Event('input',{bubbles:true}));v.dispatchEvent(new Event('change',{bubbles:true}))},String(x));await paint()};
    const route=async(h,selector)=>{
      await p.evaluate(h=>{location.hash=h},h);await get(selector).waitFor({state:'visible'});await paint();
      assert.equal(new URL(p.url()).hash,'#'+h);
    };
    await p.goto(file+'#home',{waitUntil:'load',timeout:stepTimeout});
    await ctx.setOffline(true);
    await p.evaluate(()=>document.fonts.ready);
    await check('Home',async()=>{
      await get('#brain[data-pose]').waitFor();await paint();
      const c=get('#brain'),ref=await pixels(c),bb=await c.boundingBox();
      assert.ok(bb && bb.width>100 && bb.height>100,'Home surface missing');
      const x=bb.x+.46*bb.width,y=bb.y+.55*bb.height;
      await p.mouse.move(x,y);await p.mouse.down();await p.mouse.move(x+55,y-24,{steps:3});await p.mouse.up();await paint();
      const rotated=await pixels(c);measurements.drag=changed(ref,rotated,'Drag');
      await c.press('=');await paint();
      const zoomed=await pixels(c);measurements.zoom=changed(rotated,zoomed,'Keyboard zoom');
      await act('reset').click();await paint();
      const reset=await pixels(c);measurements.back=changed(zoomed,reset,'Reset');
      measurements.residual=difference(ref,reset);
      assert.ok(measurements.residual<.02,'Reset left '+pct(measurements.residual)+' of sampled pixels different from baseline');
    });
    await check('Anatomy',async()=>{
      await route('anatomy','#viewer3 #brain[data-layers]');
      const c=get('#viewer3 #brain'),baseline=await pixels(c);
      await act('preset3').click();await paint();
      assert.equal(await p.locator('[data-vis^=plane]:checked').count(),3,'MRI plane visibility');
      const mri=await pixels(c);changed(baseline,mri,'MRI preset');
      const z=+(await get('#coord0').inputValue());
      await act('measure').click();await slide('#coord0',z+12);
      await p.waitForFunction(()=>document.querySelector('#measures').textContent.includes('Distance 12.0 mm'));
      const moved=await pixels(c);changed(mri,moved,'Linked coordinate');
      await slide('[data-tissue=plane0]',15);changed(moved,await pixels(c),'MRI layer opacity');
    });
    await check('Entry',async()=>{
      await route('term/fisher-kpp','#art [data-scene="fisher-kpp"] [data-pose]');
      const c=get('#art [data-pose]'),before=await pixels(c);
      assert.equal(await p.locator('.formula math').count(),1,'Fisher equation');
      await slide('#diagramValue',86);
      changed(before,await pixels(c),'Growth parameter');
      const model=await pixels(c);
      await get('#art [data-orbit=left]').click();await paint();changed(model,await pixels(c),'Entry orbit');
      await get('#knowledgecheck [data-choice]').click();assert.equal(await p.locator('#knowledgecheck .right').count(),1);
    });
    await check('Compare',async()=>{
      await route('compare','.compare-body [data-pose]');
      const scenes=p.locator('.compart [data-pose]');
      assert.equal(await scenes.count(),2,'Missing comparison view');
      const a=await pixels(scenes.first()),b=await pixels(scenes.last());
      await slide('#sync',80);
      assert.equal(await p.locator('.compart [data-v="80"]').count(),2,'Linked comparison values');
      const changeA=difference(a,await pixels(scenes.first())),changeB=difference(b,await pixels(scenes.last()));
      assert.ok(Math.max(changeA,changeB)>.002,'Shared control did not change either scene');
      await get('#first').selectOption('fisher-kpp');
      await get('.compare-body [data-scene="fisher-kpp"] [data-pose]').waitFor();
    });
    await check('Lab',async()=>{
      await route('lab/1','#labhost .atl-orbit');
      assert.equal(await p.locator('.atl-orbit').count(),2);assert.equal(await p.locator('.atl-metrics dd').count(),3);
      await get('[data-atl=explore]').click();
      const value=await get('.atl-metrics').innerText();
      const first=get('.atl-controls input[type=range]:enabled');
      const x=await first.inputValue(),step=await first.evaluate(e=>+e.value>(+e.min + +e.max)/2?e.min:e.max);
      await first.evaluate((e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))},step);
      await paint();assert.notEqual(await first.inputValue(),x);assert.notEqual(await get('.atl-metrics').innerText(),value);
      const initial=await get('.atl-zoom').innerText();
      await get('[data-atl-view=in]').click();await paint();assert.notEqual(await get('.atl-zoom').innerText(),initial);
      await get('[data-atl-view=home]').click();await paint();assert.equal(await get('.atl-zoom').innerText(),initial);
    });
    await check('Graph',async()=>{
      await route('graph','#graphmap');const m=get('#graphmap'),cam=()=>get('#kgCamera').innerText();
      const start=await cam();
      await m.press('ArrowRight');await paint();assert.notEqual(await cam(),start);
      await act('plus').click();await paint();assert.match(await cam(),/120%/);
      await act('reset').click();await paint();assert.equal(await cam(),start);
      await act('global').click();assert.match(await get('#kgCount').innerText(),/Global view/);
      await slide('#kgOpacity',35);await act('global').click();
      const a=get('#neighborlist a'),target=(await a.getAttribute('href')).split('/').pop();
      await a.click();await p.waitForFunction(t=>document.querySelector('#graph-center')?.value===t,target);
    });
    await check('Offline',async()=>{
      await paint();
      assert.equal(http.length,0,'Unexpected network requests '+http.length);
      assert.equal(errors.length,0,'Page errors '+errors.join(', '));
      assert.equal(consoleErrors.length,0,'Console errors '+consoleErrors.join(', '));
    });
    await ctx.close();
  }catch(e){
    failures.push(clean(e.message));console.error(label,'ENGINE ERROR',clean(e.message));
  }finally{if(browser)await browser.close()}
  return {label,status,failures,measurements,http:http.length,errors:errors.length,consoleErrors:consoleErrors.length};
}

function report(results){
  const failed=results.flatMap(r=>r.failures.map(e=>r.label+' · '+e));
  const rows=[
    '# Offline browser engine checks','',
    'This run opened the assembled HTML as a local file in disposable desktop profiles at 1260 × 910 CSS pixels. Playwright '+version+' drove the controls in headless mode. Chrome used SwiftShader. The Playwright WebKit and Firefox builds are distinct from the installed consumer browsers.','',
    failed.length?'**'+failed.length+' checks need attention.**':'**All '+(stepNames.length*results.length)+' browser checks passed.**','',
    '| Engine | '+stepNames.join(' | ')+' |','| --- | '+stepNames.map(()=>'---').join(' | ')+' |',
    ...results.map(r=>'| '+r.label+' | '+stepNames.map(k=>r.status[k]||'Not run').join(' | ')+' |'),
    '','## Home view pixel changes','',
    'The test samples the image buffer on a 112 × 84 grid. A pixel counts as changed when any RGBA channel moves by more than 12 of 255 levels. Each action must change more than 0.2% of pixels. Fewer than 2% may differ between the original and reset views.','',
    '| Engine | Drag | Keyboard zoom | Reset from zoom | Reset versus initial |','| --- | ---: | ---: | ---: | ---: |',
    ...results.map(r=>'| '+r.label+' | '+['drag','zoom','back','residual'].map(k=>r.measurements[k]===undefined?'—':pct(r.measurements[k])).join(' | ')+' |'),
    '','## What was exercised','',
    '- In Anatomy, select the MRI planes preset, shift one coordinate by 12 mm, check the reported distance and change axial-plane opacity. Each change must affect sampled pixels.',
    '- On the Fisher–KPP entry, check MathML, adjust the parameter, rotate the model and submit a quiz answer. In Compare, change the shared slider, verify both linked values and the resulting image change, then replace one entry.',
    '- In Lab 1, switch to live calculations, change a parameter and check metrics, zoom and reset. In Graph, rotate, zoom, reset, change opacity, switch between local and global views and follow a neighbor.',
    '- The offline check counts HTTP and HTTPS requests, unhandled page errors and console errors. Each count must be zero.','',
    'All engines had HTTP and HTTPS blocked before navigation. Chrome and Firefox also started in offline emulation. In this WebKit build, setting the offline flag before navigation blocks the local file itself. WebKit entered offline emulation immediately after the document loaded and before interaction. This run does not check external citations, hardware-specific graphics performance or real touch devices.',
    ...(failed.length?['','## Issues','',...failed.map(x=>'- '+x)]:[]),
    '','## Reproduce','',
    'Run the following commands in the visual-encyclopedia directory with Node.js, Playwright '+version+' and Google Chrome installed. If the matching engines are already in the indicated cache, skip the install command. Only installation needs network access.','',
    '```sh','export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/pw"','npx playwright install firefox webkit','node tests/browser-engines.cjs --report','```','',
    'Omit `--report` for a read-only run. Set `NODE_PATH` to the directory containing the Playwright package if it is installed outside the project. Each interaction has a 60-second timeout.',''
  ];
  fs.writeFileSync(path.join(root,'documentation/browser-engines.md'),rows.join('\n'));
}
(async()=>{
  assert.ok(fs.statSync(html).size>0,'Missing assembled index.html');
  const results=await Promise.all(engines.map(probe));
  if(process.argv.includes('--report'))report(results);
  if(results.some(r=>r.failures.length))process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1});
