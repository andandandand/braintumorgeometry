/* Optional integration test. Install Playwright and Chrome; run from visual-encyclopedia. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const read=f=>fs.readFileSync(f,'utf8');
const archive={};
for(const name of ['clock','threshold','summary','verification','support','quadrature','contrasts']){
  const rows=read('../experiments/'+name+'.csv').trim().split(/\r?\n/).map(x=>x.split(','));
  const keys=rows.shift();
  archive[name]=rows.map(r=>Object.fromEntries(keys.map((k,i)=>[k,r[i]])));
}
(async()=>{
  const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL||'chrome',headless:true});
  try{
    const page=await browser.newPage({viewport:{width:980,height:940},hasTouch:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url());});
    await page.context().setOffline(true);
    await page.setContent('<!doctype html><meta charset="utf-8"><style>'+read('source/style.css')+read('source/labs.css')+
      '#lab{max-width:926px;margin:0 auto;padding:16px}</style><main id="lab"></main>');
    await page.evaluate(experiments=>{window.ATLAS={experiments};},archive);
    await page.addScriptTag({content:read('source/labs.js')});
    const mount=(num,mode='explore')=>page.evaluate(({num,mode})=>{
      window.labDispose?.();
      window.labDispose=window.AtlasLab.mount(document.querySelector('#lab'),num,{
        state:window.AtlasLab.defaults(num,mode),research:true,onStateChange:s=>window.settings=s,
        onTerm:id=>window.opened=id});
    },{num,mode});
    const action=k=>page.locator('[data-atl="'+k+'"]');
    const metrics=()=>page.locator('.atl-metrics').innerText();
    if(process.env.LAB_PREVIEW){
      const [num,mode,width,theme]=process.env.LAB_PREVIEW.split('/');
      await mount(+num,mode);
      if(theme==='dark')await page.evaluate(()=>document.documentElement.dataset.theme='dark');
      await page.setViewportSize({width:+width||980,height:960});
      console.log((await page.screenshot({fullPage:true,type:'jpeg',quality:75})).toString('base64'));return;
    }
    for(let n=1;n<=12;n++){
      await mount(n);
      assert.equal(await page.locator('.atl-figures svg').count(),2);
      assert.equal(await page.locator('.atl-metrics dd').count(),3);
      assert.ok(await page.locator('details[open]').count());
      assert.equal(await page.locator('.atl-figures svg[data-atl-scene="perspective"]').count(),2);
      const viewer=page.locator('.atl-orbit').first();
      const chart=viewer.locator('svg');
      const viewButton=k=>page.locator('[data-atl-view="'+k+'"]');
      const before=await metrics();
      await viewer.press('ArrowRight');
      assert.equal(await chart.getAttribute('data-yaw'),'40');
      await viewer.press('+');assert.equal(await chart.getAttribute('data-zoom'),'1.2');
      await viewButton('out').click();assert.equal(await chart.getAttribute('data-zoom'),'1');
      await viewButton('home').click();assert.equal(await chart.getAttribute('data-yaw'),'28');
      const alpha=page.locator('[data-atl-alpha]');
      await alpha.press('ArrowLeft');assert.equal(await page.evaluate(()=>window.settings.camera.opacity),.71);
      assert.equal(await metrics(),before);
      await page.locator('.atl-data summary').click();await page.locator('.atl-data tbody tr').first().waitFor({timeout:3000});
      if(await page.locator('[data-atl-page="next"]').isEnabled()){
        await page.locator('[data-atl-page="next"]').click();
        assert.equal(await page.locator('.atl-pager input').inputValue(),'2');
      }
      for(const chart of ['1','2']){
        await page.locator('.atl-rowsel').selectOption(chart);
        assert.ok(await page.locator('.atl-data tbody tr').count(),'missing plot table for '+n);
      }
      await page.locator('.atl-data summary').click();
      const state0=await page.evaluate(()=>window.settings);
      await page.locator('input[type="range"]').first().press('ArrowRight');
      assert.notDeepEqual(await page.evaluate(()=>window.settings),state0);
      await action('reset').click();assert.equal(await metrics(),before);
      await action('term').click();assert.ok(await page.evaluate(()=>window.opened));
      if(await action('play').count()){
        await action('play').click();assert.equal(await action('play').innerText(),'Pause');
        await action('play').click();await action('forward').click();
        assert.notDeepEqual(await page.evaluate(()=>window.settings),state0);
        await action('back').click();assert.equal(await metrics(),before);
      }
      const issues=await page.evaluate(n=>{
        const w=window.AtlasLab,issues=[];
        for(const setting of ['min','max','value']){
          const s=w.defaults(n,'explore');
          w.controls(n,'explore').forEach(c=>{s[c.key]=c.choices?c.value:c[setting];});
          const svg=w.figure(n,s,w.compute(n,s));
          if(svg.includes('NaN')||svg.includes('Infinity')||new DOMParser().parseFromString(svg,'image/svg+xml').querySelector('parsererror'))issues.push('bad SVG '+n);
        }
        return issues;
      },n);assert.deepEqual(issues,[]);
      for(const width of [355,900]){
        await page.setViewportSize({width,height:940});
        const widthError=await page.evaluate(()=>document.body.scrollWidth-innerWidth);
        assert.ok(widthError<=1,'horizontal overflow in lab '+n+' at '+width);
      }
      if([1,3,8].includes(n)){
        await action('archive').click();
        assert.equal(await page.evaluate(()=>window.settings.mode),'archive');
        await page.locator('select').first().selectOption({index:1});
        if(n===3){
          await page.locator('select').first().selectOption('one');
          await page.locator('input[type=range]').first().press('ArrowRight');
          assert.equal(await page.evaluate(()=>window.settings.rep),2);
        }
        if(n===8){
          await page.locator('select').first().selectOption('proxy_bias');
          assert.ok((await metrics()).includes('14.76%'));
        }
      }
      console.log('PASS offline lab '+n);
    }
    await mount(1,'archive');
    const view=page.locator('.atl-orbit').first();
    await view.scrollIntoViewIfNeeded();
    const box=await view.boundingBox(),x=box.x+box.width/2,y=box.y+box.height/2;
    await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+55,y+20,{steps:4});await page.mouse.up();
    assert.ok((await page.evaluate(()=>window.settings.camera.yaw))>35);
    await page.mouse.wheel(0,-100);
    await page.waitForFunction(()=>window.settings.camera.zoom>1.1);
    await view.press('Home');
    const cdp=await page.context().newCDPSession(page);
    const touch=(type,d)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints:d?[{x:x-d,y,id:1},{x:x+d,y,id:2}]:[]});
    await touch('touchStart',22);await touch('touchMove',38);await touch('touchEnd',0);
    await page.waitForFunction(()=>window.settings.camera.zoom>1.4);
    const savedZoom=await page.evaluate(()=>window.settings.camera.zoom);
    console.log("PASS orbit, keyboard, wheel, pinch, opacity, numerical tables and linked zoom");
    const download=async key=>{
      const wait=page.waitForEvent('download',{timeout:10000});
      await action(key).click();
      const f=await wait,stream=await f.createReadStream(),parts=[];
      for await(const part of stream)parts.push(part);
      return Buffer.concat(parts);
    };
    const json=await download('json');assert.equal(JSON.parse(json).lab,1);
    assert.ok((await download('csv')).toString().includes('future_fast_ml'));
    assert.ok((await download('svg')).toString().includes('51.504'));
    await action('explore').click();
    assert.equal((await download('png')).toString('ascii',1,4),'PNG');
    const file=page.locator('input[type=file]');
    await file.setInputFiles({name:'one.json',mimeType:'application/json',buffer:json});
    await page.waitForFunction(()=>window.settings.mode==='archive');
    assert.equal(await page.evaluate(()=>window.settings.camera.zoom),savedZoom);
    await file.setInputFiles({name:'bad.json',mimeType:'application/json',buffer:Buffer.from('{"mode":"<script>"}')});
    await page.waitForFunction(()=>document.querySelector('.atl-status').textContent.includes('unchanged'));
    assert.equal(await page.evaluate(()=>window.settings.mode),'archive');
    await page.evaluate(()=>window.labDispose());
    assert.equal(await page.locator('.atl-lab').count(),0);
    assert.deepEqual(errors,[]);
    console.log("PASS JSON round trip, malformed input, CSV/SVG/PNG exports, cleanup, zero network requests");
  }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exitCode=1;});
