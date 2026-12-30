/* Run against the assembled artifact. Requires Playwright and a local Chrome installation.
   node tests/integration.cjs [path/to/index.html] [--report]
   The test uses an ephemeral profile. It never navigates to cited external sources. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');
const root = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const file = path.resolve(args.find(x => x !== '--report') || path.join(root, 'index.html'));
const fileURL = pathToFileURL(file).href;
const checks = [], faults = [], remote = [];
const compact = s => String(s).replace(/\s+/g,' ').slice(0,600);
const run = async (label, f) => {
  try {
    const note = await f();
    checks.push({label,ok:true,note:note || ''});
    console.log('PASS',label,note || '');
  } catch (e) {
    checks.push({label,ok:false,note:compact(e.message)});
    console.error('FAIL', label, String(e.stack).slice(0,1000));
  }
};
(async () => {
  assert.ok(fs.statSync(file).isFile());
  const browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome',headless:true,
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  const chrome = browser.version();
  try {
    const ctx = await browser.newContext({offline:true, acceptDownloads:true,
      viewport:{width:1440,height:960},serviceWorkers:'block',reducedMotion:'reduce'});
    await ctx.route(/^https?:/, r => {remote.push(r.request().url());return r.abort()});
    // Observe route completion after the application has installed its own router.
    await ctx.addInitScript(()=>addEventListener('DOMContentLoaded',()=>{
      window.__testRenderedRoute=location.hash;
      addEventListener('hashchange',()=>{window.__testRenderedRoute=location.hash});
    }));
    const p = await ctx.newPage();
    p.on('pageerror', e => faults.push(p.url().split('#').pop()+' '+e.message));
    p.on('console', m => {if(m.type()==='error')faults.push(p.url().split('#').pop()+' '+compact(m.text()))});
    p.setDefaultTimeout(4500);
    const L = s => p.locator(s);
    const btn = k => L('[data-action="'+k+'"]').first();
    const count = async(s,n) => assert.equal(await L(s).count(),n,s);
    const link = async h => {await L('#main a[href="#'+h+'"]').first().click();await hashIs(h)};
    const route = async h => {
      await p.evaluate(h => new Promise(resolve => {
        if(location.hash==='#'+h) return resolve();
        window.addEventListener('hashchange',()=>resolve(),{once:true});
        location.hash=h;
      }),h);
      await p.waitForFunction(h=>location.hash==='#'+h,h);
    };
    const download = async fn => {
      const [d] = await Promise.all([p.waitForEvent('download'),fn()]);
      const data = fs.readFileSync(await d.path());
      assert.ok(data.length>20,d.suggestedFilename()+' empty');return data;
    };
    await p.goto(fileURL+'#dictionary',{timeout:30000});
    await p.evaluate(()=>document.fonts.ready);
    const meta=await p.evaluate(()=>{
      const a=window.ATLAS;
      return {terms:a.terms.length,papers:a.papers.length,methods:a.methods.length,eq:a.equations.length,paths:a.guides.paths.length,
        quizzes:a['visual-questions'].length,pairs:a.guides.pairs.length,extra:a.sources.length,lab:a.teaching.length};
    });
    console.log('Chrome',chrome,meta);
    await run('All dictionary entries, illustrations and evidence links', async()=>{
      const issue = await p.evaluate(async(allScenes)=>{
        const a=window.ATLAS, expected=new Map(a.terms.map(t=>[t.id,t])), ids=Array.from(document.querySelectorAll('#results a.defrow'),x=>x.hash.slice(6));
        const poses=new Set(),errs=[], eqs=new Map(a.equations.map(e=>[e.id,e])), validRef=new Set(a.papers.map(v=>v.key));
        const add=(id,msg)=>errs.push(id+' '+msg);
        if(new Set(ids).size!==expected.size || ids.length!==expected.size) add('dictionary','incomplete inventory');
        // Use the public router synchronously for the exhaustive pass. Normal navigation is tested below.
        for(const [j,id] of ids.entries()) try{
          history.replaceState(null,'','#term/'+id);window.dispatchEvent(new HashChangeEvent('hashchange'));
          const $=s=>document.querySelector('#main '+s), all=s=>Array.from(document.querySelectorAll('#main '+s)),t=expected.get(id);
          if($('h1')?.textContent!==t.term || $('.lede')?.textContent!==t.definition) add(id,'wrong heading or definition');
          if(!$('.termfig figcaption')?.textContent.trim()||!$('#art'))add(id,'missing art');
          const fig=$('#art'), control=$('#diagramValue') || $('.termfig input[type=range]');
          // Let deferred rendering run. A data-layers signal is checked when the renderer publishes it.
          if(fig&&(allScenes||!poses.has(t.domain))){
            poses.add(t.domain);
            await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
            const ready=fig.matches('[data-layers]')?fig:fig.querySelector('[data-layers]');
            if(!ready||!Number.isFinite(+ready.dataset.layers)||+ready.dataset.layers<1||!ready.clientWidth||!ready.clientHeight)add(id,'empty rendered scene');
            else {
              const pixels=ready.getContext('2d').getImageData(0,0,ready.width,ready.height).data;
              let count=0;for(let i=3;i<pixels.length;i+=40)if(pixels[i]>10)count++;
              if(count<15)add(id,'no visible rendered pixels');
            }
          }
          if(fig?.querySelector('[data-scene]')?.dataset.scene!==id)add(id,'term and scene disagree');
          if(control){control.value=j%2?'85':'15';control.dispatchEvent(new Event('input',{bubbles:true}))}
          else add(id,'missing controls');
          if(fig.querySelector('[data-scene]')?.dataset.v!==control?.value)add(id,'unresponsive parameter control');
          if(/\b(NaN|Infinity|undefined)\b/.test(fig.innerHTML))add(id,'invalid graphic');
          const refs=all('.paper [data-action=bib]').map(x=>x.dataset.key);
          if(!refs.length || refs.length!==t.refs.length || t.refs.some(k=>!validRef.has(k)||!refs.includes(k)))add(id,'broken reference');
          if(!$('.surveyref a')?.hash.startsWith('#page='))add(id,'missing survey page');
          if(all('a[href^="#term/"]').some(x=>!expected.has(x.hash.slice(6))))add(id,'broken cross-link');
          if(!$('.termfig a[href^="#lab/"]')||!$('.notes textarea')||!$('[data-action=done]'))add(id,'missing tool');
          const e=eqs.get(id);
          if(e){
            if(!$('.formula math') || $('.formula merror') || all('.symbols button').length!==e.symbols.length)add(id,'invalid MathML or symbols');
            all('.symbols button').at(-1).click();
            if($('.symbol-read').textContent!==e.symbols.at(-1)[1])add(id,'symbol feedback');
          }
          const choices=all('#knowledgecheck [data-choice]'), answer=t.answer||t.definition;
          const matches=choices.filter(x=>x.textContent.slice(1).trim()===answer.trim());
          if(matches.length!==1||choices.length<2)add(id,'nonunique quiz answer');
          else{
            matches[0].click();
            if(!matches[0].classList.contains('right')||!$('#knowledgecheck .feedback b')?.textContent.startsWith('Correct'))add(id,'incorrect feedback');
          }
        }catch(e){add(id,e.message)}
        return {total:errs.length,details:errs.slice(0,20),painted:allScenes?ids.length:poses.size};
      },process.env.ATLAS_ALL_SCENES==='1');
      assert.equal(issue.total,0,JSON.stringify(issue));assert.ok(meta.terms>=347);
      return meta.terms+' mounted entries, figure controls and quiz answers, '+issue.painted+' rendered scenes, '+meta.eq+' interactive equations';
    });

    const setRange = async(sel,v)=>L(sel).first().evaluate((el,val)=>{el.value=val;el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}))},String(v));
    const hashIs=async h=>p.waitForFunction(h=>location.hash==='#'+h && window.__testRenderedRoute===location.hash,h);
    const settle=()=>p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true)))));
    const textOf=async sel=>(await L(sel).first().innerText()).trim();
    await run('Entry camera, transparency, enlargement and exports',async()=>{
      await route('term/fisher-kpp');await settle();
      const pose=async()=>L('#art [data-pose]').getAttribute('data-pose');
      const base=await pose();await L('#art [data-orbit=left]').click();await settle();
      assert.notEqual(await pose(),base);
      await L('#art [data-orbit=reset]').click();await settle();assert.equal(await pose(),base);
      const frame=()=>L('#art canvas').evaluate(e=>e.toDataURL());const initial=await frame();
      await setRange('#art .see-through input',40);await settle();
      assert.equal(await L('#art [data-pose]').getAttribute('data-opacity'),'0.4');
      assert.ok(initial!==await frame(),'Opacity must change exported pixels');
      await btn('enlarge').click();await L('#dialog [data-layers]').waitFor();await p.keyboard.press('Escape');
      const png=await download(()=>btn('png').click());assert.equal(png.subarray(1,4).toString(),'PNG');
      const svg=await download(()=>btn('svg').click());assert.match(svg.toString(),/<svg/);
      return 'Camera reset, 40% opacity, enlarged scene and two offline image downloads';
    });
    await run('Dictionary filters and keyboard search',async()=>{
      await route('dictionary');await count('#results .defrow',meta.terms);
      const n=await p.evaluate(()=>window.ATLAS.terms.filter(t=>t.domain===7&&t.tier===1).length);
      await L('#domain').selectOption('7');await L('#tier').selectOption('1');await count('#results .defrow',n);
      await btn('clear').click();await L('#alphabet [data-letter=F]').click();
      assert.ok(await L('#results strong').evaluateAll(a=>a.length>0&&a.every(x=>/^F/i.test(x.textContent))));
      await L('#lookup').fill('zzabsent99');await count('#results .empty',1);
      await L('#lookup').fill('Fisher');await count('#results a[href="#term/fisher-kpp"]',1);
      await btn('clear').click();await count('#results .defrow',meta.terms);
      await p.keyboard.press('/');await L('#dialog input').fill('EnKF');await p.keyboard.press('Enter');await hashIs('term/ensemble-kalman-filter');
      await p.keyboard.press('Control+k');await L('#dialog input').fill('MRI');await p.keyboard.press('ArrowDown');assert.equal(await p.evaluate(()=>document.activeElement?.hash),'#term/mri');await p.keyboard.press('Enter');await hashIs('term/mri');
      return 'Domain, depth, letter, no match, reset, / and Ctrl+K';
    });
    await run('Research frameworks and six benchmark tasks',async()=>{
      await route('framework');await count('.benchmark details',6);await count('[data-code]',17);
      const checks=await p.evaluate(()=>{
        const errors=[],A=window.ATLAS;
        for(const b of document.querySelectorAll('[data-code]')){
          document.querySelector('[data-action=resetfilters]').click();
          b.click();const {code,field}=b.dataset;
          const n=A.papers.filter(p=>(field==='capability'?'L':'')+p[field]===code).length;
          if(n!==+b.querySelector('b').textContent||n!==document.querySelectorAll('#refs>.paper').length)errors.push(code);
        }return errors;
      });
      assert.deepEqual(checks,[]);
      await btn('resetfilters').click();await L('#role').selectOption('core');await L('#capability').selectOption('L4');await L('#design_code').selectOption('E4');
      const n=await p.evaluate(()=>ATLAS.papers.filter(p=>p.role==='core'&&p.capability==='4'&&p.design_code==='E4').length);
      await count('#refs>.paper',n);return '17 code counts checked against embedded study records, plus combined filters';
    });
    await run('Evidence, computational methods and source exports', async()=>{
      await route('references');await count('#refs>.paper',155);assert.equal(meta.methods,49);
      const issues=await p.evaluate(()=>{
        const errs=[],A=window.ATLAS;
        for(const d of document.querySelectorAll('#refs>.paper')){
          const key=d.querySelector('[data-key]')?.dataset.key,a=A.papers.find(x=>x.key===key),m=A.methods.find(x=>x.key===key);
          if(!a || !d.textContent.includes(a.finding)||!d.textContent.includes(a.limitation)||!A.bib[key]?.includes('{'+key+','))errs.push(key+' evidence');
          if(Boolean(m)!==Boolean(d.querySelector('details')))errs.push(key+' methods');
        }return errs;
      });assert.deepEqual(issues,[]);
      await L('#role').selectOption('core');await count('#refs>.paper',meta.methods);
      await L('#sort').selectOption('early');await L('#papersearch').fill('PREDICT-GBM');
      assert.ok(await L('#refs>.paper').count()>0);await L('#refs>.paper>summary').first().click();
      assert.ok((await download(()=>btn('bib').click())).toString().includes('@'));
      assert.ok((await download(()=>btn('exportbib').click())).toString().includes('compPredict'));
      assert.ok((await download(()=>btn('exportcsv').click())).toString().includes('PREDICT-GBM'));
      await L('#papersearch').fill('zzabsent99');assert.ok(await btn('exportcsv').isDisabled());
      await btn('resetfilters').click();await count('#refs>.paper',meta.papers);
      for(const [tab,sel,n] of [['datasets','.paper',12],['trials','.paper',20],['added','.resource',meta.extra]]){
        await link('references/'+tab);await count('#collection '+sel,n);
      }
      return '155 studies, 49 method records, 12 datasets, 20 trial links and '+meta.extra+' background sources';
    });
    await run('Equation index, unit lookups and acronyms',async()=>{
      await route('notation');await count('#notation math',meta.eq);await count('#notation merror',0);
      await link('notation/symbols');const n=await p.evaluate(()=>ATLAS.equations.reduce((c,e)=>c+e.symbols.length,0));
      await count('#notation .defrow',n);await L('#symbolquery').fill('mm²');assert.ok(await L('#notation .defrow').count()>2);
      await link('notation/acronyms');await L('#symbolquery').fill('ADC');assert.ok(await L('#notation a[href="#term/adc"]').count());
      return meta.eq+' MathML formulas, '+n+' symbol definitions';
    });
    await run('Curated and custom comparisons',async()=>{
      await route('compare');await count('#pair option',meta.pairs+1);
      await L('#pair').selectOption('1');await hashIs('compare/radiomics/radiogenomics');
      await count('.compare-body h2',2);await count('.compare-body .compart',2);
      await setRange('#sync',78);assert.equal(await textOf('.shared output'),'78%');
      await L('#first').selectOption('fisher-kpp');await hashIs('compare/fisher-kpp/radiogenomics');
      await L('#second').selectOption('cell-flux');await hashIs('compare/fisher-kpp/cell-flux');
      await count('.compare-body h2 a[href="#term/cell-flux"]',1);return meta.pairs+' presets, linked controls, arbitrary term pairing';
    });
    await run('3D graph navigation, filters and camera',async()=>{
      await route('graph/digital-twin');await L('#graphmap').waitFor();
      const incomplete=await p.evaluate(()=>{
        const misses=[], ids=ATLAS.terms.map(t=>t.id);
        for(const id of ids){
          history.replaceState(null,'','#graph/'+id);window.dispatchEvent(new HashChangeEvent('hashchange'));
          const list=Array.from(document.querySelectorAll('#neighborlist a'));
          if(!list.length||!document.querySelector('#graphmap')?.childElementCount||list.some(a=>!ids.includes(a.hash.slice(7))))misses.push(id);
        }
        return misses;
      });assert.deepEqual(incomplete,[]);await route('graph/digital-twin');
      const n=await L('#neighborlist a').count();assert.ok(n>1);
      await L('#rel').selectOption({index:1});const m=await L('#neighborlist a').count();assert.ok(m>0&&m<=n);
      await L('#rel').selectOption({index:0});
      const cam=()=>textOf('#kgCamera');const init=await cam();
      await L('#graphmap').press('ArrowRight');await settle();assert.notEqual(await cam(),init);
      await L('#graphmap').press('+');await settle();assert.match(await cam(),/120%/);
      await btn('reset').click();await settle();assert.equal(await cam(),init);
      await btn('global').click();await settle();assert.ok((await textOf('#kgCount')).includes(String(meta.terms)));
      await setRange('#kgOpacity',35);await L('#graphmap').scrollIntoViewIfNeeded();
      const b=await L('#graphmap').boundingBox(),x=b.x+.4*b.width,y=b.y+.4*b.height;
      await p.mouse.move(x,y);await p.mouse.down();await p.mouse.move(x+55,y+34,{steps:5});await p.mouse.up();await settle();
      const dragged=await cam();assert.notEqual(dragged,init);
      await p.mouse.wheel(0,-120);await p.waitForFunction(d=>document.querySelector('#kgCamera').textContent!==d,dragged);
      await btn('global').click();
      await btn('reset').click();await settle();
      const s=await ctx.newCDPSession(p);
      const touch=async(type,w)=>s.send('Input.dispatchTouchEvent',{type,touchPoints:w?[{x:x-w,y,id:0},{x:x+w,y,id:1}]:[]});
      try{
        await touch('touchStart',24);await touch('touchMove',42);await touch('touchMove',54);await touch('touchEnd',0);
        await p.waitForFunction(()=>parseInt(document.querySelector('#kgCamera').textContent)>110);
      }finally{await s.detach()}
      const item=L('#neighborlist a').first(),next=(await item.getAttribute('href')).slice(1);
      await item.click();await hashIs(next);assert.equal(await L('#graph-center').inputValue(),next.slice(6));
      await L('#graph-center').selectOption('voxel');await hashIs('graph/voxel');
      return meta.terms+' connected local graphs, global view, recentering, pointer drag, synthetic pinch, wheel, arrows, zoom, reset and opacity';
    });

    await run('Learning paths, assessments and feedback',async()=>{
      await route('paths');await count('.pathrow',8);
      const data=await p.evaluate(()=>ATLAS.guides.paths.map(v=>v.ids.length));
      for(const [i,n] of data.entries()){
        await route('paths/'+i);await count('.step [data-done]',n);await count('#main .btn[href^="#lab/"]',1);
      }
      await route('paths/0');await L('.step [data-done]').first().check();await route('paths');
      assert.equal(await L('.pathrow progress').first().getAttribute('value'),'1');
      await route('practice/path/0');
      const result=await p.evaluate(()=>{
        const ids=ATLAS.guides.paths[0].ids;
        for(const [j,id] of ids.entries()){
          const t=ATLAS.terms.find(x=>x.id===id),q=document.querySelector('#question');
          const correct=t.answer||t.definition;
          const expected=j>0;
          const choice=Array.from(q.querySelectorAll('[data-choice]')).find(x=>(x.textContent.slice(1).trim()===correct.trim())===expected);
          if(!choice)throw Error('Missing answer for '+id);
          choice.click();
          if(!choice.classList.contains(expected?'right':'wrong')||q.querySelectorAll('.right').length!==1)throw Error('Incorrect feedback for '+id);
          q.querySelector('.advance').click();
        }return document.querySelector('#question').textContent;
      });
      assert.ok(result.includes((data[0]-1)+' of '+data[0]+' correct'));
      await route('paths/0');assert.ok((await textOf('#main')).includes('Last score '+(data[0]-1)+'/'+data[0]));
      await route('practice');await count('.pathrow',5);
      for(const mode of ['terms','math','visual','lab']){
        await route('practice/'+mode);await L('#question [data-choice]').first().click();await count('#question .right',1);
        assert.ok((await textOf('#question .feedback')).length>15);await L('#question .advance').click();
        assert.match(await textOf('#session'),/1 of 10 completed/);
      }
      await route('practice/flash/fisher-kpp');assert.equal(await L('#back').isVisible(),false);
      await btn('reveal').click();assert.ok(await L('#back').isVisible());await btn('due7').click();
      return 'All eight paths, one scored assessment, incorrect and correct feedback, four practice modes and a scheduled card';
    });
    await run('Bookmarks, local notes and portable progress',async()=>{
      await route('term/fisher-kpp');
      const note='Compare the 40-day forecasts <now> & later.';
      await btn('save').click();await btn('done').click();await L('.notes summary').click();await L('.notes textarea').fill(note);
      await p.reload();assert.equal(await L('.notes textarea').inputValue(),note);
      assert.match(await btn('save').innerText(),/Saved/);assert.match(await btn('done').innerText(),/Completed/);
      await btn('library').click();await hashIs('library');assert.ok((await textOf('.library')).includes(note));
      const data=await download(()=>btn('backup').click()),packet=JSON.parse(data);
      assert.equal(packet.version,1);const s=packet.state;assert.equal(s.notes['fisher-kpp'],note);
      assert.ok(['history','marks','done'].every(k=>s[k].includes('fisher-kpp')));
      assert.equal(s.review['fisher-kpp'].interval,7);assert.ok(s.scores[0]);assert.ok(Object.keys(s.answers).length>5);
      await L('#upload').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{"version":1,"state":{"marks":["not-a-term"]}}')});
      await p.waitForFunction(()=>document.querySelector('#upload-status').textContent.length>0);
      assert.ok((await textOf('.library')).includes(note));
      // Remove only this disposable context's local progress before exercising the import.
      await p.evaluate(()=>localStorage.removeItem('neuroatlas.en.v1'));await p.reload();
      assert.ok(!(await textOf('.library')).includes(note));
      await L('#upload').setInputFiles({name:'progress.json',mimeType:'application/json',buffer:data});
      await p.waitForFunction(n=>document.querySelector('.library').textContent.includes(n),note);
      await p.reload();assert.ok((await textOf('.library')).includes(note));
      return 'Reload, JSON backup, rejected malformed import and clean-profile restoration';
    });
    await run('Theme, modes, keyboard and accessibility preferences',async()=>{
      await route('term/fisher-kpp');await btn('theme').click();
      assert.equal(await L('html').getAttribute('data-theme'),'dark');
      const mode=async value=>{await btn('settings').click();await L('#mode').selectOption({label:value});await btn('apply').click()};
      await btn('settings').click();await L('#mode').selectOption({label:'Research'});await setRange('#scale',110);
      await L('#contrast').check();await L('#reduced').check();await btn('apply').click();await p.reload();
      assert.ok(await p.evaluate(()=>['research','contrast','reduced'].every(x=>document.body.classList.contains(x))&&document.documentElement.style.fontSize==='110%'));
      await count('.formula details[open]',1);
      await mode('Teaching');await p.keyboard.press('ArrowRight');await p.waitForFunction(()=>location.hash!=='#term/fisher-kpp');await p.keyboard.press('ArrowLeft');await hashIs('term/fisher-kpp');
      await mode('Reading');await count('.mobilefig .termfig',1);await btn('standard').click();
      await btn('settings').click();await setRange('#scale',100);await L('#contrast').uncheck();await btn('apply').click();await btn('theme').click();
      return 'Dark theme, display size, contrast, reduced motion and all four modes';
    });
    await run('Twelve interactive laboratories',async()=>{
      await route('lab');await count('.lablist a',12);
      for(let n=1;n<=12;n++){
        await route('lab/'+n);await count('#predictions .qbox',3);
        assert.equal(await L('#labpick').inputValue(),String(n-1));
        await count('#labhost .atl-metrics dd',3);
        if(await L('#labhost [data-atl=explore]').count())await L('#labhost [data-atl=explore]').click();
        const control=L('#labhost .atl-controls input[type=range]:enabled:visible').first();
        await control.waitFor({state:'visible'});
        const value=await control.inputValue();
        await control.press(+value===+(await control.getAttribute('max'))?'ArrowLeft':'ArrowRight');
        assert.notEqual(await control.inputValue(),value,'unresponsive laboratory '+n);
      }
      await L('#labpick').selectOption('0');await hashIs('lab/1');await L('#pred summary').click();
      await L('#predictions [data-choice]').first().click();await count('#predictions .right',1);
      return 'Each lab opened with three prompts and live parameter controls';
    });

    await run('Anatomy display, camera and linked measurements',async()=>{
      await route('home');await L('.openviewer').click();await hashIs('anatomy');
      await count('#viewer3 #brain',1);await count('.layerrow',15);await count('.presets button',6);
      const pose=async()=>L('#brain').getAttribute('data-pose');
      const changed=async prev=>p.waitForFunction(s=>document.querySelector('#brain')?.dataset.pose!==s,prev);
      await p.waitForFunction(()=>+document.querySelector('#brain')?.dataset.layers>0);const init=await pose();
      await L('#brain').press('ArrowRight');await changed(init);const rotated=await pose();await L('#brain').press('+');await changed(rotated);
      await L('#brain').press('Home');await p.waitForFunction(s=>document.querySelector('#brain').dataset.pose===s,init);
      await btn('cam2').click();await changed(init);await btn('move').click();assert.match(await textOf('#camhint'),/pan/);
      await btn('move').click();
      const badLayers=await p.evaluate(()=>{
        const issues=[];
        for(const x of document.querySelectorAll('.layerrow [data-vis]')){
          const k=x.dataset.vis,v=document.querySelector('[data-tissue="'+k+'"]');
          for(let i=0;i<2;i++){x.click();if(x.checked===v.disabled)issues.push(k)}
        }
        return issues;
      });assert.deepEqual(badLayers,[]);
      for(let i=0;i<6;i++){
        await btn('preset'+i).click();await settle();
        assert.ok(await L('.presets .active[aria-pressed=true][data-action=preset'+i+']').count());
      }
      await btn('preset3').click();
      assert.equal(await L('[data-vis^=plane]:checked').count(),3);
      await setRange('[data-tissue=plane0]',0);assert.ok(await L('[data-tissue=plane0]').isEnabled());
      await setRange('[data-tissue=plane0]',38);assert.equal(await textOf('[data-tissue=plane0]+output'),'38%');
      await L('[data-vis=plane1]').uncheck();assert.ok(await L('[data-tissue=plane1]').isDisabled());
      await btn('measure').click();const x=Number(await L('#coord0').inputValue());
      await setRange('#coord0',x+5);await p.waitForFunction(()=>document.querySelector('#measures').textContent.includes('Distance 5.0 mm'));
      await btn('clear-measure').click();await setRange('#day',45);assert.equal(await textOf('#dayout'),'45');
      await setRange('#threshold',64);assert.equal(await textOf('#thout'),'0.64');
      await L('#axis').selectOption('2');await setRange('#clip',4);assert.equal(await textOf('#clipout'),'4 mm');
      await p.waitForFunction(()=>!document.querySelector('#measures').textContent.includes('Distance'));
      await btn('preset4').click();await settle();
      assert.ok(await L('[data-vis=volume]').isChecked());
      const image=await download(()=>btn('download').click());assert.equal(image.subarray(1,4).toString(),'PNG');
      await btn('resetall').click();assert.equal(await L('#day').inputValue(),'0');
      return '15 layers, six presets, camera navigation, MRI controls, opacity, 5 mm distance, clipping and PNG export';
    });
    await run('Phone viewport, navigation and layout',async()=>{
      await p.setViewportSize({width:390,height:844});await route('home');await btn('menu').click();
      await L('#dialog [href="#dictionary"]').click();await hashIs('dictionary');
      const overflow=[];
      const pages=['home','dictionary','term/fisher-kpp','term/mri','references','framework','graph/digital-twin','compare/adc/diffusivity','paths/0','practice/math','notation','library','anatomy','lab/1','lab/11','about'];
      for(const key of pages){
        await route(key);await settle();await L('#main h1,#main h2').first().waitFor({state:'attached'});
        const dims=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,document.querySelector('#main')?.textContent.length]);
        if(dims[0]>dims[1]+2 || !dims[2])overflow.push(key+' '+dims.join('/'));
      }
      assert.deepEqual(overflow,[]);return pages.length+' routes at 390 × 844 CSS pixels without document overflow';
    });

    await run('Browser errors and external requests',async()=>{assert.equal(faults.length,0,JSON.stringify(faults.slice(0,4)));assert.equal(remote.length,0,JSON.stringify(remote.slice(0,3)));return 'Zero script errors, console errors or HTTP requests'});
    await ctx.close();
  } finally {await browser.close()}
  const fails=checks.filter(x=>!x.ok);
  if(args.includes('--report')){
    const clean=x=>x.replaceAll('|','/').replaceAll('\n',' ');
    fs.writeFileSync(path.join(root,'documentation/browser-checks.md'),[
      '# Offline browser checks','',
      'The test opened the assembled '+path.basename(file)+' directly in a fresh Chrome '+chrome+' profile under Playwright. Network access was disabled before loading the file. The run used software graphics and disposable browser storage.','',
      '**'+(checks.length-fails.length)+' of '+checks.length+' checks passed.**','',
      '| Area | Result | Observation |','| --- | --- | --- |',
      ...checks.map(c=>'| '+clean(c.label)+' | '+(c.ok?'Pass':'Fail')+' | '+clean(c.note)+' |'),
      '','## Reproduce','',
      'With Chrome and Playwright installed, run `node tests/integration.cjs --report` from the visual-encyclopedia directory. The optional report flag refreshes this file. Set `ATLAS_ALL_SCENES=1` to wait for every individual scene to paint instead of sampling one per domain.','',
      'The full dictionary pass uses the public hash router. Interaction checks use the assembled page and its controls. An offline run cannot verify external web destinations. The checks cover interface behavior and content linkage, and leave scientific review and physical-device testing to separate evaluations.',''
    ].join('\n'));
  }
  if(fails.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1});
