/* Run from visual-encyclopedia with node tests/labs-numerics.cjs. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const archive={};
for(const name of ['clock','threshold','summary','verification','support','quadrature','contrasts']){
  const rows=fs.readFileSync('../experiments/'+name+'.csv','utf8').trim().split(/\r?\n/).map(x=>x.split(','));
  const keys=rows.shift();
  archive[name]=rows.map(r=>Object.fromEntries(keys.map((k,i)=>[k,r[i]])));
}
const window={ATLAS:{experiments:archive}};
vm.runInNewContext(fs.readFileSync('source/labs.js','utf8'),{window});
const {numeric:m,compute,defaults,restore}=window.AtlasLab;
function near(actual,expected,tol=1e-8){
  assert.ok(Number.isFinite(actual)&&Math.abs(actual-expected)<=tol,actual+' vs '+expected+' within '+tol);
}
function range(x){return [Math.min(...x),Math.max(...x)];}
function test(label,fn){fn();console.log('PASS',label);}
test('1. Conservative diffusion, logistic solution, identity and stable bounds',()=>{
  const base=m.growth(.2,0,0),diff=m.growth(.2,0,40);
  near(m.sum(base.u),m.sum(diff.u),1e-8);
  const a=m.growth(0,.05,30),c=base.u[base.u.length>>1];
  near(a.u[a.u.length>>1],1/(1+(1/c-1)*Math.exp(-1.5)),.003);
  const [lo,hi]=range(m.growth(.3,.10,100).u);assert.ok(lo>=0&&hi<=1);
  near(m.growth(0,0,30).u[300],base.u[300]);
});
test('2. Tensor grid conserves mass and matches analytical second moments',()=>{
  const x=m.tensor(.2,.05,45,20),s=m.tensor(.2,.2,0,30),t=m.tensor(.2,.2,60,30);
  near(x.xy,3,.02);near(x.xx-x.yy,0,.01);near(x.mass,1,1e-8);
  near(x.xx,14,.02);near(s.xx,t.xx,.001);near(s.xy,0,1e-8);
  near(m.tensor(.2,.05,0,0).xx,9,.001);
});
test('3. Observation operator identity, noise seed and nested contours',()=>{
  const a=m.observe(0,0,.5,1),b=m.observe(1,.08,.2,7),c=m.observe(1,.08,.8,7);
  near(a.dice,1);near(a.area,a.trueArea);
  assert.ok(b.area>=c.area);near(b.signal[160],c.signal[160]);
  assert.notEqual(b.signal[160],m.observe(1,.08,.8,8).signal[160]);
});
test('4. Circle curvature, circumference and scale attenuation',()=>{
  const a=m.curve(15,0,4,.9);
  near(a.length,30*Math.PI,.002);near(a.curvature[15],1/15);
  assert.ok(m.curve(15,3,8,.35).length<m.curve(15,3,8,0).length);
});
test('5. Displacement identity, Jacobian finite differences and fold warning',()=>{
  const a=m.warp(13,5,0,9);near(a.x,13);near(a.jac,1);
  const h=1e-4,w=(x,y)=>m.warp(x,y,5,11),u=w(8+h,4),v=w(8-h,4),p=w(8,4+h),q=w(8,4-h);
  near(((u.x-v.x)*(p.y-q.y)-(u.y-v.y)*(p.x-q.x))/(4*h*h),w(8,4).jac,1e-7);
  assert.ok(m.warp(10,0,18,6).jac<0);
});
test('6. Time rescaling preserves a front at baseline, a dated interval separates it',()=>{
  for(const a of [.5,1,1.8,2.4]){
    near(m.objective(a,60/a,0),0,1e-10);
    if(a!==1) assert.ok(m.objective(a,60/a,28)>0);
  }
  assert.ok(m.objective(1,80,0)>0);
});
test('7. Gaussian quadrature against a conjugate solution',()=>{
  const a=m.posterior(.12,.04,.22,.03);
  near(a.mean,.184,1e-6);near(a.sd,.024,1e-6);near(m.sum(a.weights),1,1e-10);
  near(m.posterior(.12,.04,.2,1e6).mean,.12,1e-5);
});
test('8. Proxy precision and misspecification',()=>{
  const a=m.proxy(.4,.2,.35,1),b=m.proxy(.4,.2,.35,-1);
  near(a.mu,.4*.35**2/(.35**2+.2**2));near(a.mu,-b.mu);near(a.sd,b.sd);
  near(m.proxy(.4,1e7,.35,1).mu,0);near(m.proxy(.4,.2,.35,0).sd,.35);
});
test('9. Homogeneous field and selection of spatially distinct biopsies',()=>{
  const a=m.biopsy(0,0,5,0),b=m.biopsy(-12,0,2,.8),c=m.biopsy(12,0,2,.8);
  near(a.local,a.whole);assert.ok(c.local>b.local);
  assert.equal(m.biopsy(30,30,1,.8).local,null);
});
test('10. LQ single fraction, zero dose, and beta-free invariance',()=>{
  near(m.survival(.3,.03,2,1),Math.exp(-.72));near(m.survival(.2,.03,0,9),1);
  near(m.survival(.3,0,2,10),m.survival(.3,0,4,5));
});
test('11. Matched volumes, identity and missed disease',()=>{
  const a=m.targets(4,0,0,60),b=m.targets(4,9,65,60);
  near(a.geoN,a.modelN);near(b.geoN,b.modelN);
  near(a.geoCoverage,a.modelCoverage);assert.ok(b.modelCoverage<1);
  assert.ok(m.targets(0,0,0,60).geoCoverage<1);
});
test('12. Sequential Bayes precision, no future information and no-op observations',()=>{
  const a=m.update([10,14,1000],1,2,0,0),b=m.update([10,14,-1000],1,2,0,0);
  near(a.post,12);near(a.var,2);near(a.post,b.post);near(a.next,b.next);
  near(m.update([10,10],1,2,0,0).post,10);
});
test('Survey archive readouts and row counts',()=>{
  assert.equal(archive.threshold.length,99);
  assert.equal(archive.summary.length,28);
  const averaged=compute(3,{...defaults(3),run:'average'});
  assert.equal(averaged.rows.length,96);
  for(let rep=1;rep<=32;rep++){
    const run=compute(3,{...defaults(3),run:'one',rep});
    assert.equal(run.rows.length,3);assert.ok(run.rows.every(x=>+x.replicate===rep-1));
  }
  for(const config of ['reference','radius_noise','proxy_bias','future_drift']){
    for(const measure of ['speed','dice','forecast_cover','cover']){
      const s={...defaults(8),config,measure},r=compute(8,s);
      assert.equal(r.rows.length,7);
      assert.ok(!/NaN|Infinity|undefined/.test(window.AtlasLab.figure(8,s,r)));
    }
  }
  const a=compute(1,defaults(1));
  assert.deepEqual(Array.from(a.values,v=>v[1]),['5.992 mL','19.840 mL','51.504 mL']);
  const c=compute(3,defaults(3));assert.ok(JSON.stringify(c.values).includes('606'));
  const g=compute(8,defaults(8));assert.ok(JSON.stringify(g.values).includes('10.08'));
  assert.ok(JSON.stringify(g.values).includes('13.90'));
  assert.ok(JSON.stringify(compute(8,{...defaults(8),config:'proxy_bias'}).values).includes('14.76'));
});
test('Control ranges, numeric exports and strict parameter restoration',()=>{
  for(let n=1;n<=12;n++){
    const s=defaults(n,'explore');
    for(const mode of ['min','max','value']){
      const p=Object.fromEntries(window.AtlasLab.controls(n,'explore').map(c=>[c.key,c.choices?c.value:c[mode]]));
      const r=compute(n,{...s,...p});assert.equal(r.panels.length,2);
      assert.ok(r.rows.length>0&&r.rows.every(row=>Object.values(row).every(v=>typeof v!=='number'||Number.isFinite(v))));
    }
    const a=restore(n,{schema:'atlas-lab/1',lab:n,state:s});
    assert.equal(JSON.stringify(a),JSON.stringify(s));
    assert.throws(()=>restore(n,{schema:'atlas-lab/1',lab:n+1,state:s}));
    assert.throws(()=>restore(n,{schema:'atlas-lab/1',lab:n,state:{...s,['unknown']:'<script>'}}));
  }
});
test('Perspective, magnification and distinct 3D views of unchanged values',()=>{
  const {baseCamera,perspective,figure}=window.AtlasLab;
  const cam={...baseCamera,yaw:0,tilt:20},P=perspective(cam,1,1,1).project;
  const span=y=>P(1,y,.5)[0]-P(-1,y,.5)[0];
  assert.ok(span(-1)>span(1),'near section must be wider');
  near(P(0,0,.5)[0],228);
  const large=perspective({...cam,zoom:2},1,1,1).project;
  near(large(1,0,.5)[0]-large(-1,0,.5)[0],2*span(0));
  for(let n=1;n<=12;n++){
    for(const mode of [1,3,8].includes(n)?['archive','explore']:['explore']){
      const s=defaults(n,mode),r=compute(n,s),f=figure(n,s,r);
      const alt=restore(n,{...s,camera:{...cam,yaw:115,tilt:49,opacity:.43}});
      const g=figure(n,alt,r);
      assert.equal((g.match(/data-atl-scene="perspective"/g)||[]).length,2);
      assert.ok(g.includes('fill-opacity=')&&!g.includes('<image'));
      assert.ok(!/NaN|Infinity|undefined/.test(f+g),'finite projection in '+n+' '+mode);
      for(const panel of r.panels){
        const rows=window.AtlasLab.panelRows(panel);
        assert.ok(rows.length&&rows.every(row=>Object.values(row).every(v=>typeof v!=='number'||Number.isFinite(v))));
      }
      const geometry=x=>Array.from(x.matchAll(/<path d="([^"]+)"/g),v=>v[1]).join('');
      assert.notEqual(geometry(f),geometry(g),'camera changes projected coordinates in '+n);
      assert.equal(JSON.stringify(compute(n,alt).values),JSON.stringify(r.values));
      assert.throws(()=>restore(n,{...s,camera:{...cam,zoom:-1}}));
      assert.throws(()=>restore(n,{...s,camera:{...cam,yaw:'bad'}}));
      assert.throws(()=>restore(n,{...s,camera:{...cam,extra:4}}));
    }
  }
});
