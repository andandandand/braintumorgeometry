/* The atlas labs run offline. The numerical kernels below have no DOM dependencies. */
(function (host) {
  'use strict';
  const N=65, H=32, PI=Math.PI, V=5*Math.sqrt(.08*.05/6);
  const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
  const sum=a=>a.reduce((s,v)=>s+v,0);
  const field=fn=>Float64Array.from({length:N*N},(_,i)=>fn(i%N-H,Math.floor(i/N)-H,i));
  const clamp=(a,b,c)=>Math.max(b,Math.min(c,a));
  const fix=(n,d=2)=>Number(n).toFixed(d).replace(/^-0\.00$/,'0.00');
  const pct=(x,d=1)=>fix(100*x,d)+'%';
  const stats=a=>[Math.min(...a),Math.max(...a)];
  const range=(a,b,n)=>seq(n,i=>a+(b-a)*i/(n-1));
  const seedNormal=seed=>{
    let x=seed>>>0;
    const u=()=>((x=(Math.imul(x,1664525)+1013904223)>>>0)+.5)/4294967296;
    return ()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*PI*u());
  };
  // Symmetric face and diagonal conductances, with reflecting exterior edges.
  function propagate(initial,xx,yy,xy,rho,days){
    const c=Math.abs(xy),a=xx-c,b=yy-c,diag=xy>0?1:-1;
    if(Math.min(a,b)<-1e-12||rho<0||days<0) throw Error('Tensor outside the positive stencil range.');
    const steps=Math.max(1,Math.ceil(days*Math.max(4,2*(a+b+c)+rho))),dt=days/steps;
    let u=initial.slice(),v=new Float64Array(u.length);
    for(let k=0;k<steps;k++){
      for(let y=0;y<N;y++){
        for(let x=0;x<N;x++){
          const i=y*N+x,z=u[i];
          let flow=a*((x?u[i-1]-z:0)+(x<N-1?u[i+1]-z:0))
                  +b*((y?u[i-N]-z:0)+(y<N-1?u[i+N]-z:0));
          if(c){
            if(y<N-1&&x+diag>=0&&x+diag<N) flow+=c*(u[i+N+diag]-z);
            if(y>0&&x-diag>=0&&x-diag<N) flow+=c*(u[i-N-diag]-z);
          }
          v[i]=z+dt*(flow+rho*z*(1-z));
        }
      }
      [u,v]=[v,u];
    }
    return {u,dt,steps,stability:dt*(2*(a+b+c)+rho)};
  }
  function growth(d,rho,days){
    const seed=field((x,y)=>.65*Math.exp(-(x*x+y*y)/32));
    return {...propagate(seed,d,d,0,rho,days),seed};
  }
  function tensor(par,perp,angle,days){
    const theta=angle*PI/180,cos=Math.cos(theta),sin=Math.sin(theta);
    const dxx=par*cos*cos+perp*sin*sin,dyy=par*sin*sin+perp*cos*cos,dxy=(par-perp)*cos*sin;
    const a=field((x,y)=>Math.exp(-(x*x+y*y)/18)),mass0=sum(a);
    const run=propagate(a.map(v=>v/mass0),dxx,dyy,dxy,0,days);
    let xx=0,yy=0,xy=0;
    run.u.forEach((v,i)=>{const x=i%N-H,y=Math.floor(i/N)-H;xx+=v*x*x;yy+=v*y*y;xy+=v*x*y;});
    return {...run,xx,yy,xy,dxx,dyy,dxy,mass:sum(run.u)};
  }
  function blur(u,sd){
    if(!sd)return u.slice();
    const half=Math.ceil(sd*3);
    const k=seq(half*2+1,i=>Math.exp(-((i-half)**2)/(2*sd**2))),norm=sum(k);
    let out=u;
    for(const axis of [0,1]){
      out=field((x,y)=>k.reduce((a,w,j)=>{
        const d=j-half;
        return a+w*out[clamp(y+H+axis*d,0,N-1)*N+clamp(x+H+(1-axis)*d,0,N-1)];
      },0)/norm);
    }
    return out;
  }
  function observe(sd,noise,cutoff,seed){
    const latent=field((x,y)=>1/(1+Math.exp((Math.hypot(x+.25*y,1.3*y)-13-2.2*Math.cos(.32*y))/1.8)));
    const rnd=seedNormal(seed),signal=blur(latent,sd).map(v=>v+noise*rnd());
    const truth=latent.map(v=>+(v>=.5)),mask=signal.map(v=>+(v>=cutoff));
    const area=sum(mask),trueArea=sum(truth),tp=sum(mask.map((v,i)=>v*truth[i]));
    return {latent,signal,truth,mask,area,trueArea,dice:2*tp/(area+trueArea),tp};
  }
  function curve(r,a,k,sigma){
    const amp=a*Math.exp(-.5*(k*sigma)**2),n=360;
    let length=0;
    const curvature=[],shape=seq(n+1,i=>{
      const t=2*PI*i/n,rad=r+amp*Math.cos(k*t),p=-amp*k*Math.sin(k*t),q=-amp*k*k*Math.cos(k*t);
      if(i<n)length+=2*PI*Math.hypot(rad,p)/n;
      curvature.push((rad*rad+2*p*p-rad*q)/(rad*rad+p*p)**1.5);
      return [rad*Math.cos(t),rad*Math.sin(t)];
    });
    return {shape,length,curvature,amp,area:PI*(r*r+.5*amp*amp)};
  }
  function warp(x,y,amplitude,width){
    const v=(x*x+y*y)/(width*width),k=amplitude/width*Math.exp(-.5*v);
    return {x:x*(1+k),y:y*(1+k),jac:(1+k)*(1+k*(1-v))};
  }
  function objective(a,age,interval){
    const discrepancy=t=>V*(a*(age+t)-(60+t));
    return discrepancy(0)**2 + (interval>0?discrepancy(interval)**2:0);
  }
  const gaussian=(x,mean,sd)=>Math.exp(-.5*((x-mean)/sd)**2);
  function posterior(mean,sd,y,noise){
    const grid=range(-.30,.60,901);
    const prior=grid.map(x=>gaussian(x,mean,sd)),like=grid.map(x=>gaussian(x,y,noise));
    const logp=grid.map(x=>-.5*(((x-mean)/sd)**2+((x-y)/noise)**2));
    const max=Math.max(...logp),p=logp.map(z=>Math.exp(z-max)),total=sum(p);
    const weights=p.map(z=>z/total),mu=sum(grid.map((x,i)=>x*weights[i]));
    const variance=sum(grid.map((x,i)=>(x-mu)**2*weights[i]));
    let cum=0;
    const cdf=weights.map(w=>cum+=w);
    return {grid,prior,like,weights,mean:mu,sd:Math.sqrt(variance),
      low:grid[cdf.findIndex(v=>v>=.05)],high:grid[cdf.findIndex(v=>v>=.95)]};
  }
  function proxy(z,noise,prior,link){
    const variance=1/(prior**-2+(link/noise)**2),mu=variance*link*z/noise**2;
    return {mu,sd:Math.sqrt(variance),speed:V*Math.exp(mu+variance/2)};
  }
  function biopsy(cx,cy,radius,contrast){
    let n=0,value=0,all=0,total=0;
    const map=field((x,y)=>{
      if((x/25)**2+(y/20)**2>1)return NaN;
      const v=.5+.5*contrast*Math.tanh((x-3*Math.cos(.24*y))/6);
      all+=v;total++;
      if(Math.hypot(x-cx,y-cy)<=radius){n++;value+=v;}
      return v;
    });
    return {map,local:n?value/n:null,whole:all/total,n,total};
  }
  const survival=(alpha,beta,d,n)=>Math.exp(-n*(alpha*d+beta*d*d));
  function targets(margin,shift,angle,dose){
    const a=angle*PI/180,rad=8+margin;
    // Integer displacement preserves the number of grid cells in the two circles.
    const cx=Math.round(shift*Math.cos(a)),cy=Math.round(shift*Math.sin(a));
    const disease=field((x,y)=>+(((x-5)/10)**2+((y-1)/7)**2<=1));
    const organ=field((x,y)=>+(Math.hypot(x-20,y+3)<=5));
    const plan=(u,v)=>{
      const dist=field((x,y)=>Math.hypot(x-u,y-v)-rad),target=dist.map(z=>+(z<=0));
      const exposure=dist.map(z=>dose*Math.exp(-(Math.max(0,z)**2)/18));
      const hit=sum(target.map((z,i)=>z*disease[i]));
      return {target,exposure,coverage:hit/sum(disease),n:sum(target),
        nearby:sum(exposure.map((z,i)=>z*organ[i]))/sum(organ)};
    };
    const geo=plan(0,0),model=plan(cx,cy);
    return {geo,model,cx,cy,rad,disease,organ,geoN:geo.n,modelN:model.n,
      geoCoverage:geo.coverage,modelCoverage:model.coverage};
  }
  function update(observations,k,sd,process,increment){
    let post=observations[0],variance=sd*sd;
    const trace=[{visit:0,measurement:post,prior:null,post,variance,gain:1}];
    for(let j=1;j<=k;j++){
      const prior=post+increment,pv=variance+process**2,gain=pv/(pv+sd*sd);
      post=prior+gain*(observations[j]-prior);
      variance=(1-gain)*pv;
      trace.push({visit:j,measurement:observations[j],prior,post,variance,gain});
    }
    return {post,var:variance,next:post+increment,predVar:variance+process**2,trace};
  }
  const numeric={sum,growth,tensor,observe,curve,warp,objective,posterior,proxy,biopsy,survival,targets,update};
  // Declarative controls also define the allowable ranges for imported settings.
  const slider=(key,label,value,min,max,step,unit='',play=false)=>({key,label,value,min,max,step,unit,play});
  const select=(key,label,value,choices)=>({key,label,value,choices});
  const seed=slider('seed','Noise seed',31,1,999,1);
  const cfg={reference:'Matched assumptions',radius_noise:'Double radius noise',proxy_bias:'Biased proxy',future_drift:'Future speed drift'};
  const archiveControls={
    1:[select('step','Reference step','0.25',{'0.25':'0.25 days · finer','0.5':'0.50 days · coarser'})],
    3:[select('run','Observation','clean',{clean:'Noise-free',average:'Mean of 32 noise fields',one:'One noise field'}),
       slider('rep','Noise realization',1,1,32,1)],
    8:[select('config','Stress condition','reference',cfg),
       select('measure','Second chart','forecast_cover',{forecast_cover:'Forecast coverage',cover:'Log-speed coverage',speed:'Speed error',dice:'Spatial Dice'})]
  };
  const sets=[
    [],
    [slider('days','Elapsed time',36,0,96,2,'days',true),slider('d','Diffusivity D',.16,0,.3,.01,'mm²/day'),
     slider('rho','Proliferation ρ',.06,0,.10,.005,'/day'),slider('level','Contour level',.5,.1,.9,.05)],
    [slider('days','Elapsed time',32,0,60,2,'days',true),slider('angle','Direction',35,0,180,5,'°'),
     slider('ratio','Directional ratio',3,1,5,.25,'×'),slider('cross','Across fibers',.08,.04,.12,.01,'mm²/day')],
    [slider('cutoff','Signal threshold',.5,.15,.85,.025),slider('noise','Noise SD',.06,0,.20,.01),
     slider('sd','Blur width',1.5,0,4,.25,'mm'),seed],
    [slider('radius','Mean radius',15,10,19,1,'mm'),slider('amp','Lobe depth',2.5,0,5,.25,'mm'),
     slider('lobes','Lobe count',6,2,12,1),slider('smooth','Smoothing width',.16,0,.50,.01,'rad')],
    [slider('amp','Expansion scale',8,0,20,.5,'mm'),slider('width','Decay length',10,5,16,.5,'mm')],
    [slider('scale','Rate multiplier',2,.5,2.5,.05,'×'),slider('age','Assumed age',30,20,120,.5,'days'),
     slider('gap','Second scan after',0,0,56,2,'days',true),slider('horizon','Forecast horizon',40,10,90,5,'days')],
    [slider('mean','Prior mean speed',.12,.04,.24,.005,'mm/day'),slider('spread','Prior SD',.04,.01,.09,.005,'mm/day'),
     slider('measured','Measured speed',.22,.02,.30,.005,'mm/day'),slider('noise','Measurement SD',.03,.01,.12,.005,'mm/day')],
    [slider('z','Assay value',.3,-.8,.8,.025),slider('noise','Assay SD',.18,.05,.80,.01),
     slider('prior','Prior SD',.35,.15,.65,.025),select('link','Assumed link','1',{'1':'Positive','0':'Uninformative','-1':'Reversed'})],
    [slider('cx','Sample center x',11,-30,30,1,'mm'),slider('cy','Sample center y',-4,-30,30,1,'mm'),
     slider('radius','Sample radius',4,1,12,1,'mm'),slider('contrast','Spatial contrast',.8,0,1,.05)],
    [slider('n','Fractions delivered',12,0,35,1,'fractions',true),slider('dose','Dose per fraction',2,.5,5,.25,'Gy'),
     slider('alpha','Linear coefficient α',.20,0,.40,.01,'Gy⁻¹'),slider('beta','Quadratic coefficient β',.03,0,.08,.005,'Gy⁻²')],
    [slider('margin','Added margin',3,0,9,.5,'mm'),slider('shift','Target shift',5,0,12,1,'mm'),
     slider('angle','Shift direction',15,-180,180,5,'°'),slider('dose','Target dose',50,0,70,2,'Gy')],
    [slider('visit','Last observed visit',3,0,8,1,'',true),slider('noise','Scan SD',.8,.2,2,.1,'mm'),
     slider('process','Process SD per visit',.5,0,2,.1,'mm'),slider('speed','Assumed speed',.12,.02,.24,.01,'mm/day'),seed]
  ];
  const terms=['','fisher-kpp','anisotropy','segmentation','curvature','mass-effect-model','identifiability','bayes-rule',
    'molecular-conditioning','radiogenomics','linear-quadratic','target-volume','data-assimilation'];
  const names=['','Fisher–KPP growth','Anisotropic diffusion','Segmentation','Curvature','Mass effect','Identifiability',
    'Bayes’ rule','Molecular conditioning','Radiogenomics','Linear–quadratic model','Target volume','Data assimilation'];
  const explain=[
    null,
    ['How can spread and local growth produce different boundaries?',
     'Set proliferation to zero and advance time. Look at total burden as the contour moves.',
     '∂c/∂t = D ∇²c + ρc(1 − c)',
     'A Gaussian seed spreads on a 65 × 65 grid with 1 mm spacing. Reflecting faces conserve mass under pure diffusion. Forward Euler uses a step of at most 0.25 days. The integral of the normalized fraction has units of area.',
     'cNext = c + Δt × (net face flux + ρ × c × (1 − c))',
     'This is a homogeneous planar illustration. The paper’s archived run uses a three-dimensional domain, cavities and two materials.'],
    ['Which directions does the transport tensor favor?',
     'Set the directional ratio to one. Rotating the principal axis should then leave the field unchanged.',
     'D = R(θ) diag(D∥, D⊥) R(θ)ᵀ     ∂c/∂t = ∇·(D∇c)',
     'The normalized Gaussian initially has variance 9 mm² on each axis. A conservative stencil distributes flux between horizontal, vertical and one pair of diagonal neighbors. The chosen ratios keep every conductance nonnegative. Angles increase counterclockwise from horizontal.',
     'k = |Dxy|; face weights = (Dxx − k, Dyy − k); diagonal weight = k',
     'The orientation is uniform over this grid. Real fiber fields bend and cross, and water diffusivity is an indirect proxy for cell transport.'],
    ['How much of a boundary comes from the observation rule?',
     'Start with no noise or blur and a threshold of 0.50. Increase one source of error at a time.',
     'Y = Gσ ∗ c + σε ε     M = 1[Y ≥ τ]',
     'A separable Gaussian kernel blurs a constructed cell-fraction map. The added independent standard-normal draws use a fixed seed. The reference mask uses the unblurred field at 0.5. Areas count 1 mm² pixels.',
     'signal = gaussianBlur(field, σ) + noiseSD × normal(seed); mask = signal ≥ τ',
     'The signal is dimensionless. This illustrative operator omits sequence physics, edema and treatment effects. The paper uses correlated noise and later growth.'],
    ['Which surface details survive smoothing?',
     'Increase the lobe count while holding the mean radius fixed. Compare perimeter with the peaks of signed curvature.',
     'r(θ) = R + A exp(−k²σ²/2) cos(kθ)     κ = (r² + 2r′² − rr″)/(r² + r′²)³ᐟ²',
     'Angular Gaussian smoothing attenuates the kth Fourier component. We differentiate the polar curve analytically and integrate arc length over 360 equal angles. A negative signed curvature identifies a concave segment.',
     'for θ in one revolution: accumulate hypot(r, dr/dθ) × Δθ',
     'A smooth two-dimensional outline omits topology changes, voxelization and both principal curvatures of a three-dimensional surface.'],
    ['When does a displacement field fold?',
     'Increase expansion while reducing its decay length. Watch for cells whose orientation reverses.',
     'φ(r) = (1 + k)r     k = (A/w) exp(−‖r‖²/2w²)     J = (1 + k)[1 + k(1 − ‖r‖²/w²)]',
     'A radial displacement deforms a regular grid. The determinant of its two-dimensional derivative measures local area change. J = 1 preserves area locally. A nonpositive determinant signals a singularity or a fold.',
     'xNew = x × (1 + k); yNew = y × (1 + k); J = det(∇φ)',
     'This prescribed displacement is a kinematic example. It does not solve elasticity, account for the skull or estimate intracranial pressure.'],
    ['Can two growth histories fit the same observation?',
     'Match the baseline, then increase the time to the second scan. A fixed calendar interval can distinguish the rates.',
     'R(t) = 8 + av(T + t)     v = 5√(Dρ/6)     loss = Σ[R(tᵢ) − Rref(tᵢ)]²',
     'The reference has age 60 days and rate scale one. Both rates are scaled by a. The exact planar traveling wave has D = 0.08 mm²/day and ρ = 0.05/day. The plotted radius follows its translation. A zero scan interval indicates one observation.',
     'for a, T in grid: sum squared radius differences over observed dates',
     'Unknown age and linked rates are the only ambiguities here. This noiseless planar speed differs from the minimum Fisher wave speed.'],
    ['How much does one measurement change a prior?',
     'Widen the measurement uncertainty. The posterior should move toward the prior as the measurement loses precision.',
     'p(v | y) ∝ exp[−(v − μ)²/(2s²)] exp[−(v − y)²/(2σ²)]',
     'We normalize 901 grid weights from −0.30 to 0.60 mm/day in steps of 0.001. The second graph maps posterior quantiles to a constant-speed forecast starting from 16 mm. Negative speeds describe shrinkage.',
     'weight = exp(logPrior + logLikelihood − largestLogWeight); normalize(weight)',
     'The credible envelope conditions on a known radius and constant speed. It excludes future scan noise, treatment changes and model error.'],
    ['When can an assay move a forecast in the wrong direction?',
     'Reverse the assumed association. Check whether the estimated speed changes even when uncertainty stays the same.',
     'x ∼ N(0, s²)     z | x ∼ N(bx, σ²)     v = v₀ exp(x)',
     'For this one-case calculation the log-speed multiplier has a Gaussian prior and a linear assay likelihood. The reference speed v₀ is 0.1291 mm/day. We integrate the resulting lognormal speed analytically. A radius of 20 mm at day zero is fixed.',
     'variance = 1/(1/s² + b²/σ²); mean = variance × b × z/σ²',
     'The proxy has arbitrary units and no named genotype. The paper integrates uncertain starting radii and compares a full cohort with a bounded grid.'],
    ['How representative is one biopsy of a heterogeneous lesion?',
     'Move the sample from one side to the other. The lesion-wide composition stays fixed while the sample changes.',
     'p(x,y) = ½[1 + c tanh((x − 3 cos(0.24y))/6)]',
     'Two synthetic populations sum to one inside an elliptical lesion. The circular sample averages the first population only where it intersects the lesion. Each cell covers 1 mm². The other fraction is one minus this value.',
     'sample = mean(pixels inside lesion AND sampling disk)',
     'The map describes an illustrative mixture. Assay noise, tissue deformation, necrosis, purity and the sampling procedure can all alter an observed fraction.'],
    ['How does fraction size change survival at equal cumulative dose?',
     'Set β to zero. The two schedules then have identical survival at equal total dose.',
     'S = exp[−n(αd + βd²)]     D = nd',
     'The calculation assumes complete repair between equal fractions. We compare cumulative log survival with a reference curve scaled at 2 Gy per fraction. The second panel attributes log cell kill to the linear and quadratic terms.',
     'logSurvival = −numberOfFractions × (α × d + β × d²)',
     'This example omits repopulation, radiosensitivity variation, spatial dose and organ toxicity. It cannot determine a patient dose or a safe schedule.'],
    ['What changes when the same target area moves?',
     'Rotate the shifted field toward and away from the simulated recurrence. Compare coverage with dose to the nearby structure.',
     'C = |T ∩ R| / |R|     D(r) = D₀ exp[−max(0,r − rT)²/(18 mm²)]',
     'Two equal disks are centered on the lesion and at an integer grid displacement. The reference lesion has an 8 mm radius. Outside the target a Gaussian falloff with width 3 mm defines a synthetic dose. The second disk keeps the same area.',
     'coverage = mean(target[recurrence]); nearbyDose = mean(dose[structure])',
     'The recurrence is fixed, and the shifted target need not cover the initial lesion. Overlap and mean exposure alone cannot establish deliverability or clinical benefit.'],
    ['What did the next scan change?',
     'Step through one visit at a time. Compare the prior forecast with the observation before looking at the updated estimate.',
     'P⁻ = P + q²     K = P⁻/(P⁻ + σ²)     m = m⁻ + K(y − m⁻)     P = (1 − K)P⁻',
     'A scalar Gaussian filter propagates radius every 14 days. The first reading initializes the mean and scan variance. The update uses observations through the selected visit only. The next interval includes process noise and excludes scan noise.',
     'predict current mean and variance; score innovation; correct; forecast next visit',
     'The constructed lesion changes speed after visit four. The filter assumes constant drift and independent errors. Its interval is conditional on those assumptions.']
  ];
  const archiveText={
    1:['Which growth rates can share a three-dimensional baseline?',
       'Compare the two matched starting volumes with their values 40 days later. Switch time steps to check discretization.',
       'c(D,ρ,T) = c(2D,2ρ,T/2)',
       'The survey used a 2 mm grid and no-flux boundaries. Doubling both rates while halving elapsed time gives the same baseline. The first chart uses matched numerical steps. The second compares errors at a shared physical step with the root mean square difference after 40 days.',
       'Read clock.csv at the selected time step. No intermediate values are interpolated.',
       'These are archived aggregate results from a synthetic three-dimensional domain. The independent verification uses a one-dimensional traveling wave.'],
    3:['How does the starting contour affect a forecast 40 days later?',
       'Compare the clean run with the mean across 32 paired noise fields, then select an individual realization.',
       'Relative area bias = 100 × (predicted area / reference area − 1)',
       'The archive contains three initial cutoffs, each with a clean observation and 32 noisy observations. Each segmented mask initialized a smooth field and evolved for another 40 days. The same final threshold of 0.50 was applied to every field.',
       'Group threshold.csv by initial cutoff. Use paired noise IDs and average each endpoint separately.',
       'These are deterministic summaries of 99 synthetic runs. The area reference is the uninterrupted two-dimensional simulation.'],
    8:['Does a proxy still help when calibration changes?',
       'Compare F with G under matched assumptions and under proxy bias. Check how coverage changes alongside error.',
       'Paired difference = mean(error with proxy − error without proxy)',
       'The seven strategies use the same 2,048 simulated cases within each condition. All observe the current radius. F and G also use the radius 28 days earlier. The target lies 56 days ahead. Intervals use 2,000 paired bootstrap resamples.',
       'Select summary.csv and contrasts.csv rows by condition. Compare G − F for the volume endpoint.',
       'Percentage-point intervals describe Monte Carlo uncertainty within the model. The proxy has no calibrated biological interpretation.']
  };
  function controls(n,mode){return mode==='archive'&&archiveControls[n]?archiveControls[n]:sets[n];}
  function defaults(n,mode){
    if(!sets[n]||!n)throw Error('Choose a lab from 1 to 12.');
    const chosen=archiveControls[n]&&mode!=='explore'?'archive':'explore';
    return Object.fromEntries([['mode',chosen],...controls(n,chosen).map(c=>[c.key,c.value])]);
  }
  function restore(n,packet){
    if(!packet||typeof packet!=='object'||Array.isArray(packet))throw Error('Expected a settings object.');
    const wrapped=Object.hasOwn(packet,'schema');
    if(wrapped&&(packet.schema!=='atlas-lab/1'||packet.lab!==n))throw Error('This file belongs to another lab or version.');
    const s=wrapped?packet.state:packet;
    if(!s||!['explore','archive'].includes(s.mode)||(!archiveControls[n]&&s.mode==='archive'))throw Error('Unknown experiment mode.');
    const copy=defaults(n,s.mode);
    if(Object.hasOwn(s,'camera'))copy.camera=cameraState(s.camera);
    if(Object.keys(s).some(k=>!Object.hasOwn(copy,k)))throw Error('Unrecognized setting.');
    for(const c of controls(n,s.mode)){
      const v=s[c.key],ok=c.choices?typeof v==='string'&&Object.hasOwn(c.choices,v):
        Number.isFinite(v)&&v>=c.min&&v<=c.max&&Math.abs((v-c.min)/c.step-Math.round((v-c.min)/c.step))<1e-6;
      if(!ok)throw Error('Invalid setting for '+c.label+'.');
      copy[c.key]=v;
    }
    return copy;
  }
  // Plots are data descriptions. The same objects are used for rendering and export.
  const teal='#006B70',navy='#12304A',rust='#B84A27',slate='#526D7B';
  const colors=[teal,rust,navy,slate];
  const series=(xy,color=teal,more={})=>({xy,color,...more});
  const plot=(title,xLabel,yLabel,lines,note,extra={})=>({title,xLabel,yLabel,lines,note,...extra});
  const heat=(title,map,note,extra={})=>plot(title,'x (mm)','y (mm)',[],note,
    {map,bounds:[-32.5,32.5,-32.5,32.5],square:true,...extra});
  const bars=(title,labels,values,unit,note,extra={})=>({title,labels,values,unit,note,...extra});
  const result=(panels,values,rows,diagnostic,insight)=>({panels,values,rows,diagnostic,insight});
  const pairs=(x,y)=>x.map((v,i)=>[v,y[i]]);
  const circle=(cx,cy,r)=>seq(121,i=>[cx+r*Math.cos(i*PI/60),cy+r*Math.sin(i*PI/60)]);
  const gridRows=maps=>seq(N*N,i=>{
    const row={x_mm:i%N-H,y_mm:Math.floor(i/N)-H};
    for(const k of Object.keys(maps))row[k]=Number.isFinite(maps[k][i])?maps[k][i]:'';
    return row;
  });
  const clean=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  function archived(n,s){
    const files=host.ATLAS.experiments;
    if(n===1){
      const r=files.clock.find(row=>+row.dt_slow_days===+s.step);
      const initial=+r.base_slow_ml,a=+r.future_slow_ml,b=+r.future_fast_ml;
      return result([
        bars('Volume above 0.50',['Baseline','Day 40'],[[initial,a],[+r.base_fast_ml,b]],'mL',
          'Teal uses the original rates. Rust doubles both rates and halves the time to baseline.',{precision:2}),
        bars('Difference between fields',['Equal step','Scaled step','Day 40'],
          [[+r.fixed_dt_baseline_rms,+r.matched_dt_baseline_rms,+r.forecast_rms]],'RMS cell fraction',
          'The baseline residual vanishes with scaled stepping. The later difference remains.',{precision:4,colors:[navy,teal,rust]})
      ],[['Matched baseline',fix(initial,3)+' mL'],['Original rates at 40 d',fix(a,3)+' mL'],['Doubled rates at 40 d',fix(b,3)+' mL']],
      files.clock,'Baseline RMS at equal steps = '+(+r.fixed_dt_baseline_rms).toExponential(3)+
      '. Verification errors on the 1D wave fall from '+(+files.verification[0].rms).toExponential(2)+' to '+(+files.verification.at(-1).rms).toExponential(2)+'.',
      'The baselines coincide. Forty days later the volume under doubled rates is '+fix(b/a,2)+' times as large.');
    }
    if(n===3){
      const data=files.threshold.filter(r=>s.run==='clean'?+r.noise_sd===0:+r.noise_sd>0&&(s.run==='average'||+r.replicate===s.rep-1));
      const labels=['0.30','0.50','0.70'],target=+data[0].target_mm2;
      const means=key=>labels.map(c=>{const a=data.filter(r=>+r.cutoff===+c);return sum(a.map(r=>+r[key]))/a.length;});
      const area=means('prediction_mm2'),dice=means('dice'),bias=means('bias_pct');
      return result([
        bars('Forecast area',labels,[area],'mm²','Cutoffs apply at baseline. The dashed line marks the uninterrupted solution.',{ref:target,precision:1}),
        bars('Overlap at day 40',labels,[dice],'Dice','All forecasts use a final cutoff of 0.50. Higher Dice means greater agreement.',{top:1,precision:3,colors:[navy,teal,rust]})
      ],[['Reference area',target+' mm²'],['Bias at cutoff 0.50',fix(bias[1],1)+'%'],['Forecasts in view',String(data.length)]],
      data,'The 99 rows comprise three clean runs and 32 sets of three paired noisy runs. Realizations in this viewer are numbered from one.',
      'Changing the starting cutoff from 0.30 to 0.70 changes the predicted area by '+fix(area[2]-area[0],1)+' mm².');
    }
    const data=files.summary.filter(r=>r.config===s.config),get=key=>data.find(x=>x.arm===key);
    const effect=files.contrasts.find(r=>r.config===s.config&&r.metric==='volume'&&r.pair==='G-F');
    const cov=s.measure.endsWith('cover'),metric={forecast_cover:'Future radius coverage',cover:'Log-speed coverage',speed:'Speed error',dice:'Overlap at day 56'}[s.measure];
    const lab=data.map(r=>r.arm),col=[slate,navy,teal,slate,rust,navy,teal];
    return result([
      bars('Volume error at day 56',lab,[data.map(r=>+r.volume)],'Mean absolute percentage error','A–G use matched cases. Smaller values indicate lower error.',{colors:col,precision:1}),
      bars(metric,lab,[data.map(r=>+r[s.measure])],s.measure==='dice'?'Dice':cov?'Coverage (%)':'Mean absolute percentage error',
        cov?'The dashed line is nominal coverage of the central 90% interval.':s.measure==='dice'?'Concentric spheres make Dice a function of the volume ratio.':'This error compares estimated and generating speeds.',
        {top:cov?100:s.measure==='dice'?1:undefined,ref:cov?90:undefined,precision:s.measure==='dice'?2:1,colors:col})
    ],[['F · Two radii',fix(get('F').volume)+'%'],['G · Two radii + assay',fix(get('G').volume)+'%'],['G − F',fix(effect.delta)+' pp']],
    data,'Paired 95% interval for G − F: '+fix(effect.lower)+' to '+fix(effect.upper)+' percentage points (pp). In the reference run, doubling the grid intervals changes mean volume error by at most '+fix(Math.ceil(1000*files.quadrature.find(r=>r.metric==='volume').max_abs_mean_change)/1000,3)+' points. In A, removing the grid bounds changes mean volume error to '+fix(files.support.find(r=>r.arm==='A'&&r.prior==='unbounded').volume_mape)+'%.',
    +effect.delta>0?'With the proxy offset, adding the assay to the serial images increases volume error.':'In this configuration the assay reduces mean volume error after two radius observations.');
  }
  function compute(n,s){
    const r=calculate(n,s),[A,B]=r.panels;
    if(s.mode==='archive'){
      A.category=B.category=n===1?'Observation':n===3?'Initial cutoff':'Arm';
      if(n===1){A.layers=['Original','Doubled'];B.category='Comparison';}
      return r;
    }
    const layers=[
      [],[[],['Seed','Current','Cutoff']],[[],['Along','Across']],[[],[]],
      [[],['Raw','Smoothed']],[[],[]],[[],['Reference','Proposed']],
      [['Prior','Data','Posterior'],['Posterior','Prior']],[['Prior','Assay'],['Prior','Assay']],
      [[],[]],[['2 Gy','Selected'],['Linear','Quadratic']],[[],[]],[['Updated','Forecast'],[]]
    ][n];
    A.layers=layers[0];B.layers=layers[1];
    if(n===1){A.zName='Cell fraction';A.note='The rust contour marks the selected threshold. Height and color encode the cell fraction.';}
    if(n===2){
      A.zName='Relative density';
      const [x,y]=A.lines[0].xy[1];
      A.lines[0].xy=range(-1,1,65).map(t=>[x*t,y*t]);
    }
    if(n===3){
      A.zName='Signal (arbitrary units)';B.zName='Layer · reference and observed masks';
      B.note='The reference lies below the observation. Navy marks shared tissue, teal missed pixels and rust added pixels.';
    }
    if(n===4){A.outlines=true;A.zName='Layer · original and smoothed contour';}
    if(n===5){
      A.maxDisp=s.amp*Math.exp(-.5);A.zName='Displacement magnitude (mm)';B.zName='Jacobian determinant';
      A.deformation=seq(13,j=>seq(13,i=>{
        const x=(i-6)*5,y=(j-6)*5,v=warp(x,y,s.amp,s.width);
        return [v.x,v.y,Math.hypot(v.x-x,v.y-y)];
      }));
      A.note='Horizontal coordinates follow tissue movement. Height gives the distance each point moved.';
    }
    if(n===6){A.objectiveGrid=true;A.zName='Fit score · higher indicates lower loss';A.dots[0].z=1/(1+Math.log1p(objective(s.scale,s.age,s.gap)));}
    if(n===9){A.overlay='sample';A.zName='Population A (%)';B.category='Region';A.note='Height gives the local fraction. The rust cylinder marks the sampling footprint.';}
    if(n===10)A.dots[0].layer=1;
    if(n===11){
      for(const p of r.panels){p.overlay='dose';p.zName='Dose (Gy)';}
      r.insight='The dashed outline marks the target, cyan the simulated recurrence and orange a nearby structure. The outlines follow the dose surface. Their height gives the local dose, while coverage depends on the footprint alone.';
    }
    if(n===12)A.dots.at(-1).layer=1;
    return r;
  }
  function calculate(n,s){
    if(s.mode==='archive')return archived(n,s);
    switch(n){
    case 1:{
      const a=growth(s.d,s.rho,s.days),area=sum(a.u.map(v=>+(v>=s.level)));
      const profile=z=>seq(N,i=>[i-H,z[H*N+i]]);
      return result([
        heat('Cell fraction',a.u,'White marks the selected threshold. Darker tissue contains fewer cells.',{level:s.level}),
        plot('Through the center','Position (mm)','Cell fraction',[series(profile(a.seed),slate,{dash:true}),series(profile(a.u)),series([[-32,s.level],[32,s.level]],rust,{dash:true})],
          'The gray dashed profile is the seed. The rust line is the threshold.',{bounds:[-32,32,0,1]})
      ],[['Integrated fraction',fix(sum(a.u),1)+' mm²'],['Area above cutoff',area+' mm²'],['Peak fraction',fix(Math.max(...a.u),3)]],
      gridRows({initial:a.seed,fraction:a.u}),'Δt = '+fix(a.dt,3)+' days. Positivity factor Δt(4D + ρ) = '+fix(a.stability,3)+' on this grid, below the limit of one.',
      !s.rho?'Diffusion redistributes cells while preserving their integrated fraction.':!s.d?'With zero diffusivity every grid cell follows an independent logistic curve.':'The contour measures a thresholded area. The integral also counts low-density tissue outside it.');
    }
    case 2:{
      const a=tensor(s.cross*s.ratio,s.cross,s.angle,s.days),theta=s.angle*PI/180,cs=Math.cos(theta),sn=Math.sin(theta);
      const variance=t=>Math.sqrt(9+2*s.cross*t*s.days);
      const profile=axis=>seq(N,k=>{const t=k-H;return [t,Math.exp(-t*t/(2*variance(axis)**2))];});
      const peak=Math.max(...a.u);
      return result([
        heat('Transport on the grid',a.u.map(v=>v/peak),'The dashed line follows the principal axis. Color shows density divided by its peak.',
          {lines:[series([[-24*cs,-24*sn],[24*cs,24*sn]],'#FFFFFF',{dash:true})]}),
        plot('Analytical profiles','Distance (mm)','Relative density',[series(profile(s.ratio)),series(profile(1),rust,{dash:true})],
          'Teal follows the principal axis. Dashed rust is the perpendicular direction in an unbounded medium.',{bounds:[-32,32,0,1]})
      ],[['Along-axis SD',fix(Math.sqrt(a.xx*cs*cs+2*a.xy*cs*sn+a.yy*sn*sn))+' mm'],['Cross-axis SD',fix(Math.sqrt(a.xx*sn*sn-2*a.xy*cs*sn+a.yy*cs*cs))+' mm'],['Total mass',fix(a.mass,5)]],
      gridRows({density_per_mm2:a.u}),'Tensor entries (Dxx, Dxy, Dyy) = ('+[a.dxx,a.dxy,a.dyy].map(v=>fix(v,3)).join(', ')+') mm²/day. Infinite-plane axial SDs are '+fix(variance(s.ratio))+' and '+fix(variance(1))+' mm.',
      s.ratio===1?'Equal diffusivities make the direction immaterial.':'The width along each axis grows with the square root of its variance, 9 + 2Dt. Reflecting edges can limit the spread.');
    }
    case 3:{
      const a=observe(s.sd,s.noise,s.cutoff,s.seed);
      const errors=a.mask.map((v,i)=>v&&a.truth[i]?1:v ? .66 : a.truth[i] ? .33 : 0);
      return result([
        heat('Observed signal',a.signal,'The threshold contour follows the noisy field. Display colors saturate outside [0, 1].',{level:s.cutoff}),
        heat('Where masks disagree',errors,'Navy marks agreement inside the lesion. Teal shows missed pixels and rust shows added pixels.',{palette:'errors',maskLayers:[a.truth,a.mask]})
      ],[['Observed area',a.area+' mm²'],['Added / missed',(a.area-a.tp)+' / '+(a.trueArea-a.tp)+' mm²'],['Dice overlap',fix(a.dice,3)]],
      gridRows({latent:a.latent,signal:a.signal,reference_mask:a.truth,threshold_mask:a.mask}),
      'Original area = '+a.trueArea+' mm². Dice = 2 × intersection / (reference area + observed area). Signal comparison uses unclipped values.',
      a.dice===1?'Both masks agree exactly for this observation.':'With the same latent field the apparent area changes by '+fix(100*(a.area/a.trueArea-1),1)+'%.');
    }
    case 4:{
      const start=curve(s.radius,s.amp,s.lobes,0),a=curve(s.radius,s.amp,s.lobes,s.smooth);
      const k=a.curvature,raw=start.curvature,angle=range(0,360,361);
      return result([
        plot('Contour at two scales','x (mm)','y (mm)',[series(start.shape,rust,{dash:true}),series(a.shape)],
          'Dashed rust is the original contour. Teal shows the smoothed outline.',{bounds:[-25,25,-25,25],square:true}),
        plot('Signed curvature','Angle (degrees)','Curvature (mm⁻¹)',[series(pairs(angle,raw),rust,{dash:true}),series(pairs(angle,k))],
          'Negative values indicate inward bends. Angles start on the positive x-axis.',{xTicks:[0,90,180,270,360]})
      ],[['Initial perimeter',fix(start.length,1)+' mm'],['Smoothed perimeter',fix(a.length,1)+' mm'],['Enclosed area',fix(a.area,1)+' mm²']],
      angle.map((deg,i)=>({angle_deg:deg,x_mm:a.shape[i][0],y_mm:a.shape[i][1],raw_curvature_mm_inv:raw[i],curvature_mm_inv:k[i]})),
      'The residual amplitude is '+fix(a.amp,3)+' mm. Minimum signed curvature = '+fix(Math.min(...k),3)+' mm⁻¹.',
      'Smoothing removes '+fix(100*(1-a.length/start.length),1)+'% of the perimeter in this configuration.');
    }
    case 5:{
      const xyz=(x,y)=>warp(x,y,s.amp,s.width);
      const grid=[],jac=field((x,y)=>xyz(x,y).jac);
      for(let j=-30;j<=30;j+=5){
        for(const flip of [false,true]){
          grid.push(series(range(-30,30,101).map(t=>{const p=flip?xyz(j,t):xyz(t,j);return [p.x,p.y];}),j===0?navy:teal,{lw:j===0?1.6:.85}));
        }
      }
      const min=Math.min(...jac),max=Math.max(...jac);
      return result([
        plot('Deformed 5 mm grid','x (mm)','y (mm)',grid,'Adjacent lines began equally spaced. The dark axes pass through the center.',{bounds:[-40,40,-40,40],square:true}),
        heat('Local area change',jac,'Teal marks expansion, amber compression and rust a nonpositive Jacobian.',{palette:'jac'})
      ],[['Minimum J',fix(min,3)],['Maximum J',fix(max,2)],['Cells with J ≤ 0',String(sum(jac.map(v=>+(v<=0))))]],
      gridRows({displaced_x_mm:field((x,y)=>xyz(x,y).x),displaced_y_mm:field((x,y)=>xyz(x,y).y),jacobian:jac}),
      'The peak displacement in the continuous radial map is A exp(−½) = '+fix(s.amp*Math.exp(-.5))+' mm. J measures area, not volume.',
      min<=0?'A fold is present. This transformation cannot represent a one-to-one registration.':'Every sampled location preserves orientation. Positive values at grid points alone cannot prove global invertibility.');
    }
    case 6:{
      const {scale:a,age,gap,horizon}=s,loss=objective(a,age,gap);
      const scales=range(.5,2.5,N),ages=range(20,120,N);
      const sq=field((x,y)=>objective(scales[x+H],ages[y+H],gap)),inten=sq.map(v=>1/(1+Math.log1p(v)));
      const xs=range(0,Math.max(horizon,gap),61);
      const t0=8+V*60,r0=8+a*V*age;
      const obs=gap?[0,gap]:[0];
      return result([
        heat('Fit across possible histories',inten,'Pale values indicate lower loss. The ring marks the proposed history.',
          {xLabel:'Rate multiplier',yLabel:'Age (days)',bounds:[.5,2.5,20,120],dots:[{x:a,y:age,color:rust,ring:true}],xTicks:[.5,1,1.5,2,2.5],yTicks:[20,40,60,80,100,120]}),
        plot('Beyond the baseline','Days after baseline','Radius (mm)',[series(xs.map(t=>[t,t0+V*t]),navy,{dash:true}),series(xs.map(t=>[t,r0+a*V*t]),rust)],
          'The dashed line is the reference. The rust line is the selected history. Dots mark observed radii.',
          {dots:obs.map(t=>({x:t,y:t0+V*t,color:navy})),minX:0})
      ],[['Baseline gap',fix(Math.abs(r0-t0))+' mm'],['Fit loss',fix(loss,3)+' mm²'],['Gap at '+horizon+' d',fix(Math.abs(r0-t0+V*(a-1)*horizon))+' mm']],
      seq(N*N,i=>({rate_scale:scales[i%N],age_days:ages[Math.floor(i/N)],loss_mm2:sq[i]})),
      'Color = 1 / [1 + ln(1 + loss in mm²)]. Exact baseline match at age '+fix(60/a,2)+' days. Rate ratio a multiplies the reference speed of '+fix(V,4)+' mm/day.',
      gap?'The additional date penalizes departure from the reference speed, even at matched baselines.':'The whole curve aT = 60 days fits the same radius. A zero baseline error does not determine speed.');
    }
    case 7:{
      const a=posterior(s.mean,s.spread,s.measured,s.noise),norm=arr=>{const total=sum(arr);return arr.map(v=>v/(total*.001));};
      const post=norm(a.weights),p=norm(a.prior),l=norm(a.like),time=range(0,56,57);
      const forecast=v=>time.map(t=>[t,16+t*v]);
      return result([
        plot('Weights on speed','Speed (mm/day)','Density (day/mm)',[series(pairs(a.grid,p),slate,{dash:true}),series(pairs(a.grid,l),rust,{dash:true}),series(pairs(a.grid,post))],
          'Gray is the prior. Rust is the normalized likelihood. Teal is the posterior.',{minY:0}),
        plot('Conditional radius','Days ahead','Radius (mm)',[series(forecast(a.mean)),series(forecast(s.mean),slate,{dash:true})],
          'The shaded band covers the central 90% of posterior speeds. Gray uses the prior mean.',{band:[forecast(a.low),forecast(a.high)]})
      ],[['Posterior mean',fix(a.mean,3)+' mm/day'],['Posterior SD',fix(a.sd,3)+' mm/day'],['Radius at 56 d',fix(16+56*a.mean)+' mm']],
      a.grid.map((v,i)=>({speed_mm_day:v,prior_density:p[i],likelihood_normalized:l[i],posterior_mass:a.weights[i]})),
      'Posterior mass sums to '+fix(sum(a.weights),8)+'. The central 90% speed interval is ['+fix(a.low,3)+', '+fix(a.high,3)+'] mm/day.',
      'The weighted estimate assigns '+fix(100*s.spread**2/(s.spread**2+s.noise**2),1)+'% of its precision weight to the measurement in the unbounded Gaussian model.');
    }
    case 8:{
      const a=proxy(s.z,s.noise,s.prior,+s.link),before=proxy(s.z,s.noise,s.prior,0);
      const x=range(-2,2,401),density=(v,m,sd)=>gaussian(v,m,sd)/(sd*Math.sqrt(2*PI));
      const times=range(0,56,57),vol=(t,v)=>4*PI*(20+t*v)**3/3000;
      const model=v=>times.map(t=>[t,vol(t,v)]);
      return result([
        plot('Log-speed multiplier','Log multiplier x','Density',[series(x.map(v=>[v,density(v,0,s.prior)]),slate,{dash:true}),series(x.map(v=>[v,density(v,a.mu,a.sd)]))],
          'Gray shows the prior. Teal shows the distribution conditioned on the assay.',{minY:0}),
        plot('Volume at mean speed','Days ahead','Volume (mL)',[series(model(before.speed),slate,{dash:true}),series(model(a.speed))],
          'Both curves start at a radius of 20 mm. Gray omits the assay.')
      ],[['Log-speed mean',fix(a.mu,3)],['Log-speed SD',fix(a.sd,3)],['Day 56 volume',fix(vol(56,a.speed))+' mL']],
      times.map(t=>({day:t,prior_volume_ml:vol(t,before.speed),conditioned_volume_ml:vol(t,a.speed),mean_log_multiplier:a.mu,sd_log_multiplier:a.sd})),
      'The mean speed is '+fix(a.speed,4)+' mm/day. The plotted volume uses that speed. Because volume is nonlinear, it differs from posterior mean volume.',
      +s.link===0?'When the assay is unrelated to growth, conditioning leaves the prior unchanged.':'Reversing the sign changes the forecast while leaving posterior spread unchanged. Precision alone cannot diagnose a wrong link.');
    }
    case 9:{
      const a=biopsy(s.cx,s.cy,s.radius,s.contrast);
      const n=a.n,local=a.local,whole=a.whole;
      return result([
        heat('Population A in the lesion',a.map,'Dark to light runs from 0 to 100%. The circle shows the sampling footprint.',
          {scaleMax:100,scaleUnit:'%',lines:[series(circle(s.cx,s.cy,s.radius),rust,{lw:2.6})]}),
        bars('Fraction of population A',n?['Whole lesion','Sample']:['Whole lesion'],[n?[100*whole,100*local]:[100*whole]],'Fraction (%)',
          n?'Only tissue inside the lesion contributes to the sample.':'No tumor tissue was sampled. The missing value is omitted.',{colors:[teal,rust],top:100,precision:1})
      ],[['Lesion average',pct(whole)],['Sample average',n?pct(local):'No tissue'],['Sampled area',n+' mm²']],
      gridRows({population_A:a.map,sampled:field((x,y,i)=>+(Number.isFinite(a.map[i])&&Math.hypot(x-s.cx,y-s.cy)<=s.radius))}),
      'The simulated lesion occupies '+a.total+' grid cells. Population B is the complement of A at every included cell.',
      n?'This sample differs from the lesion mean by '+fix(100*Math.abs(local-whole),1)+' percentage points.':'The sampling disk misses the lesion. An empty specimen cannot support a molecular estimate.');
    }
    case 10:{
      const {alpha:a,beta:b,dose:d,n:k}=s,dose=k*d,points=seq(k+1,i=>i),S=survival(a,b,d,k);
      const lin=points.map(i=>[i,a*i*d]),quad=points.map(i=>[i,b*i*d*d]);
      const lq=points.map(i=>[i*d,Math.log10(survival(a,b,d,i))]);
      const ref=points.map(i=>[i*d,-i*d*(a+2*b)/Math.LN10]);
      const yMax=Math.max(1,...lin.map(p=>p[1]),...quad.map(p=>p[1]));
      return result([
        plot('Surviving fraction','Cumulative dose (Gy)','log₁₀ survival',[series(ref,slate,{dash:true}),series(lq,teal)],
          'Teal uses the selected fraction size. Dashed gray is the equivalent 2 Gy reference curve.',
          {bounds:[0,Math.max(dose,1),Math.min(-1,lq.at(-1)[1],ref.at(-1)[1]),0],dots:[{x:dose,y:Math.log10(S),color:teal}]}),
        plot('Contributions to log kill','Fraction number','−ln survival',[series(lin),series(quad,rust)],
          'Teal is the linear contribution and rust the quadratic contribution. Their sum gives total log kill.',
          {bounds:[0,Math.max(1,k),0,yMax]})
      ],[['Total dose',fix(dose,1)+' Gy'],['Surviving fraction',S<.001?S.toExponential(2):fix(S,4)],['Log kill',fix(-Math.log(S),2)]],
      points.map(i=>({fraction:i,dose_Gy:i*d,survival:survival(a,b,d,i),linear_log_kill:lin[i][1],quadratic_log_kill:quad[i][1]})),
      'The 2 Gy curve evaluates exp[−D(α + 2β)] continuously in total dose. It is an analytical comparator, even at totals that would require a partial final fraction.',
      !k?'Before the first fraction the surviving fraction equals one.':!b?'With β = 0 only cumulative dose matters in this model.':'At this total dose the quadratic contribution accounts for '+fix(100*(b*d)/(a+b*d),1)+'% of modeled log kill.');
    }
    case 11:{
      const a=targets(s.margin,s.shift,s.angle,s.dose);
      const panel=(name,p,cx,cy)=>heat(name,p.exposure.map(v=>v/70),
        pct(p.coverage)+' recurrence coverage · '+fix(p.nearby,1)+' Gy mean dose to the nearby structure.',
        {scaleMax:70,scaleUnit:'Gy',lines:[series(circle(cx,cy,a.rad),'#FFFFFF',{dash:true,lw:1.55}),series(circle(20,-3,5),'#FC9745',{lw:2.4}),
          series(seq(121,i=>[5+10*Math.cos(PI*i/60),1+7*Math.sin(PI*i/60)]),'#75E4DE',{lw:2.5})]});
      return result([panel('Centered field',a.geo,0,0),panel('Shifted field',a.model,a.cx,a.cy)],
      [['Area per target',a.geoN+' mm²'],['Coverage difference',fix(100*(a.modelCoverage-a.geoCoverage),1)+' pp'],
        ['Nearby dose difference',fix(a.model.nearby-a.geo.nearby,1)+' Gy']],
      gridRows({recurrence:a.disease,nearby_structure:a.organ,centered_target:a.geo.target,shifted_target:a.model.target,centered_Gy:a.geo.exposure,shifted_Gy:a.model.exposure}),
      'The shifted center is ('+a.cx+', '+a.cy+') mm. Exposure ranges from 0 to 70 Gy on the shared color scale. Coverage counts target pixels independent of dose.',
      'Dashed white is the target, cyan the simulated recurrence and orange a nearby structure. Dark to light shows increasing dose.');
    }
    case 12:{
      const rnd=seedNormal(s.seed),k=s.visit;
      const observations=seq(9,i=>14+1.6*i+1.8*Math.max(0,i-4)+s.noise*rnd());
      const a=update(observations,k,s.noise,s.process,14*s.speed),trace=a.trace,next=k+1;
      const measurements=trace.map(t=>[t.visit,t.measurement]),states=trace.map(t=>[t.visit,t.post]);
      const pred=trace.filter(t=>t.visit>0).map(t=>[t.visit,t.prior]).concat([[next,a.next]]);
      const inn=trace.filter(t=>t.visit>0).map(t=>[t.visit,t.measurement-t.prior]);
      const hw=1.644854*Math.sqrt(a.predVar);
      return result([
        plot('Assimilate, then forecast','Visit · 14 days apart','Radius (mm)',[series(states),series(pred,rust,{dash:true})],
          'Dots are scans. Teal is the updated state. Rust forecasts each visit before the scan arrives.',
          {dots:measurements.map(([x,y])=>({x,y,color:navy})).concat([{x:next,y:a.next,color:rust,ring:true}]),
           barsY:[[next,a.next-hw,a.next+hw]],bounds:[0,9,Math.min(5,a.next-hw-1,...measurements.map(p=>p[1]-1)),Math.max(41,a.next+hw+1,...measurements.map(p=>p[1]+1))],xTicks:[0,2,4,6,8,9]}),
        plot('One-step forecast residual','Observed visit','Scan − prediction (mm)',[series(inn,rust)],
          k?'Positive values indicate that the measured radius exceeded its prior forecast.':'Select the next visit to reveal the first forecast residual.',
          {dots:inn.map(([x,y])=>({x,y,color:rust})),bounds:[0,9,Math.min(-5,...inn.map(p=>p[1]-1)),Math.max(5,...inn.map(p=>p[1]+1))],xTicks:[0,2,4,6,8,9]})
      ],[['Updated radius',fix(a.post)+' mm'],['Next prediction',fix(a.next)+' mm'],['90% interval',fix(a.next-hw,1)+'–'+fix(a.next+hw,1)+' mm']],
      trace.map(t=>({visit:t.visit,observed_radius_mm:t.measurement,prior_mm:t.prior??'',posterior_mm:t.post,variance_mm2:t.variance,gain:t.gain})).concat([{visit:next,observed_radius_mm:'',prior_mm:a.next,posterior_mm:'',variance_mm2:a.predVar,gain:''}]),
      'The last update weight is '+fix(trace.at(-1).gain,3)+'. Future readings are excluded from the fit, display and export. The open marker predicts the next latent radius.',
      k>0?'The latest forecast missed the reading by '+fix(Math.abs(inn.at(-1)[1]))+' mm before correction.':'The first measurement initializes the state. At least one later scan is needed to score a forecast.');
    }
    default:throw Error('Unknown lab.');
    }
  }
  // Vector graphics remain self-contained when pasted into a slide or article.
  const svgText=(x,y,t,align='middle',size=11,color=navy,attrs='')=>
    '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+color+'" font-size="'+size+'" '+attrs+'>'+clean(t)+'</text>';
  const svgLine=(x,y,X,Y,color='#d4e0e3',w=1,dash=false)=>
    '<path d="M'+x+' '+y+' L'+X+' '+Y+'" fill="none" stroke="'+color+'" stroke-width="'+w+'" '+(dash?'stroke-dasharray="5 4"':'')+'/>';
  function ramp(colors,t){
    const p=clamp(t,0,.999999)*(colors.length-1),i=Math.floor(p);
    return 'rgb('+[0,1,2].map(j=>Math.round(colors[i][j]+(p-i)*(colors[i+1][j]-colors[i][j]))).join(',')+')';
  }
  const heatStops=[[18,48,74],[27,93,110],[16,142,139],[137,202,177],[255,224,133]];
  function colorAt(v,pal){
    if(!Number.isFinite(v))return '#edf3f4';
    if(pal==='errors')return ['#eef4f5',teal,rust,navy][Math.round(3*v)];
    if(pal==='jac'){
      if(v<=0)return rust;
      if(v<1)return ramp([[242,182,89],[251,249,241]],Math.round(v*20)/20);
      return ramp([[251,249,241],[71,161,153],[0,71,79]],Math.round(Math.log2(v)*10)/30);
    }
    return ramp(heatStops,Math.round(v*50)/50);
  }

  // A pinhole camera projects 3D coordinates. Spatial samples, curves and solids
  // are rebuilt from their values for each view. No image texture is used here.
  const baseCamera=Object.freeze({yaw:28,tilt:25,zoom:1,opacity:.72});
  const cameraLimits={yaw:[-180,180],tilt:[5,82],zoom:[.6,3],opacity:[.2,.95]};
  function cameraState(v){
    if(!v||Object.keys(v).length!==4)throw Error('Invalid 3D view.');
    const cam={};
    for(const [key,[a,b]] of Object.entries(cameraLimits)){
      if(!Number.isFinite(v[key])||v[key]<a||v[key]>b)throw Error('Invalid camera range.');
      cam[key]=v[key];
    }
    return cam;
  }
  function perspective(view,halfW,halfD,height){
    const t=view.yaw*PI/180,b=view.tilt*PI/180;
    const c=Math.cos(t),s=Math.sin(t),cp=Math.cos(b),sp=Math.sin(b);
    const raw=(x,y,z)=>{
      const h=z-height/2,along=s*x-c*y,d=cp*along+sp*h,m=7/(7-d);
      return [(c*x+s*y)*m,(sp*along-cp*h)*m,d];
    };
    const corners=seq(8,i=>raw(i&1?halfW:-halfW,i&2?halfD:-halfD,i&4?height:0));
    const [x0,x1]=stats(corners.map(v=>v[0])),[y0,y1]=stats(corners.map(v=>v[1]));
    const mag=view.zoom*Math.min(332/(x1-x0),240/(y1-y0));
    const project=(x,y,z)=>{
      const [u,v,d]=raw(x,y,z);
      return [228+(u-(x0+x1)/2)*mag,139+(v-(y0+y1)/2)*mag,d];
    };
    return {project,s,c};
  }
  function ticks(lo,hi,n=5){
    const step0=(hi-lo)/(n-1),pow=10**Math.floor(Math.log10(step0));
    const step=pow*([1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*pow>=step0-.00000001)||10);
    const out=[];
    for(let v=Math.ceil((lo-1e-8)/step)*step;v<=hi+1e-7&&out.length<12;v+=step)out.push(+v.toFixed(5));
    return out;
  }
  function axisRange(lo,hi){
    if(lo===hi)return [lo-1,hi+1];
    const pad=(hi-lo)*.085;
    return [lo>=0?Math.max(0,lo-pad):lo-pad,hi+pad];
  }
  function drawPanel(p,key,view=baseCamera,quick=false){
    const surface=!!p.map,bar=!!p.labels,spatial=!!p.square;
    const shape=p.outlines,mesh=p.deformation,mask=p.maskLayers;
    const layerList=p.layers||[],m=bar?p.values.length:p.lines.length;
    const resultLabel=p.zName||p.unit||p.yLabel,axisX=p.xLabel||p.category||'Category';
    const axisY=spatial?p.yLabel:layerList.length>1?'Series':null;
    const halfW=spatial?1:1.42,halfD=spatial?1:(m>1 ? .66 : .43),height=spatial?1.12:1.46;
    const cam=perspective(view,halfW,halfD,height),P=cam.project,a=view.opacity;
    const Q=(u,v,w)=>P(halfW*(2*u-1),halfD*(2*v-1),height*w);
    const ink='stroke="white" stroke-width="3" paint-order="stroke" stroke-linejoin="round"';
    const pt=A=>fix(A[0],2)+' '+fix(A[1],2);
    const path=ps=>'M'+ps.map(pt).join('L');
    const line=(ps,col,w=1,dash=false,opacity=1)=>'<path d="'+path(ps)+'" stroke="'+col+'" fill="none" stroke-width="'+w+'" opacity="'+opacity+'" stroke-linecap="round" stroke-linejoin="round" '+(dash?'stroke-dasharray="4.3 3.5"':'')+'/>';
    const poly=(ps,col,alpha,stroke='none',lw=0)=>'<path d="'+path(ps)+'Z" fill="'+col+'" fill-opacity="'+fix(alpha,3)+'" stroke="'+stroke+'" stroke-opacity="'+fix(Math.min(1,alpha+.08),3)+'" stroke-width="'+lw+'" stroke-linejoin="round"/>';
    const faces=[],draw=(ps,html)=>{faces.push([sum(ps.map(v=>v[2]))/ps.length,html]);};
    const fill=(ps,col,alpha=a,edge='none',lw=0)=>draw(ps,poly(ps,col,alpha,edge,lw));
    const tint=(ps,col,w,dash,alpha=1)=>draw(ps,line(ps,col,w,dash,alpha));
    const dot=(q,col,ring=false)=>'<circle cx="'+q[0]+'" cy="'+q[1]+'" r="'+(ring?4.7:3.7)+'" fill="'+(ring?'white':col)+'" stroke="'+(ring?col:'white')+'" stroke-width="'+(ring?2.45:1.4)+'"/>';
    let back='',front='',label='',scale='';
    const used=[];
    const stamp=(r,text,dx=0,dy=0,align='middle',col=slate,force=false)=>{
      let x=r[0]+dx,y=r[1]+dy;
      const w=String(text).length*6.5+3,mid=x+(align==='end'?-w/2:align==='start'?w/2:0);
      if(mid-w/2<1||mid+w/2>452||y<11||y>289)return;
      const clashes=()=>used.some(v=>Math.abs(mid-v[0])<(w+v[2])/2&&Math.abs(y-v[1])<12);
      if(force)for(let k=0;k<4&&clashes()&&y>25;k++)y-=13;
      if(clashes())return;
      used.push([mid,y,w]);label+=svgText(fix(x),fix(y),text,align,11.8,col,ink+(force?' font-weight="600"':''));
    };
    const [x0,x1,y0,y1]=bar?[0,p.labels.length,0,1]:p.bounds||(()=>{
      const all=p.lines.flatMap(v=>v.xy).concat(p.band?.flat()||[]);
      return [p.minX??Math.min(...all.map(v=>v[0])),Math.max(...all.map(v=>v[0])),...axisRange(...stats(all.map(v=>v[1])))];
    })();
    const [min,max]=surface?stats(p.map.filter(Number.isFinite)):[0,1];
    const [z0,z1]=bar?[0,Math.max(.0001,...p.values.flat(),p.ref||0,p.top||0)*1.09]:
      mask?[0,2]:mesh?[0,Math.max(1,p.maxDisp*1.1)]:shape?[0,1]:
      surface?[Math.min(0,min),Math.max(1,max)*(p.scaleMax||1)]:[p.minY??y0,y1];
    const U=x=>(x-x0)/(x1-x0),V=y=>(y-y0)/(y1-y0),W=z=>(z-z0)/(z1-z0);
    const dataPt=(x,y,z)=>Q(U(x),V(y),W(z));
    const depth=i=>m===1 ? .5 : (i+.5)/m;
    const curvePt=(x,y,j)=>Q(U(x),depth(j),W(y));
    const frontY=cam.c>=0?0:1,frontX=cam.s>=0?1:0;
    const left=[0,1].flatMap(x=>[0,1].map(y=>[x,y])).sort((b,c)=>Q(...b,0)[0]-Q(...c,0)[0])[0];
    const gridColor='#B8CCD2',edge='#6B8794';
    const XTicks=bar?p.labels.map((v,i)=>[i+.5,v]):(p.xTicks||ticks(x0,x1,5)).map(x=>[x,x]);
    const YTicks=spatial?(p.yTicks||ticks(y0,y1,5)).map(y=>[V(y),y]):layerList.map((v,i)=>[depth(i),v]);
    const ZTicks=mask?[[1,'Ref.'],[2,'Mask']]:shape?[[0,'Raw'],[1,'Smooth']]:ticks(z0,z1,5).map(z=>[z,z]);
    back+=poly([Q(0,0,0),Q(1,0,0),Q(1,1,0),Q(0,1,0)],'#DFEDF0',.38,edge,1);
    for(const [x,txt] of XTicks){
      back+=line([Q(U(x),0,0),Q(U(x),1,0)],gridColor,.7);
    }
    for(const [y] of YTicks)back+=line([Q(0,y,0),Q(1,y,0)],gridColor,.7);
    for(const [z] of ZTicks){
      const zz=W(z);
      back+=line([Q(frontX,1-frontY,zz),Q(1-frontX,1-frontY,zz),Q(1-frontX,frontY,zz)],gridColor,.75,true,.9);
    }
    back+=line([Q(0,frontY,0),Q(1,frontY,0)],teal,1.5)+line([Q(frontX,0,0),Q(frontX,1,0)],rust,1.35);
    front+=line([Q(...left,0),Q(...left,1)],navy,1.2);
    // Data faces are depth sorted. Dots, boundary traces and axis text stay visible.
    if(bar){
      const count=p.labels.length;
      for(let j=0;j<m;j++)p.values[j].forEach((value,i)=>{
        const x=(i+.5)/count,y=depth(j),w=.31/count,d=.265/m,h=W(value),col=p.colors?.[i]||colors[j];
        const pts=z=>[Q(x-w,y-d,z),Q(x+w,y-d,z),Q(x+w,y+d,z),Q(x-w,y+d,z)];
        const A=pts(0),B=pts(h);
        for(let l=0;l<4;l++){
          const k=(l+1)%4;
          fill([A[l],A[k],B[k],B[l]],col,a*(l%2 ? .62 : .87),navy,.42);
        }
        fill(B,col,a,navy,.55);
        stamp(Q(x,y,h),fix(value,p.precision??2),0,-9,'middle',navy,true);
      });
      if(p.ref!=null)front+=line([Q(0,.5,W(p.ref)),Q(1,.5,W(p.ref))],rust,1.6,true);
    }else if(mask){
      for(const [j,plane] of mask.entries())for(let y=0;y<N;y++){
        for(let x=0;x<N;){
          let last=x+1;
          const i=y*N+x;
          if(!plane[i]){x++;continue;}
          const shared=mask[1-j][i];
          while(last<N&&plane[y*N+last]&&mask[1-j][y*N+last]===shared)last++;
          const col=shared?navy:j?rust:teal,z=.5+j*.5;
          fill([Q(x/N,y/N,z),Q(last/N,y/N,z),Q(last/N,(y+1)/N,z),Q(x/N,(y+1)/N,z)],col,a,col,.24);
          x=last;
        }
      }
    }else if(surface){
      const d=(quick?4:2),normal=p.scaleMax||1;
      const coord=(i,n)=>p.objectiveGrid?i/(N-1):(i+.5)/n;
      const pos=(i,j)=>Q(coord(i,N),coord(j,N),W(p.map[j*N+i]*normal));
      for(let j=0;j<N-1;j+=d)for(let i=0;i<N-1;i+=d){
        const index=j*N+i,values=[index,index+d,index+d*N+d,index+d*N].map(k=>p.map[k]);
        if(values.some(v=>!Number.isFinite(v)))continue;
        const col=colorAt(sum(values)/4,p.palette);
        const tile=[pos(i,j),pos(i+d,j),pos(i+d,j+d),pos(i,j+d)];
        fill(tile,col,a,col,.63);
        if(i%8===0)tint([tile[0],tile[3]],navy,.6,false,.26);
        if(j%8===0)tint([tile[0],tile[1]],navy,.6,false,.26);
      }
      if(p.level!=null){
        const z=W(p.level*normal);
        fill([Q(0,0,z),Q(1,0,z),Q(1,1,z),Q(0,1,z)],'#AAD2D5',.12*a,teal,.8);
        let edgePaths='';
        for(let j=0;j<N;j++)for(let i=0;i<N;i++){
          const k=j*N+i,v=p.map[k]>=p.level;
          if(i<N-1&&v!==(p.map[k+1]>=p.level))edgePaths+=path([Q((i+1)/N,j/N,z),Q((i+1)/N,(j+1)/N,z)]);
          if(j<N-1&&v!==(p.map[k+N]>=p.level))edgePaths+=path([Q(i/N,(j+1)/N,z),Q((i+1)/N,(j+1)/N,z)]);
        }
        if(edgePaths)front+='<path d="'+edgePaths+'" fill="none" stroke="white" stroke-width="2.9"/><path d="'+edgePaths+'" fill="none" stroke="'+rust+'" stroke-width="1.25"/>';
      }
      const lift=(x,y)=>{
        const u=clamp(U(x)*N-.5,0,N-1),v=clamp(V(y)*N-.5,0,N-1);
        const i=Math.min(Math.floor(u),N-2),j=Math.min(Math.floor(v),N-2),a=u-i,b=v-j;
        const row=k=>(1-a)*p.map[k*N+i]+a*p.map[k*N+i+1];
        return ((1-b)*row(j)+b*row(j+1))*normal;
      };
      for(const l of p.lines){
        const col=l.color==='#FFFFFF'?navy:l.color;
        if(p.overlay==='sample'||p.overlay==='dose'){
          const pts=l.xy.filter(([x,y])=>U(x)>=0&&U(x)<=1&&V(y)>=0&&V(y)<=1);
          const loop=pts.map(([x,y])=>dataPt(x,y,p.overlay==='dose'?lift(x,y):100));
          if(loop.length>1){
            for(let k=0;k<pts.length-1;k+=3){
              const j1=Math.min(k+3,pts.length-1);
              if(Math.hypot(pts[k][0]-pts[j1][0],pts[k][1]-pts[j1][1])>5)continue;
              const wall=[dataPt(...pts[k],0),dataPt(...pts[j1],0),loop[j1],loop[k]];
              fill(wall,col,.17*a,col,.28);
            }
            let section=[];
            const show=()=>{if(section.length>1)front+=line(section,'white',3.6,l.dash,.94)+line(section,col,2.1,l.dash);};
            for(let k=0;k<loop.length;k++){
              if(k&&Math.hypot(pts[k-1][0]-pts[k][0],pts[k-1][1]-pts[k][1])>2){show();section=[];}
              section.push(loop[k]);
            }
            show();
          }
        }else{
          const pts=l.xy.map(([x,y])=>dataPt(x,y,lift(x,y)));
          front+=line(pts,navy,3.8,l.dash)+line(pts,'white',1.8,l.dash);
        }
      }
      if(p.dots)for(const d of p.dots){
        const z=d.z??lift(d.x,d.y),q=dataPt(d.x,d.y,z);
        front+=line([dataPt(d.x,d.y,z0),q],rust,1.35,true)+dot(q,d.color,d.ring);
      }
    }else if(mesh){
      const g=mesh;
      for(let j=0;j<g.length-1;j++)for(let i=0;i<g[j].length-1;i++){
        const corners=[g[j][i],g[j][i+1],g[j+1][i+1],g[j+1][i]];
        const pts=corners.map(v=>dataPt(...v));
        fill(pts,teal,.38*a,navy,1);
      }
    }else if(shape){
      const loops=p.lines.map((l,i)=>l.xy.map(([x,y])=>dataPt(x,y,i)));
      for(let i=0;i<loops[0].length-1;i+=5){
        const j=i+5;
        fill([loops[0][i],loops[0][j],loops[1][j],loops[1][i]],teal,.19*a,teal,.25);
      }
      for(const [i,l] of p.lines.entries()){
        fill(loops[i],l.color,.27*a);
        front+=line(loops[i],l.color,2,l.dash);
      }
    }else{
      // Ribbons use real x and z values. Depth separates named series.
      for(let j=0;j<m;j++){
        const l=p.lines[j],q=l.xy.map(([x,y])=>curvePt(x,y,j));
        if(q.length<2)continue;
        const z=W(clamp(0,z0,z1)),base=l.xy.map(([x])=>Q(U(x),depth(j),z));
        fill(q.concat(base.slice().reverse()),l.color,.23*a);
        const far=l.xy.map(([x,y])=>Q(U(x),depth(j)+.065/m,W(y)));
        fill(q.concat(far.reverse()),l.color,.72*a);
        tint(q,l.color,2.65,l.dash);
      }
      if(p.band){
        const pts=p.band.map(v=>v.map(([x,y])=>curvePt(x,y,0)));
        fill(pts[0].concat(pts[1].slice().reverse()),teal,.38*a,teal,.5);
      }
      for(const [x,lo,hi] of p.barsY||[]){
        const b=curvePt(x,lo,m-1),t=curvePt(x,hi,m-1);
        front+=line([b,t],rust,1.8);
        for(const v of [b,t])front+=svgLine(v[0]-4,v[1],v[0]+4,v[1],rust,1.6);
      }
      for(const d of p.dots||[])front+=dot(curvePt(d.x,d.y,d.layer||0),d.color,d.ring);
    }
    for(const [z,txt] of ZTicks)stamp(Q(...left,W(z)),txt,-6,4,'end',navy);
    for(const [x,txt] of XTicks)stamp(Q(U(x),frontY,0),txt,0,16,'middle',teal);
    for(const [y,txt] of YTicks){
      const at=Q(frontX,y,0),right=at[0]>Q(1-frontX,y,0)[0];
      stamp(at,txt,right?7:-7,11,right?'start':'end',rust);
    }
    const label3=(s,t,col)=>'<tspan fill="'+col+'" font-weight="bold">'+s+'  </tspan><tspan fill="'+navy+'">'+clean(t)+'</tspan>';
    scale+='<rect x="0" y="291" width="452" height="56" fill="white"/>'+svgLine(20,291,432,291);
    scale+='<text x="226" y="312" text-anchor="middle" font-size="12.8">'+label3('X',axisX==='x (mm)'?'(mm)':axisX,teal)+
      (axisY?'   <tspan fill="#7B8E9A">   /   </tspan>   '+label3('Y',spatial?(axisY==='y (mm)'?'(mm)':axisY):layerList.join(' · '),rust):'')+'</text>'+
      '<text x="226" y="332" text-anchor="middle" font-size="12.8">'+label3('Z',resultLabel,navy)+'</text>';
    const desc=p.title+'. '+p.note+' X '+axisX+'. '+(axisY?'Y '+(spatial?axisY:layerList.join(', '))+'. ':'')+'Z '+resultLabel+'.';
    return '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="'+clean(desc)+'" viewBox="0 0 452 346" font-family="Arial, Helvetica, sans-serif" data-atl-scene="perspective" data-yaw="'+view.yaw+'" data-zoom="'+view.zoom+'">'+
      '<title>'+clean(p.title)+'</title><rect width="452" height="346" fill="white"/>'+
      '<defs><clipPath id="'+key+'"><rect width="452" height="290"/></clipPath></defs>'+
      '<g clip-path="url(#'+key+')">'+back+faces.sort((x,y)=>x[0]-y[0]).map(q=>q[1]).join('')+front+label+'</g>'+scale+'</svg>';
  }
  function wrap(text,max){
    const lines=[''];
    for(const word of text.split(/\s+/)){
      if(lines.at(-1).length+word.length>max)lines.push('');
      lines[lines.length-1]+=(lines.at(-1)?' ':'')+word;
    }
    return lines;
  }
  function figure(n,state,r){
    let out='<svg xmlns="http://www.w3.org/2000/svg" width="840" height="590" viewBox="0 0 840 590" font-family="Arial,Helvetica,sans-serif">'+
      '<rect width="840" height="590" fill="white"/>'+svgText(24,28,'NEUROATLAS  /  '+names[n].toUpperCase(),'start',12,teal,'font-weight="bold"')+
      svgText(816,28,state.mode==='archive'?'ARCHIVED SIMULATION':'INTERACTIVE SIMULATION','end',11,slate);
    const title=(state.mode==='archive'?archiveText[n]:explain[n])[0];
    out+=svgText(24,62,title,'start',19,navy,'font-weight="bold"');
    for(let i=0;i<2;i++){
      const p=r.panels[i],x=24+404*i;
      out+=svgText(x,95,p.title,'start',14,navy,'font-weight="bold"')+
        drawPanel(p,'plot-export-'+i,state.camera||baseCamera).replace('<svg ','<svg x="'+x+'" y="101" width="388" height="286" ');
      wrap(p.note,61).forEach((line,j)=>{out+=svgText(x,405+15*j,line,'start',11.5,slate);});
    }
    out+=svgLine(24,450,816,450);
    r.values.forEach(([name,v],i)=>{
      out+=svgText(24+i*264,473,name,'start',11.5,slate)+svgText(24+i*264,497,v,'start',17,teal,'font-weight="bold"');
    });
    const details=controls(n,state.mode).map(c=>c.label+' '+(c.choices?c.choices[state[c.key]]:state[c.key]+' '+c.unit)).join('  ·  ');
    wrap(details,117).forEach((line,j)=>out+=svgText(24,521+j*15,line,'start',11,navy));
    return out+svgText(24,571,'Synthetic teaching example  ·  No patient data  ·  AI-assisted visualization  ·  Unsuitable for clinical decisions','start',11,slate)+'</svg>';
  }

  function panelRows(p){
    if(p.labels)return p.values.flatMap((row,j)=>row.map((z,i)=>({
      [p.category||'Category']:p.labels[i],series:p.layers?.[j]||p.title,[p.unit]:z
    })));
    if(p.deformation)return p.deformation.flat().map(([x,y,d])=>({displaced_x_mm:x,displaced_y_mm:y,distance_mm:d}));
    if(p.map){
      const [x0,x1,y0,y1]=p.bounds;
      return seq(N*N,k=>{
        const position=i=>p.objectiveGrid?i/(N-1):(i+.5)/N;
        const row={[p.xLabel]:x0+(x1-x0)*position(k%N),[p.yLabel]:y0+(y1-y0)*position(Math.floor(k/N))};
        if(p.maskLayers)return {...row,reference:p.maskLayers[0][k],observed:p.maskLayers[1][k]};
        row[p.zName]=Number.isFinite(p.map[k])?p.map[k]*(p.scaleMax||1):'';
        return row;
      });
    }
    const rows=p.lines.flatMap((l,j)=>l.xy.map(([x,y],i)=>{
      const item={series:p.outlines?['Original','Smoothed'][j]:p.layers[j]||p.title,[p.xLabel]:x,[p.yLabel]:y};
      if(p.band){
        item.lower_90=j?'':p.band[0][i][1];
        item.upper_90=j?'':p.band[1][i][1];
      }
      return item;
    }));
    if(p.barsY)for(const item of rows){
      const interval=p.barsY.find(([x])=>item[p.xLabel]===x&&item.series===p.layers.at(-1));
      item.lower_90=interval?.[1]??'';item.upper_90=interval?.[2]??'';
    }
    return rows;
  }
  function csv(rows){
    const keys=Object.keys(rows[0]);
    const cell=x=>'"'+String(x??'').replaceAll('"','""')+'"';
    return [keys.map(cell).join(','),...rows.map(r=>keys.map(k=>cell(r[k])).join(','))].join('\r\n')+'\r\n';
  }
  function download(name,content,type){
    const a=document.createElement('a'),url=URL.createObjectURL(content instanceof Blob?content:new Blob([content],{type}));
    a.download=name;a.href=url;document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  async function savePNG(name,svg){
    const img=new Image(),url=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml'}));
    try{
      img.src=url;await img.decode();
      const c=document.createElement('canvas');c.width=2520;c.height=1770;
      c.getContext('2d').drawImage(img,0,0,c.width,c.height);
      const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'));
      if(!blob)throw Error('PNG rendering is unavailable. Use the SVG export.');
      download(name,blob,'image/png');
    }finally{URL.revokeObjectURL(url);}
  }
  let serial=0;
  function mount(element,number,options={}){
    const n=Number(number),id='atlas-lab-'+(++serial);
    const root=document.createElement('div');
    root.className='atl-lab'+(options.teaching?' atl-teaching':'');
    const $=s=>root.querySelector(s);
    let s=defaults(n),timer=null,dead=false,r=null,warning='';
    if(options.state){
      try{s=restore(n,options.state);}catch(e){warning='Saved settings could not be restored. '+e.message;}
    }
    element.replaceChildren(root);
    const text=()=>s.mode==='archive'?archiveText[n]:explain[n];
    const fields=()=>controls(n,s.mode);
    const action=(key,label,klass='')=>'<button type="button" class="'+klass+'" data-atl="'+key+'">'+label+'</button>';
    const format=c=>c.choices?c.choices[s[c.key]]:
      fix(s[c.key],String(c.step).split('.')[1]?.length||0)+(c.unit?' '+c.unit:'');
    const say=message=>{if(!dead)$('.atl-status').textContent=message;};
    function control(c){
      const label=clean(c.label);
      const html=c.choices?'<select data-atl-key="'+c.key+'" aria-label="'+label+'">'+
        Object.entries(c.choices).map(([v,t])=>'<option value="'+clean(v)+'" '+(s[c.key]===v?'selected':'')+'>'+clean(t)+'</option>').join('')+'</select>':
        '<input type="range" min="'+c.min+'" max="'+c.max+'" step="'+c.step+'" value="'+s[c.key]+'" aria-label="'+label+'" data-atl-key="'+c.key+'">';
      return '<label class="atl-field"><span>'+label+(c.choices?'':'<output data-atl-out="'+c.key+'">'+clean(format(c))+'</output>')+'</span>'+html+'</label>';
    }
    function stop(){
      if(timer!==null){clearInterval(timer);timer=null;}
      const b=$('[data-atl="play"]');if(b){b.textContent='Play';b.setAttribute('aria-pressed','false');}
    }
    function sync(){
      for(const c of fields()){
        const el=$('[data-atl-key="'+c.key+'"]');
        el.value=s[c.key];
        if(!c.choices){
          const out=$('[data-atl-out="'+c.key+'"]');out.value=format(c);
          el.setAttribute('aria-valuetext',format(c));
          if(c.key==='rep'){
            el.disabled=s.run!=='one';el.closest('label').hidden=el.disabled;
          }
        }
      }
      const t=fields().find(c=>c.play);
      if(t){
        $('[data-atl="forward"]').disabled=s[t.key]>=t.max;
        $('[data-atl="back"]').disabled=s[t.key]<=t.min;
      }
    }

    let frame=0,settle=0,page=0,tableIndex=0;
    const contacts=new Map();
    const camera=()=>s.camera||baseCamera;
    const cameraControls=()=>{
      const buttons=[['left','←','Orbit left'],['right','→','Orbit right'],['up','↑','Tilt up'],['down','↓','Tilt down'],['out','−','Zoom out'],['in','+','Zoom in'],['home','Reset view','Reset 3D view']];
      return '<div class="atl-viewbar" role="group" aria-label="Linked 3D view controls">'+
        '<strong>3D view</strong>'+buttons.map(([k,t,label])=>'<button type="button" data-atl-view="'+k+'" title="'+label+'" aria-label="'+label+'">'+t+'</button>').join('')+
        '<output class="atl-zoom" aria-label="Zoom"></output>'+
        '<label class="atl-alpha">Opacity <input type="range" min="20" max="95" step="1" data-atl-alpha aria-label="3D layer opacity"><output></output></label></div>'+
        '<p class="atl-orbit-tip" id="'+id+'-tip">Drag either plot to rotate both. Zoom with the wheel or pinch. Focus a plot to use arrows, +, − or Home.</p>';
    };
    function repaint(quick=false){
      if(dead)return;
      const view=camera();
      root.querySelectorAll('.atl-orbit').forEach((el,i)=>{
        el.innerHTML=drawPanel(r.panels[i],id+'-p'+i,view,quick);
      });
      $('.atl-zoom').value=Math.round(view.zoom*100)+'%';
      $('[data-atl-alpha]').value=Math.round(view.opacity*100);
      $('.atl-alpha output').value=Math.round(view.opacity*100)+'%';
    }
    function adjust(patch,quick=true){
      const c={...camera(),...patch};
      for(const [k,[a,b]] of Object.entries(cameraLimits)){
        c[k]=+clamp(k==='yaw'?((c[k]+540)%360+360)%360-180:c[k],a,b).toFixed(4);
      }
      s.camera=c;
      if(frame)cancelAnimationFrame(frame);
      clearTimeout(settle);
      if(quick){
        frame=requestAnimationFrame(()=>{repaint(true);frame=0;});
        settle=setTimeout(()=>{if(frame)cancelAnimationFrame(frame);frame=0;repaint();},135);
      }else{frame=0;repaint();}
      options.onStateChange?.({...s});
    }
    function steer(key){
      const c=camera(),step=12;
      const move={left:{yaw:c.yaw-step},right:{yaw:c.yaw+step},up:{tilt:c.tilt+7},down:{tilt:c.tilt-7},
        in:{zoom:c.zoom*1.2},out:{zoom:c.zoom/1.2},home:baseCamera}[key];
      if(move)adjust(move,false);
    }
    root.addEventListener('keydown',e=>{
      if(!e.target.closest('.atl-orbit'))return;
      const key={ArrowLeft:'left',ArrowRight:'right',ArrowUp:'up',ArrowDown:'down','+':'in','=':'in','-':'out','−':'out',Home:'home'}[e.key];
      if(key){e.preventDefault();e.stopPropagation();steer(key);}
    });
    root.addEventListener('wheel',e=>{
      if(!e.target.closest('.atl-orbit'))return;
      e.preventDefault();e.stopPropagation();
      const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?180:1);
      adjust({zoom:camera().zoom*Math.exp(-clamp(delta,-200,200)*.0017)});
    },{passive:false});
    root.addEventListener('pointerdown',e=>{
      const plot=e.target.closest('.atl-orbit');
      if(!plot||e.button!==0||contacts.size>=2)return;
      e.preventDefault();plot.focus({preventScroll:true});
      contacts.set(e.pointerId,[e.clientX,e.clientY]);
      plot.setPointerCapture?.(e.pointerId);plot.classList.add('atl-drag');
    });
    const spread=()=>{
      const [a,b]=Array.from(contacts.values());
      return Math.max(2,Math.hypot(a[0]-b[0],a[1]-b[1]));
    };
    root.addEventListener('pointermove',e=>{
      if(!contacts.has(e.pointerId))return;
      e.preventDefault();
      const old=contacts.get(e.pointerId),before=contacts.size===2?spread():0;
      contacts.set(e.pointerId,[e.clientX,e.clientY]);
      const c=camera();
      if(before)adjust({zoom:c.zoom*spread()/before});
      else adjust({yaw:c.yaw+(e.clientX-old[0])*.56,tilt:c.tilt+(e.clientY-old[1])*.38});
    });
    const release=e=>{
      if(!contacts.delete(e.pointerId))return;
      e.target.closest('.atl-orbit')?.classList.remove('atl-drag');
      if(!contacts.size&&s.camera)adjust({},false);
    };
    for(const ev of ['pointerup','pointercancel','lostpointercapture'])root.addEventListener(ev,release);
    function readRows(){
      const box=$('.atl-data');
      if(!box?.open)return;
      const available=[r.rows,...r.panels.map(panelRows)];
      const selector=box.querySelector('.atl-rowsel');
      selector.innerHTML=['Model data',...r.panels.map(p=>p.title)].map((t,i)=>'<option value="'+i+'" '+(i===tableIndex?'selected':'')+'>'+clean(t)+'</option>').join('');
      const rows=available[tableIndex],keys=Object.keys(rows[0]||{}),per=15,pages=Math.ceil(rows.length/per);
      if(!rows.length){
        box.querySelector('.atl-rows').innerHTML='<p>No observations at this step. Advance one visit to see the first residual.</p>';
        return;
      }
      page=clamp(page,0,pages-1);
      const subset=rows.slice(page*per,(page+1)*per);
      box.querySelector('.atl-rows').innerHTML='<div class="atl-pager">'+
        '<button type="button" data-atl-page="prev" '+(!page?'disabled':'')+'>Previous</button>'+
        '<label>Page <input type="number" min="1" max="'+pages+'" value="'+(page+1)+'" aria-label="Page of data"></label>'+
        '<span>of '+pages+' · '+rows.length.toLocaleString('en')+' rows</span>'+
        '<button type="button" data-atl-page="next" '+(page===pages-1?'disabled':'')+'>Next</button></div>'+
        '<div class="atl-scroll" tabindex="0" role="region" aria-label="Numerical data, scroll for more columns"><table><thead><tr>'+
        keys.map(k=>'<th scope="col">'+clean(k)+'</th>').join('')+'</tr></thead><tbody>'+
        subset.map(row=>'<tr>'+keys.map(k=>'<td>'+clean(row[k]===''||row[k]==null?'—':row[k])+'</td>').join('')+'</tr>').join('')+
        '</tbody></table></div><p>Blank measurements appear as a dash. Data CSV saves the complete model table.</p>';
    }
    root.addEventListener('click',e=>{
      const b=e.target.closest('[data-atl-view],[data-atl-page]');if(!b)return;
      e.preventDefault();
      if(b.dataset.atlView)steer(b.dataset.atlView);
      if(b.dataset.atlPage){
        page+=b.dataset.atlPage==='next'?1:-1;readRows();
        const btn=$('[data-atl-page="'+b.dataset.atlPage+'"]');
        (btn?.disabled?$('.atl-pager input'):btn)?.focus({preventScroll:true});
      }
    });
    root.addEventListener('input',e=>{if(e.target.hasAttribute('data-atl-alpha'))adjust({opacity:+e.target.value/100});});
    root.addEventListener('change',e=>{
      if(e.target.matches('.atl-rowsel')){tableIndex=+e.target.value;page=0;readRows();return;}
      if(!e.target.closest('.atl-pager'))return;
      page=Math.round(+e.target.value||1)-1;readRows();
      $('.atl-pager input')?.focus({preventScroll:true});
    });
    function refresh(){
      sync();
      r=compute(n,s);
      $('.atl-figures').innerHTML=r.panels.map((p,i)=>
        '<figure><h4>'+clean(p.title)+'</h4><div class="atl-orbit" tabindex="0" role="group" aria-label="'+clean(p.title)+' · 3D plot" aria-describedby="'+id+'-tip"></div><figcaption>'+clean(p.note)+'</figcaption></figure>').join('');
      repaint();readRows();
      $('.atl-metrics').innerHTML=r.values.map(([k,v])=>'<div><dt>'+clean(k)+'</dt><dd>'+clean(v)+'</dd></div>').join('');
      $('.atl-observe').textContent=r.insight;
      $('.atl-diagnostic').textContent=r.diagnostic;
      options.onStateChange?.({...s});
    }
    function render(){
      const [question,hint,equation,method,pseudocode,limit]=text(),t=fields().find(c=>c.play);
      const isArchive=s.mode==='archive';
      let mode='';
      if(archiveControls[n]){
        mode='<div class="atl-toggle" role="group" aria-label="Source of results">'+
          ['archive','explore'].map(key=>'<button type="button" data-atl="'+key+'" aria-pressed="'+(s.mode===key)+'">'+(key==='archive'?'Paper results':'Explore model')+'</button>').join('')+'</div>';
      }
      root.innerHTML='<div class="atl-source">'+mode+'<span>'+(isArchive?'Exact archived values · Synthetic':'Live calculation · Synthetic')+'</span></div>'+
        '<h3 class="atl-question">'+clean(question)+'</h3><p class="atl-hint">'+clean(hint)+'</p>'+
        '<div class="atl-toolbar">'+
          (t?action('play','Play','atl-solid')+action('back','− Step')+action('forward','+ Step'):'')+
          (n===6?action('match','Match baseline','atl-solid'):'')+
          (fields().some(c=>c.key==='seed')?action('resample','New noise sample'):'')+
          action('reset','Reset')+
          '<a href="#term/'+terms[n]+'" data-atl="term">'+clean(names[n])+' ↗</a></div>'+
        '<div class="atl-controls">'+fields().map(control).join('')+'</div>'+
        cameraControls()+'<div class="atl-figures"></div><dl class="atl-metrics" aria-live="polite" aria-atomic="true"></dl>'+
        '<p class="atl-observe"></p>'+
        (isArchive&&n===8?'<p class="atl-keys"><strong>A</strong> Broad prior · <strong>B</strong> Population prior · <strong>C</strong> B + assay · <strong>D</strong> B + noisier assay · <strong>E</strong> C with reversed link · <strong>F</strong> Two radii · <strong>G</strong> F + assay</p>':'')+
        '<details class="atl-method" '+(options.research?'open':'')+'><summary>Method, assumptions and checks</summary>'+
        '<p class="atl-equation">'+clean(equation)+'</p><p>'+clean(method)+'</p><code>'+clean(pseudocode)+'</code>'+
        '<p class="atl-diagnostic"></p><p><strong>Limitations.</strong> '+clean(limit)+'</p></details>'+
        '<details class="atl-data"><summary>Read numerical data</summary><label class="atl-which">Table <select class="atl-rowsel" aria-label="Numerical table"></select></label><div class="atl-rows"></div></details>'+
        '<div class="atl-files" aria-label="Save or restore this experiment">'+
        action('csv','Data CSV')+action('json','Settings JSON')+action('load','Load settings')+action('svg','Figure SVG')+action('png','Figure PNG')+
        '<input hidden type="file" accept=".json,application/json" aria-label="Load lab settings"></div>'+
        '<p class="atl-status" role="status" aria-live="polite"></p>';
      contacts.clear();page=0;tableIndex=0;
      $('.atl-data').addEventListener('toggle',()=>{if(!dead&&$('.atl-data').open){stop();readRows();}});
      if(t)$('[data-atl="play"]').setAttribute('aria-pressed','false');
      refresh();
    }
    function step(sign){
      const c=fields().find(x=>x.play);if(!c)return;
      s[c.key]=+clamp(s[c.key]+sign*c.step,c.min,c.max).toFixed(6);
      if(s[c.key]===c.max)stop();
      refresh();
    }
    root.addEventListener('input',e=>{
      const key=e.target.dataset.atlKey;if(!key)return;
      stop();
      s[key]=e.target.tagName==='SELECT'?e.target.value:Number(e.target.value);
      refresh();
    });
    root.addEventListener('change',async e=>{
      if(e.target.type!=='file'||!e.target.files?.length)return;
      stop();
      const f=e.target.files[0];e.target.value='';
      try{
        if(f.size>32768)throw Error('Settings files must be smaller than 32 KB.');
        const incoming=JSON.parse(await f.text());
        if(dead)return;
        const next=restore(n,incoming);s=next;render();say('Settings restored.');
      }catch(error){say('Settings unchanged. '+(error instanceof SyntaxError?'The file is not valid JSON.':error.message));}
    });
    root.addEventListener('click',async e=>{
      const b=e.target.closest('[data-atl]');if(!b||dead)return;
      const key=b.dataset.atl;
      if(key==='term'){
        if(options.onTerm){e.preventDefault();options.onTerm(terms[n]);}
        return;
      }
      e.preventDefault();
      if(key==='play'){
        if(timer!==null){stop();return;}
        const t=fields().find(c=>c.play);
        if(s[t.key]===t.max){s[t.key]=t.min;refresh();}
        b.textContent='Pause';b.setAttribute('aria-pressed','true');
        timer=setInterval(()=>step(1),n===12?1300:480);return;
      }
      stop();
      const file='atlas-'+String(n).padStart(2,'0')+'-'+s.mode;
      switch(key){
        case 'explore': case 'archive':
          if(s.mode!==key){s=defaults(n,key);render();$('[data-atl="'+key+'"]').focus({preventScroll:true});}
          break;
        case 'resample':s.seed=s.seed%999+1;refresh();break;
        case 'match':
          s.age=clamp(Math.round(120/s.scale)/2,20,120);refresh();
          say('Age matched to the nearest half-day on the slider.');break;
        case 'forward':step(1);break;
        case 'back':step(-1);break;
        case 'reset':s=defaults(n,s.mode);refresh();say('Default settings restored.');break;
        case 'load':$('input[type="file"]').click();break;
        case 'json':download(file+'.json',JSON.stringify({schema:'atlas-lab/1',lab:n,state:s},null,2),'application/json');break;
        case 'csv':download(file+'.csv',csv(r.rows),'text/csv;charset=utf-8');break;
        case 'svg':download(file+'.svg',figure(n,s,r),'image/svg+xml');break;
        case 'png':
          try{await savePNG(file+'.png',figure(n,s,r));}catch(error){say('PNG export unavailable. The SVG export also works offline.');}
          break;
      }
    });
    const onVisibility=()=>{if(document.hidden)stop();};
    document.addEventListener('visibilitychange',onVisibility);
    const dispose=()=>{stop();dead=true;clearTimeout(settle);if(frame)cancelAnimationFrame(frame);contacts.clear();document.removeEventListener('visibilitychange',onVisibility);root.remove();};
    dispose.getState=()=>({...s});
    render();if(warning)say(warning);
    return dispose;
  }
  host.AtlasLab=Object.freeze({mount,defaults,restore,controls,compute,numeric,figure,perspective,baseCamera,panelRows});
})(window);
