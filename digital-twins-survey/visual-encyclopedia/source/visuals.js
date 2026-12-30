
const range=n=>Array.from({length:n},(_,i)=>i);
const pathOrders=A.guides.paths,eqs=A.equations||[],eqIndex=Object.fromEntries(eqs.map(e=>[e.id,e]));
const customLab={'growth-rate':1,'cell-density':1,'inverse-problem':6,'structural-identifiability':6,'diffusion-tensor':2,'posterior':7,'credible-interval':7,'molecular-surrogate':8,'radiogenomics':9,'spatial-biopsy':9,'fiber-tract':2,'dti':2,'gray-dose':10,'fractionation':10,'radiosensitivity':10,'radiotherapy':10,'recurrence-coverage':11,'target-volume':11,'mass-effect':5,'margin':11,'dose-boost':11,'updated-twin':12,'fisher-kpp':1,'curvature':4,'threshold':3};
function labFor(id){let num=labIds.indexOf(id);return num>=0?num+1:customLab[id]||eqIndex[id]?.lab||domainLabs[T[id]?.domain??0]}

const teachingFlows={...A['clinical-plates'],...A['methods-plates'],...A['extensions-plates']};
function sceneType(t){
 let id=t.id,f=t.visual;
 if(['radiogenomics','molecular-surrogate','molecular-annotation','molecular-conditioning','spatial-transcriptomics','habitat'].includes(id))return 'mapped';
 if(['digital-twin','updated-twin','data-assimilation','validated-forecast','conditional-forecast','persistence-forecast','personalized-simulator'].includes(id))return 'twin';
 if(['dice','jaccard-index','hausdorff','surface-distance','boundary-displacement'].includes(id))return 'overlap';
 if(['adc','dwi'].includes(id))return 'water';
 if(['fractionation','linear-quadratic','radiosensitivity'].includes(id))return 'survival-dose';
 if(['angiogenesis','hypoxia','bbb','permeability','dce','dsc'].includes(id))return 'vessels';
 if(['codeletion','amplification','egfr','cdkn2a-b','pdgfra'].includes(id))return 'copies';
 if(['forecast-origin','forecast-horizon','confounding','updated-twin','temporal-holdout'].includes(id))return 'timeline';
 if(['cell-density','heterogeneity','go-or-grow','multispecies-model','hybrid-model','agent-based-model','cellular-automaton','gene-expression'].includes(id))return 'cells';
 if(['training-set','test-set','validation-set','cross-validation','statistical-unit','selection-bias','data-leakage','cohort-overlap'].includes(id))return 'trial';
 if(['cortex','gray-matter','white-matter','ventricles','csf','dti','brainstem','corpus-callosum','brain-parenchyma'].includes(id))return 'anatomy';
 if(['registration','anatomy','mri','tissue','contours','map','dose','tract'].includes(f)&&f!=='registration')return 'anatomy';
 if(t.domain===9&&['curve','wave'].includes(f))return 'ridge';
 if(['growth-rate','carrying-capacity','logistic-growth','gompertz-growth','compartment-model','forward-euler'].includes(id))return 'growth';
 if(['nonenhancing','necrosis','infiltration','edema','resection-cavity'].includes(id))return 'anatomy';
 return f
}
const diagramText={
 mapped:['Sampling position','The orange sphere selects a neighborhood within a synthetic imaging volume. A curved link pairs the region with a molecular assay, shown as a helix. The illustration assumes a match. It establishes no imaging–genotype association.'],
 twin:['Second observation','Two teal volumes represent successive observations. Beyond the decision plane, the purple mesh is a previous forecast and the orange volume is a revised forecast. Change the second observation to see the revision. The radii are illustrative.'],
 overlap:['Separation','The orange and teal surfaces enclose two masks of identical shape. As the centers separate, their overlap decreases and their boundaries move apart. Rotate to distinguish true overlap from overlap in projection.'],
 anatomy:['Tissue opacity','The outer blue surface comes from the MNI population template. Warm regions model tumor tissue and the cyan shell represents edema. These are schematic compartments. Open the viewer to isolate layers.'],
 water:['Apparent diffusivity','Height represents relative water signal as diffusion weighting increases from left to right. Orange varies with ADC. Teal is a fixed reference.'],
 'survival-dose':['Dose per fraction','Relative surviving fraction falls with cumulative dose. Orange varies with dose per fraction. Teal fixes 2 Gy in the illustrative linear–quadratic model.'],
 vessels:['Escape fraction','Red particles remain within the vessel. Purple particles outside the wall illustrate leakage into tissue. Leakage alone does not identify a mechanism or measure oxygen.'],
 copies:['Copy number','Two schematic chromosome groups with the same locus length. The orange group changes in copy number. Specific arm losses require a more detailed assay.'],
 genes:['Marked sites','A schematic double helix. Orange spheres mark positions along a sequence. A site can be interrogated for a sequence or chemical change.'],
 biopsy:['Sampling position','The transparent sphere selects a region within a mixed cell population. Move it to examine how sample composition can change without altering any cells.'],
 cells:['Cell mixture','Colored shells surround cell nuclei in a small tissue volume. Color distinguishes two synthetic states. No genotype is implied.'],
 evolution:['Relative abundance','A synthetic population contains two distinguishable states. Shifting the balance alone cannot identify selection or switching.'],
 tissue:['Layer opacity','Translucent shells distinguish an unobserved state from its exterior boundary.'],
 curve:['Departure from reference','Orange varies against a fixed teal reference. Horizontal position is the input and height the scaled response. Depth separates the two model series.'],
 growth:['Growth rate','Height shows a normalized fraction against increasing time. Orange changes the growth rate. Teal uses a fixed logistic curve with the same upper limit.'],
 ridge:['Rate sensitivity','Height shows squared mismatch across two candidate parameter directions. A broad valley allows quite different estimates to explain the data.'],
 distribution:['Observation location','Gray represents a Gaussian prior, orange a likelihood and teal the resulting posterior. Height is scaled separately. Depth separates the three curves.'],
 field:['Spread','Nested translucent surfaces are levels of a synthetic concentration field. Directional bias elongates the level sets along a preferred axis.'],
 timeline:['Decision time','From left to right, each sphere represents a visit. Solid observations are available. Translucent visits lie beyond the marked origin.'],
 contour:['Boundary deformation','A closed surface encloses a three-dimensional region. The thin outer mesh makes changes in local boundary shape visible.'],
 geometry:['Shape and elongation','The inner body and its wire surface show extent and boundary in three dimensions. Rotate the model to separate length from projected size.'],
 grid:['Grid resolution','The same spatial domain can be partitioned at multiple resolutions. The orange cell represents one volume element.'],
 registration:['Deformation','A synthetic focus displaces a connected grid of landmarks. The displacement attenuates with distance.'],
 mesh:['Mesh density','A triangulated approximation of a curved surface. Increasing the number of elements changes the discretization.'],
 network:['Inspect stage','A simplified feed-forward computation. Nodes stand for features and links show possible information flow. Layer sizes are illustrative.'],
 wave:['Front displacement','Successive sigmoid profiles are separated in depth. The earliest is gray and the latest is orange. These illustrate a moving front, not an exact solution.'],
 trial:['Group boundary','Columns represent individuals and vertically aligned spheres their repeated visits. Group assignment keeps each individual intact.'],
 comparison:['Group boundary','Each column is a person and each sphere a visit. Two colors indicate different groups in a comparison.'],
 dataset:['Available visits','Each column represents a participant. Filled observations at different times are available. Faint observations are missing. Counts are illustrative.'],
 signal:['Peak amplitude','A synthetic response surface over position and spectral offset. Height is relative signal. Peaks are illustrative and carry no specific diagnostic assignment.'],
 survival:['Censoring time','Vertical drops represent events. The orange cross marks a censoring time on a plateau. This illustrative curve is not a cohort estimate.']
};
function describe(t,u=50){
 let type=sceneType(t),[knob,caption]=diagramText[type]||diagramText.geometry;
 if(type==='anatomy'){
 if(['white-matter','gray-matter','cortex','csf','brain-parenchyma','ventricles','corpus-callosum','brainstem'].includes(t.id))caption='Healthy MNI reference anatomy. Pale gold traces white matter, lavender shows gray matter, and blue marks estimated central fluid spaces. The envelope is translucent.';
 if(t.visual==='mri')caption='A T1 section in its three-dimensional reference frame. This population template illustrates localization, without simulating alternative imaging sequences.';
 if(t.id==='threshold'){knob='Visibility cutoff';caption='Increasing the threshold contracts the visible synthetic core while the underlying field stays fixed.'}
 if(t.visual==='dose')caption='The outer gold shell represents a candidate treatment region around a simulated lesion. It is not a dose calculation.';
 }
 const notes={
 'enhancing-tumor':'The vermilion shell represents a region labeled by enhancement. Contrast uptake does not establish a boundary of viable tumor.',
 'nonenhancing':'The orange inner shell represents a region without visible contrast uptake. A lack of enhancement does not establish a lack of tumor cells.',
 'tumor-core':'The colored inner compartments form an illustrative core. Their outer boundary excludes the more extensive edema envelope.',
 'whole-tumor':'The cyan outer boundary includes the simulated core and the surrounding signal abnormality. The definition of this composite label depends on the annotation protocol.',
 'edema':'The cyan shell represents surrounding edema. The gold margin illustrates potentially overlapping infiltration. Their concentric arrangement is schematic.',
 'infiltration':'The gold region represents possible extension beyond the enhancing boundary. Its extent illustrates an assumption about unseen cells.',
 'necrosis':'The dark central volume illustrates necrosis. Its extent here is synthetic. A dark center on MRI alone cannot establish a histologic diagnosis.',
 'molecular-surrogate':'The colored neighborhood illustrates an image feature used to estimate a molecular property. The helix represents an assay target. The proxy requires separate validation against measured tissue.',
 'molecular-annotation':'An assay is linked to a region after the image model has been fitted. Adding this interpretation leaves the model parameters unchanged.',
 'molecular-conditioning':'The link identifies a candidate measurement for a regional model. Conditioning requires the measured assay to alter a parameter or its prior. Pairing alone is insufficient.',
 'spatial-transcriptomics':'The sphere locates a tissue sample within a synthetic image. The helix stands for the molecular analysis. Real spatial assays retain coordinates for each measured spot.',
 'persistence-forecast':'The latest observed volume in teal can be carried forward as a baseline. The orange volume is a competing growth forecast. Compare the sizes as the latest observation changes.',
 'validated-forecast':'The orange forecast changes with the latest teal observation. Validation would require comparing it against a later independent measurement, which is not shown.',
 'fiber-tract':'The curves illustrate a possible bundle of fibers in a healthy reference brain. They are drawn from a mathematical path and do not reconstruct individual axons.',
 'dti':'The synthetic bundle illustrates a preferred orientation in a reference brain. These paths are not estimated from diffusion measurements.',
 'mass-effect-model':'The orange focus displaces a 3D grid of points. Turning up the deformation shifts nearby landmarks most. This geometric example does not solve tissue mechanics.'
 };
 if(notes[t.id])caption=notes[t.id];
 if(t.id==='mass-effect-model')knob='Deformation';
 if(['fiber-tract','dti'].includes(t.id))knob='Bundle spread';
 if(t.id==='predictive-calibration')caption='The teal diagonal is perfect calibration. Orange maps predicted probability to observed frequency. The layers are offset in depth for comparison.';
 if(t.id==='u-net')caption='Purple connections bridge encoder and decoder stages at the same scale. Vertical position separates features. This is a schematic network.';
 if(t.id==='tumor-purity'){knob='Sampling position';caption=diagramText.biopsy[1]}
 return {knob,caption}
}
function diagramData(t,u=50){
 let id=t.id,kind=sceneType(t),q=u/100;
 if(kind!=='anatomy')return {u,kind};
 let healthy=['gray-matter','cortex','white-matter','ventricles','csf','corpus-callosum','brainstem','brain-parenchyma','meninges','atlas','eloquent-tissue','dti','fiber-tract'].includes(id);
 let layers={cortex:.065+.54*q,white:.08,gray:0,ventricles:.48,edema:.17,enhancing:.57,nonenhancing:.56,infiltration:.22,necrosis:.94};
 if(healthy)Object.assign(layers,{cortex:.085+.34*q,white:id==='white-matter'||id==='corpus-callosum'?.77:.18,gray:['cortex','gray-matter'].includes(id)?.73:.08,ventricles:.85,edema:0,enhancing:0,nonenhancing:0,infiltration:0,necrosis:0});
 if(t.visual==='mri')Object.assign(layers,{plane0:.82,plane2:.46,cortex:.18+.38*q});
 if(t.visual==='map')layers.molecular=.88;
 if(t.visual==='dose'||['margin','clinical-target','planning-target','target-volume','recurrence-coverage'].includes(id))layers.target=.32;
 if(id==='edema')layers.edema=.64;
 if(id==='nonenhancing')Object.assign(layers,{nonenhancing:.89,enhancing:.2,edema:.08,infiltration:.09});
 if(id==='enhancing-tumor')Object.assign(layers,{enhancing:.88,nonenhancing:.23,edema:.06,infiltration:.08});
 if(id==='tumor-core')Object.assign(layers,{edema:0,infiltration:0,enhancing:.76});
 if(id==='whole-tumor')Object.assign(layers,{edema:.5,infiltration:.13});
 if(['fiber-tract','dti'].includes(id))Object.assign(layers,{tract:q,cortex:.18,white:.04,gray:0,ventricles:.34});
 if(id==='necrosis')Object.assign(layers,{enhancing:.23,nonenhancing:.16,cortex:.06+.21*q});
 if(id==='infiltration')layers.infiltration=.54;
 if(id==='threshold')Object.assign(layers,{cortex:.18,edema:0,infiltration:0});
 return {layers,pos:[-44,14,30],threshold:id==='threshold'?.12+q*.7:.33}
}
function fillDiagram(g,t,o){
 let f=o.kind,q=o.u/100,id=t.id;
 const teal=0x08797d,orange=0xe05d27,ink=0x15344a,purple=0x7d50ad,ice=0x9dcacb,white=0xe8f4f4;
 const {sin,cos,exp,PI:pi}=Math, seq=(n,fn)=>range(n).forEach(fn);
 const b=(p,r,c,a)=>ball(g,p,r,c,a),tube3=(v,c,r,a)=>tube(g,v,c,r,a),cube=(pos,size,c,a)=>put(g,new M.BoxGeometry(...size),mat(c,a),...pos);
 const bar=(fn,y,color,opacity=.56,steps=48)=>{
 let v=[],f=[],pts=[];for(let i=0;i<=steps;i++){let x=i/steps,z=fn(x)*92-45,n=i*2;v.push(-82+164*x,y,-45,-82+164*x,y,z);pts.push([-82+164*x,y,z]);if(i)f.push(n-2,n-1,n,n-1,n+1,n)}
 let G=new M.BufferGeometry();G.setAttribute('position',new M.Float32BufferAttribute(v,3));G.setIndex(f);G.computeVertexNormals();put(g,G,mat(color,opacity,{side:M.DoubleSide}));tube3(pts,color,1.3,1)
 };
 function frame(){for(let p of [[86,-38,-45],[-82,45,-45],[-82,-38,55]])tube3([[-82,-38,-45],p],ink,.6,.85)}
 if(f==='mapped'){
  // A local signal in one 3D sample is paired with an assay. The helix is schematic.
  const site=[-42+(q-.5)*53,-12+10*sin(4*q),15*cos(3*q)];
  let region=b([-42,0,0],[43,35,46],teal,.14);region.renderOrder=3;
  seq(68,i=>{
   const a=i*2.39996,u=(i+.5)/34-1,r=36*Math.sqrt(1-u*u)*(.58+.42*(i%7)/6);
   const p=[-42+r*cos(a),.8*r*sin(a),37*u],local=Math.hypot(...p.map((x,j)=>x-site[j]))<17;
   let voxel=cube(p,[7,7,7],local?orange:teal,local?.9:.35);voxel.renderOrder=1
  });
  const point=b(site,17,orange,.35);point.renderOrder=4;
  const helix=(i,j)=>[58+15*sin(.5*i+j*pi),15*cos(.5*i+j*pi),i*4.5-45];
  seq(2,j=>tube3(range(21).map(i=>helix(i,j)),j?purple:teal,2.4,.84));
  seq(11,i=>tube3([helix(2*i,0),helix(2*i,1)],ice,1.3,.73));
  const end=helix(10,0);b(end,5,orange,1);tube3([site,[6,-33,site[2]+12],end],orange,1.25,.84);
 }else if(f==='twin'){
  // A measurement at the second visit revises a projected radius.
  const radius=14+14*q;
  const snapshots=[[-68,0,0,13,teal],[-18,0,0,radius,teal],[51,0,0,Math.min(36,2*radius-9),orange]];
  tube3([[-84,0,-43],[84,0,-43]],ink,.95,.72);
  for(const [x,y,z,r,col] of snapshots){
   b([x,y,z],[r,.82*r,1.08*r],col,.34);
   b([x,y,z],[.58*r,.51*r,.65*r],col,.77);
   tube3([[x,0,-47],[x,0,-39]],col,1.6,.89)
  }
  const boundary=put(g,new M.SphereGeometry(1,18,12),mat(purple,.33,{wireframe:true}),51,0,0,3);
  boundary.scale.set(26,21,28);
  cube([13,0,0],[.7,66,100],purple,.2)
 }else if(f==='overlap'){
  let offset=5+76*q;
  for(let i=0;i<2;i++){
   let center=[(i-.5)*offset,(i-.5)*13,0],color=i?orange:teal;
   b(center,[42,35,39],color,.4);
   let wire=put(g,new M.SphereGeometry(1,20,13),mat(color,.45,{wireframe:true}),...center,3);
   wire.scale.set(42,35,39);
   b(center,3.8,color,.95)
  }
  tube3([[-offset/2,-6.5,0],[offset/2,6.5,0]],ink,1.25,.93)
 }else if(f==='vessels'){

 let tubeG=new M.CylinderGeometry(21,21,163,40,1,true);let v=put(g,tubeG,mat(0x55abb1,.32,{side:M.DoubleSide}),0,0,9);v.rotation.z=pi/2;
 seq(8,i=>{let ring=put(g,new M.TorusGeometry(21,.85,8,36),mat(teal,.67),-77+i*22,0,9);ring.rotation.y=pi/2});
 seq(32,i=>{b([i*4.85-74,10*sin(i*2),8+12*cos(i*23)],[5.3,4,2.4],0xbe3c28,.9);if(i<q*32)b([-77+i*5,25*sin(i),-20-(i*7%30)],2.8,purple,.82)})
 }else if(f==='genes'||f==='copies'){
 if(f==='copies'){seq(2,j=>{let n=j?(id==='codeletion'||id==='cdkn2a-b'?Math.round(q*2):2+Math.floor(q*5)):2;seq(n,i=>{let x=(j?39:-47)+(i-(n-1)/2)*13;for(let sign of [-1,1])tube3([[x+4*sign,0,-45],[x+2*sign,3,-27],[x,0,4],[x+4*sign,2,43]],j?orange:teal,3.8,.82)})})}
 else{const p=(i,j)=>[i*5-80,24*cos(i*.39+j*pi),24*sin(i*.39+j*pi)];
 seq(2,j=>tube3(range(33).map(i=>p(i,j)),j?purple:teal,3.4,.88));seq(17,i=>{tube3([p(i*2,0),p(i*2,1)],ice,1.75,.65);if(i/16<=q)b(p(i*2,1),5.2,orange,.98)})}
 }else if(['biopsy','cells','evolution'].includes(f)){
 const sample=f==='biopsy'||id==='tumor-purity',center=-54+108*q;
 seq(72,i=>{let x=(i%8)*20-70+3*sin(i),y=Math.floor(i/24)*22-22+3*cos(i),z=(Math.floor(i/8)%3)*24-24+4*sin(7*i),hit=sample?x>23*sin(i):(i*31%73)/72<q;
 let c=hit?orange:teal;b([x,y,z],[9.1,8.4,8.8],c,.29);b([x+1,y,z],4,c,.96)});
 if(sample){b([center,0,0],33,0x825bbd,.32);let a=put(g,new M.TorusGeometry(33,1.15,8,40),mat(purple),center,0,0);a.rotation.x=pi/2}
 }else if(['grid','mesh','registration'].includes(f)){
 let n=3+Math.round(q*5),warp=f==='registration'||id==='mass-effect-model'||id==='jacobian-determinant';
 if(f==='mesh'&&!warp){
 let sphere=new M.SphereGeometry(1,n*2,n+1);let shell=put(g,sphere,mat(ice,.35));shell.scale.set(74,49,45);
 let net=put(g,sphere,mat(teal,.78,{wireframe:true}));net.scale.copy(shell.scale);b([0,0,5],23,orange,.63)
 }else{
 const pt=(i,j,h)=>{let x=148*(i/n-.5),y=(j/n-.5)*95,z=(h/n-.5)*81,d=Math.hypot(x+18,y,z),s=warp?1+q*.92*exp(-d*d/1400):1;return [(x+18)*s-18,y*s,z*s]};
 seq(3,k=>seq(n+1,i=>seq(n+1,j=>{let pts=range(n+1).map(l=>k===0?pt(l,i,j):k===1?pt(i,l,j):pt(i,j,l));tube3(pts,k===0?teal:ink,k===0?.45:.31,.5)})));
 if(warp)b([-18,0,0],14+q*7,orange,.83);else cube(pt(Math.floor(n/2)+.5,Math.floor(n/2)+.5,Math.floor(n/2)+.5),[148/n,95/n,81/n],orange,.8)}
 }else if(f==='network'){
 const sizes=id==='u-net'?[7,5,3,5,7]:[5,7,5,3,2],pos=(i,j)=>[i*36-72,11*(j%2)-5,(j-(sizes[i]-1)/2)*15];seq(5,i=>seq(sizes[i],j=>{
 let p=pos(i,j);b(p,5.75,i===Math.round(q*4)?orange:teal,.91);
 if(i)seq(sizes[i-1],k=>tube3([pos(i-1,k),p],ink,.45,.25))
 }));if(id==='u-net')seq(2,i=>tube3([pos(i,0),[0,-38,-58+18*i],pos(4-i,0)],purple,1.9,.92))
 }else if(['trial','comparison','dataset'].includes(f)){
 let split=Math.round(q*6)+2;seq(10,i=>{let x=-74+i*16.5,y=12*sin(.85*i);tube3([[x,y,-35],[x,y,35]],ink,.9,.42);seq(3,j=>b([x,y,34-j*34],6.5,i<split?teal:purple,f==='dataset'&&j>q*2?.09:.91))});
 cube([-82+16.5*split,0,0],[1,60,101],orange,.44)
 }else if(f==='timeline'){
 let n=Math.round(3*q)+1;seq(5,i=>{let pos=[(i-2)*37,0,9*sin(i)+5*i];if(i)tube3([[(i-3)*37,0,9*sin(i-1)+5*(i-1)],pos],ink,1.2,.73);b(pos,10,i<=n?teal:orange,i<=n?.91:.22)});cube([(n-2)*37,0,0],[.9,68,95],purple,.32)
 }else if(f==='field'||f==='geometry'||f==='contour'){
 if(f==='field'){
 let a=b([-48,0,0],23,teal,.35);b([-48,0,0],11,teal,.85);
 seq(5,i=>{let s=1-i*.15,n=b([39,0,0],[(32+23*q)*s,(28-8*q)*s,(26-8*q)*s],i===4?orange:teal,.14+i*.095);n.rotation.y=-.63;n.renderOrder=5-i})
 }else{
 let G=new M.SphereGeometry(1,36,24),a=G.attributes.position;seq(a.count,i=>{let x=a.getX(i),y=a.getY(i),z=a.getZ(i),k=1+.1*sin(6*x)*cos(y*4)*sin(z*4);a.setXYZ(i,(51+29*q)*x*k,42*y*k,(52-17*q)*z*k)});G.computeVertexNormals();put(g,G,mat(teal,.37));put(g,G,mat(ink,.19,{wireframe:true}));
 tube3([[-70,0,0],[70,0,0]],orange,1.15);b([0,0,0],6,orange);
 if(['topology','connected-component'].includes(id))b([63,18,30],11,purple,.7)}
 }else if(f==='ridge'||f==='signal'){
 frame();let G=new M.PlaneGeometry(158,82,38,23),a=G.attributes.position;seq(a.count,i=>{let x=a.getX(i)/79,y=a.getY(i)/41,z=f==='ridge'?Math.min(1,.15*(x+y)**2+q*.83*(x-y)**2):exp(-9*(x*x+y*y))*q+.75*exp(-20*((x-.52)**2+(y-.32)**2));a.setZ(i,-44+90*z)});G.computeVertexNormals();put(g,G,mat(teal,.56,{side:M.DoubleSide}));put(g,G,mat(ink,.24,{wireframe:true}))
 }else{
 frame();
 if(f==='wave'){seq(3,i=>bar(x=>1/(1+exp((x-.22-(.22+.46*q)*i/2)/.068)),27-i*27,[0x7c96a0,teal,orange][i],.44))}
 else if(f==='distribution'){
 let mu=.23+.56*q;let gaussian=(m,s)=>v=>exp(-.5*((v-m)/s)**2);
 bar(gaussian(.38,.19),31,0x81929b);bar(gaussian(mu,.135),0,orange);bar(gaussian((.38/.19**2+mu/.135**2)/(1/.19**2+1/.135**2),.11),-30,teal,.65)
 }else if(f==='water'||f==='survival-dose'){let k=f==='water'?2.7:2.8,h=f==='water'?.4+3*q:10*(.22+.03*(1+3*q));bar(x=>exp(-k*x),22,teal);bar(x=>exp(-h*x),-22,orange)}
 else if(f==='growth'){bar(x=>1/(1+19*exp(-7*x)),20,teal);bar(x=>id==='gompertz-growth'?exp(-3*exp(-(1+5*q)*x)):1/(1+19*exp(-(2+10*q)*x)),-20,orange)}
 else if(f==='survival'){let n=1+Math.round(6*q);seq(9,i=>{let h=88-9*(i>n?i-1:i);cube([-73+i*18,0,-45+h/2],[18,30,h],teal,.49);if(i===n){let x=-73+i*18;cube([x,-17,h-45],[13,3,3],orange,1);cube([x,-17,h-45],[3,3,13],orange,1)}})}
 else{bar(x=>x,22,teal,.45);bar(x=>x**(.25+1.55*q),-22,orange,.56)}
 }
}


function sceneHTML(t,value=50,quiz=false){
 return `<div class="scene" data-scene="${t.id}" data-v="${value}"><canvas tabindex="0" role="img" aria-label="Interactive 3D ${quiz?'model':esc(t.term)}. Drag or use arrows to rotate. Scroll, pinch or press plus and minus to zoom."></canvas>${ctrl3()}<label class="see-through">Opacity <input type="range" min="15" max="100" value="90" aria-label="3D scene opacity"></label><p class="orbitguide">Drag to rotate · Scroll or pinch to zoom</p></div>`
}
function attachScene(el,t,val=50){
 let cv=$('canvas',el),o=diagramData(t,val),view=mountScene(cv,{kind:sceneType(t)==='anatomy'?'brain':'figure',term:t,config:o,alpha:.90});
 $('.see-through input',el).oninput=e=>view.opacity(+e.target.value/100);
 let sync=u=>{view.update(diagramData(t,u));el.dataset.v=u};
 return {...view,sync}
}
function diagramExport(cv,name,svg=false){
 cv=withAnatomyCredit(cv);
 if(!svg){canvasSave(cv,name+'.png');return}
 let text=`<svg xmlns="http://www.w3.org/2000/svg" width="${cv.width}" height="${cv.height+45}"><image width="${cv.width}" height="${cv.height}" href="${cv.toDataURL()}"/><text y="${cv.height+22}" x="8" font-family="sans-serif" fill="#15354b" font-size="12">${esc(T[name].term)} · 3D view · Educational illustration</text></svg>`;
 dl(name+'.svg',text,'image/svg+xml')
}
function plateText(t){
 let f=teachingFlows[t.id];return f?`<div class="conceptseq"><div class="row">${f.slice(0,3).map(esc).join(icon('arrow',15))}</div><p>${esc(f[3])}</p></div>`:''
}
