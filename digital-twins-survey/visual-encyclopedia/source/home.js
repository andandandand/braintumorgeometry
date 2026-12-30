
const topics=['cortex','glioblastoma','idh','mri','segmentation','radiogenomics','curvature','fisher-kpp','finite-volume','identifiability','posterior','u-net','digital-twin','radiotherapy','clinical-utility','brats'];
const stages=[['Observe','mri','MRI & tissue'],['Reconstruct','segmentation','Anatomy & shape'],['Infer','inverse-problem','Hidden parameters'],['Forecast','validated-forecast','Future growth'],['Treat','radiotherapy','Candidate plans'],['Update','data-assimilation','New observations']];
function home(){
 $main.innerHTML=`<div class="hero"><section class="herotext"><h1>From Images<br>to <em>Digital Twins</em></h1>
 <p>A Visual Encyclopedia of<br> Computational Neuro-Oncology</p>${searchBox(true)}
 <div class="suggest"><span>Try</span> ${['glioblastoma','radiogenomics','digital-twin'].map((id,i)=>link(id,['Glioblastoma','Radiogenomics','Digital twin'][i])).join('')}</div>
 <div class="row wrap entrybuttons">${routeBtn('dictionary',`Explore the atlas ${icon('arrow')}`,'solid')}${routeBtn('paths',`${icon('book')} Start learning`,'plain')}</div></section>
 <div class="plate"><div class="brainframe"><canvas aria-label="Rotatable MNI brain with synthetic tumor. Drag or use arrow keys to rotate. Scroll, pinch or press plus and minus to zoom. Home resets." tabindex="0" id="brain"></canvas>
 <a class="call label1" href="#term/cortex" data-anchor="-38,-34,61"><span>Cerebral cortex</span></a>
 <a class="call label2" href="#term/tumor-core" data-anchor="-53,15,32"><span>Tumor core</span></a>
 <a class="call label3" href="#term/infiltration" data-anchor="-49,-9,24"><span>Infiltration</span></a></div>
 <div class="platefoot"><span class="row">${icon('rotate',20)} Drag to rotate · Scroll or pinch to zoom</span><div class="row">${mini('minus','Zoom out')}${mini('plus','Zoom in')}${mini('reset','Reset orientation')}<a class="openviewer" href="#anatomy">${icon('expand',16)} Anatomy viewer</a></div></div>
 <div class="provenance">MNI ICBM 152 · Synthetic tumor overlay</div></div></div>
 <section class="journey"><div class="spread row"><h2>From scan to decision</h2><a href="#paths">All learning paths ${icon('arrow',16)}</a></div>
 <div class="stages">${stages.map(([name,id,desc],i)=>`<a href="#term/${id}"><span class="stageindex">0${i+1}</span><strong>${name}</strong><span>${desc}</span>${i<5?icon('arrow',21):''}</a>`).join('')}</div></section>
 <section class="section"><div class="row spread wrap"><h2>Explore by discipline</h2><span class="quiet">${terms.length} terms across ${domains.length} domains</span></div>
 <div class="disciplines">${domains.map((name,i)=>`<a href="#dictionary/${i}"><span>${name}</span><small>${terms.filter(t=>t.domain===i).length}</small>${icon('arrow',16)}</a>`).join('')}</div></section>
 <section class="section feature"><div><h2>One image, two futures</h2><p>Two tumors can have identical boundaries today and very different volumes in 40 days. Which measurement would help you tell them apart?</p>${routeBtn('lab/1','Run the growth experiment '+icon('arrow'),'solid')}</div><div><h2>What does the evidence show?</h2><p>Examine what each of the 155 selected studies measured, which information the model used and what its evaluation can establish.</p>${routeBtn('framework','Explore the evidence '+icon('arrow'))}</div></section>`;
 wireSearch($main);
 const view=mountScene($('#brain'),{kind:'brain',home:true});action.reset=view.reset;action.plus=()=>view.zoom(1.16);action.minus=()=>view.zoom(1/1.16);dispose=view.dispose;
}
