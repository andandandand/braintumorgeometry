
const tissueList=[
 ['cortex','Brain envelope','#8cabb9',34,'cortex'],['gray','Gray matter','#9278b5',4,'gray-matter'],['white','White matter','#cdaf77',7,'white-matter'],['ventricles','Ventricles','#348db1',57,'ventricles'],
 ['necrosis','Necrotic core','#57354a',96,'necrosis'],['nonenhancing','Nonenhancing tissue','#fa8937',55,'nonenhancing'],['enhancing','Enhancing rim','#e64b12',61,'enhancing-tumor'],['infiltration','Infiltrative margin','#e5a528',25,'infiltration'],['edema','Edema envelope','#16a0ac',17,'edema'],['molecular','Molecular regions','#8144b2',0,'heterogeneity'],['target','Treatment target','#d7a312',0,'target-volume'],['volume','Density volume','#167b78',0,'cell-density'],
 ['plane0','Axial T1 plane','#698097',0,'mri'],['plane1','Coronal T1 plane','#698097',0,'mri'],['plane2','Sagittal T1 plane','#698097',0,'mri']];
function anatomy(){
 $main.innerHTML=pageHead('Anatomy viewer','Rotate the brain, inspect the nested compartments and reveal MRI sections. All pathology is synthetic.',routeBtn('term/coordinate-frame','Orientation guide '+icon('arrow')))+`
 <div class="presets row wrap">${['All tissues','Healthy anatomy','Tumor only','MRI planes','Density volume','Treatment target'].map((t,i)=>btn('preset'+i,t,'small'+(!i?' active':''))).join('')}</div>
 <div class="volume-layout"><div><div class="glassbox"><div class="screen" id="viewer3"><canvas id="brain" aria-label="Three-dimensional layers. Drag or use arrows to rotate. Scroll, pinch or press plus and minus to zoom. Home resets." tabindex="0"></canvas>
 <div class="row wrap toolbar">${['Left','Front','Top','Oblique'].map((x,i)=>btn('cam'+i,x,'small')).join('')}${ctrl3()}${mini('move','Pan instead of rotating')}${mini('download','Export current view as PNG')}</div>
 <p class="quiet" id="camhint">Drag to rotate · Scroll or pinch to zoom · Shift-drag to pan</p></div>
 <div class="measureblock"><h3>Linked coordinates</h3><div class="three">${planes.map(({title,s},i)=>`<label class="range">${title} · ${'XYZ'[s]} <output id="pos${i}"></output><input type="range" min="${low[s]}" max="${low[s]+dims[s]-1}" id="coord${i}"></label>`).join('')}</div>
 <div class="row wrap">${btn('measure','Set distance origin','small')}${btn('point','Show crosshairs','small')}${btn('clear-measure','Clear','small')}</div><p class="numeric" id="measures"></p></div></div></div>
 <div class="tissuecontrol"><div class="row spread"><h3>Tissue opacity</h3>${btn('resetall','Reset all','small')}</div>
 ${tissueList.map(([k,label,c,v,id],i)=>`<div class="layerrow"><input type="checkbox" aria-label="Show ${label}" data-vis="${k}" ${v?'checked':''}><i style="background:${c}"></i>${link(id,label)}<input type="range" data-tissue="${k}" aria-label="${label} opacity" min="0" max="100" value="${v||45}" ${!v?'disabled':''}><output>${v?v+'%':'Off'}</output></div>`).join('')}
 <label class="range">Illustrative day<output id="dayout">0</output><input type="range" id="day" min="0" max="120" value="0"></label>
 <label class="range">Core isosurface <output id="thout">0.33</output><input type="range" id="threshold" min="10" max="90" value="33"></label>
 <label class="formlabel">Cutaway axis<select id="axis">${opts(['Sagittal · X','Coronal · Y','Axial · Z'],0)}</select></label><label class="range">Clipping position <output id="clipout">Off</output><input type="range" id="clip" min="-84" max="84" value="84"></label></div></div>
 <article class="prose"><details open><summary>What the 3D layers represent</summary>
 <p>The structural T1 image and tissue surfaces come from a healthy population-average MNI ICBM 152 2009a template. The outer envelope combines tissue maps. The ventricular mask approximates central fluid spaces. These smoothed boundaries are educational approximations. The coordinates increase toward right, anterior and superior in millimeters.</p>
 <p>The tumor is a warped Gaussian with nested synthetic shells. A dark center, an orange inner region, a vermilion boundary, a gold margin and a cyan envelope illustrate different tissue hypotheses. The shells are illustrative and can extend beyond the brain envelope, especially at later times or lower cutoffs. Patient tumors can have irregular, disconnected and overlapping regions. Turning down an outer layer reveals deeper structures. Sliders set the opacity of each material. The outer envelope fades near the lesion and the edges of shells stand out to reveal their depth. Opacity does not measure tissue fraction.</p>
 <p>The density view accumulates 20 translucent level surfaces. The illustrative clock scales the field. The volume and section area use a 1 mm lattice across the template box, before visual clipping. The slices, points and surface share one physical frame. Clipping removes shell faces and leaves cut surfaces open. The included planes display the original T1 anatomy, without synthetic MR signal.</p>
 <p>These controls do not estimate individual disease or treatment benefit. ${link('observation-operator')} · <a href="#about">Credits and limitations</a></p></details></article>`;
 const layers=Object.fromEntries(tissueList.map(([k,l,c,v])=>[k,v/100])),pos=[-44,14,31],config={layers,pos,marker:false,day:0,threshold:.33},view=mountScene($('#brain'),{kind:'brain',config});
 let timer,pan=false;dispose=()=>{clearTimeout(timer);view.dispose()};
 function update(){
 for(let [k] of tissueList){let x=$('[data-tissue="'+k+'"]'),v=layers[k];$('[data-vis="'+k+'"]').checked=!!v;x.disabled=!v&&x.value!=='0';if(v)x.value=Math.round(v*100);x.nextElementSibling.textContent=v?Math.round(v*100)+'%':'Off'}
 planes.forEach(({s},i)=>{$('#pos'+i).value=pos[s]+' mm';$('#coord'+i).value=pos[s]});
 $('#dayout').value=config.day;$('#thout').value=config.threshold.toFixed(2);$('#clipout').value=config.cut?config.clip+' mm':'Off';
 $('[data-action=point]').textContent=config.marker?'Hide crosshairs':'Show crosshairs';view.update(config);
 clearTimeout(timer);timer=setTimeout(()=>{let n=0,a=0;const r=(1+config.day/200)*Math.sqrt(-2*Math.log(config.threshold));
 for(let z=-68;z<92;z++)for(let y=-120;y<84;y++){let d=(y-14+3*Math.sin(z*.18))/19;if(d*d>r*r)continue;
 for(let x=-84;x<84;x++){let c=(x+44+2*Math.sin(y*.19))/15,e=(z-31+2*Math.cos(x*.21))/14;if(c*c+d*d+e*e<=r*r){n++;if(z===pos[2])a++}}}
 $('#measures').textContent=(config.origin?'Distance '+Math.hypot(...pos.map((v,i)=>v-config.origin[i])).toFixed(1)+' mm · ':'')+'Core volume '+(n/1000).toFixed(2)+' mL · Axial area '+a+' mm²'},110)
 }
 for(let [k] of tissueList){
 const el=$('[data-tissue="'+k+'"]');el.oninput=()=>{selectPreset(null);layers[k]=+el.value/100;update()};$('[data-vis="'+k+'"]').onchange=e=>{selectPreset(null);if(e.target.checked&&['cortex','gray','white','ventricles'].includes(k))config.isolated=false;layers[k]=e.target.checked?(+el.value||45)/100:0;update()}
 }
 function selectPreset(b){$$('.presets button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b))})}
 selectPreset($('.presets button'));
 const presets=[{}, {cortex:.59,white:.09,gray:.06,ventricles:.91},{necrosis:1,nonenhancing:.55,enhancing:.47,infiltration:.29,edema:.21},{plane0:.68,plane1:.52,plane2:.6,cortex:.09,enhancing:.6},{volume:.95,cortex:.1,ventricles:.4},{target:.29,enhancing:.74,nonenhancing:.63,necrosis:1,cortex:.17,ventricles:.6}];
 presets.forEach((v,i)=>action['preset'+i]=b=>{for(let [k,l,c,def] of tissueList)layers[k]=i?v[k]||0:def/100;
 selectPreset(b);config.marker=i===3;config.isolated=i===2;view.camera({zoom:i===2?1.54:1,dx:0,dy:0,az:i===3?2.36:2.88,el:i===3?.55:.31});update()});
 planes.forEach(({s},i)=>$('#coord'+i).oninput=e=>{selectPreset(null);pos[s]=+e.target.value;config.marker=true;layers['plane'+i]||=.55;update()});
 $('#threshold').oninput=e=>{config.threshold=e.target.value/100;update()};$('#day').oninput=e=>{config.day=+e.target.value;update()};
 $('#clip').oninput=e=>{config.clip=+e.target.value;config.cut=config.clip<+e.target.max;update()};
 $('#axis').onchange=e=>{let i=config.axis=+e.target.value;$('#clip').min=low[i];$('#clip').max=low[i]+dims[i];$('#clip').value=$('#clip').max;config.cut=false;update()};
 action.measure=()=>{config.origin=[...pos];config.marker=true;update()};action.point=()=>{config.marker=!config.marker;update()};action['clear-measure']=()=>{config.origin=null;config.marker=false;update()};
 action.resetall=()=>go('anatomy');action.move=b=>{pan=!pan;b.classList.toggle('active',pan);view.pan(pan);$('#camhint').textContent=pan?'Drag to pan · Select the pan button again to rotate':'Drag to rotate · Scroll or pinch to zoom · Shift-drag to pan'};
 action.download=()=>canvasSave($('#brain'),'3D-tissue-atlas.png');
 [[Math.PI,0],[1.571,0],[1.571,1.56],[2.88,.31]].forEach(([az,el],i)=>action['cam'+i]=()=>view.camera({az,el,zoom:1,dx:0,dy:0}));
 update()
}
