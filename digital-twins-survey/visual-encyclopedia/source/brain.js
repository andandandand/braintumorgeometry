/* Population-template surface viewer. World coordinates are MNI RAS millimetres. */
const unpack=name=>fflate.unzlibSync(Uint8Array.from(atob(ATLAS.anatomy[name]),c=>c.charCodeAt(0)));
let volume, sliceCache={}, geom={};
function surface(name){
 if(geom[name])return geom[name];
 const buf=unpack(name), head=new Uint32Array(buf.buffer,buf.byteOffset,2), n=head[0], k=head[1], p=new Int16Array(buf.buffer,buf.byteOffset+8,n*3), normal=new Int8Array(buf.buffer,buf.byteOffset+8+6*n,3*n), vertex=new Float32Array(n*7), face=new Uint32Array(buf.slice(8+10*n).buffer);
 for(let i=0;i<n;i++){for(let j=0;j<3;j++){vertex[7*i+j]=p[j*n+i]/100;vertex[7*i+3+j]=normal[j*n+i]/126}vertex[7*i+6]=buf[8+9*n+i]/255}
 for(let i=1;i<k;i++)face[i]+=face[i-1];
 for(let j=0;j<k;j+=3){let tmp=face[j];face[j]=face[j+1];face[j+1]=tmp}
 return geom[name]={vertex,face}
}
function lesion(x,y,z,day=0){
 const r=1+day/200;
 return Math.exp(-.5*((((x+44)+2*Math.sin(y*.19))/(15*r))**2+((y-14+3*Math.sin(z*.18))/(19*r))**2+((z-31+2*Math.cos(x*.21))/(14*r))**2))
}
const planes=[{title:'Axial',a:0,b:1,s:2,letters:'LRPA'},{title:'Coronal',a:0,b:2,s:1,letters:'LRIS'},{title:'Sagittal',a:1,b:2,s:0,letters:'PAIS'}], dims=[168,204,160],low=[-84,-120,-68],vsize=168*204*160;

const M=window.THREE,vec=(...a)=>new M.Vector3(...a),modelGeo={},atlasViews=new Set();
let engine;
function getGL(){
 if(engine!==undefined)return engine;
 try{
  const canvas=document.createElement('canvas'),settings={antialias:true,alpha:true,preserveDrawingBuffer:true};
  const context=canvas.getContext('webgl2',settings)||canvas.getContext('webgl',settings);
  if(!context)return engine=null;
  engine=new M.WebGLRenderer({canvas,context,...settings});engine.localClippingEnabled=true;engine.setClearColor(0,0)}catch{engine=null}
 return engine
}
function mat(color,opacity=1,extra={}){
 return new M.MeshPhongMaterial({color,opacity,transparent:opacity<1,depthWrite:opacity>=1,shininess:16,specular:0x151515,side:M.FrontSide,...extra})
}
function put(group,geometry,m,x=0,y=0,z=0,order=0){
 let o=new M.Mesh(geometry,m);o.position.set(x,y,z);o.renderOrder=order;group.add(o);return o
}
function ball(group,point,r,col,opacity=1){
 const s=Array.isArray(r)?r:[r,r,r];let mesh=put(group,new M.SphereGeometry(1,24,16),mat(col,opacity),...point);mesh.scale.set(...s);return mesh
}
function tube(group,pts,col,rad=1,opacity=1){
 let path=pts.length===2?new M.LineCurve3(vec(...pts[0]),vec(...pts[1])):new M.CatmullRomCurve3(pts.map(a=>vec(...a)));
 return put(group,new M.TubeGeometry(path,pts.length===2?1:Math.max(14,pts.length),rad,7,false),mat(col,opacity))
}
function tissueGeometry(name){
 if(modelGeo[name])return modelGeo[name];
 let {vertex,face}=surface(name),n=vertex.length/7,G=new M.BufferGeometry(),pts=[],ns=[],col=[];
 for(let i=0;i<n;i++){let b=i*7;pts.push(vertex[b],vertex[b+1],vertex[b+2]);ns.push(...vertex.subarray(b+3,b+6));let d=Math.max(.11,Math.min(1,1.45-1.93*vertex[b+6]));col.push(d*d,d*d*.99,d*d*.99)}
 G.setAttribute('position',new M.Float32BufferAttribute(pts,3));G.setAttribute('normal',new M.Float32BufferAttribute(ns,3));G.setAttribute('color',new M.Float32BufferAttribute(col,3));G.setIndex(new M.BufferAttribute(face,1));G.userData.shared=true;return modelGeo[name]=G
}
function release3(g){g.traverse(o=>{if(o.geometry&&!o.geometry.userData.shared)o.geometry.dispose();if(o.material){o.material.map?.dispose();o.material.dispose()}});g.clear()}
function ctrl3(){return `<div class="orbitbar">${[['left','Rotate left','rotate'],['up','Tilt up','chev'],['minus','Zoom out','minus'],['plus','Zoom in','plus'],['reset','Reset camera','reset']].map(([key,title,ic])=>`<button data-orbit="${key}" class="icon" aria-label="${title}" title="${title}">${icon(ic,17)}</button>`).join('')}</div>`}
// Software fallback. Project the same world into a depth buffer per transparent layer.
// Texture coordinates follow the T1 plane geometry, even when a viewer lacks WebGL.
function cpuProject(group,camera,ctx,w,h){
 group.updateMatrixWorld(true);camera.updateMatrixWorld(true);
 const vp=new M.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
 const img=ctx.createImageData(w,h),out=img.data,N=w*h,depth=new Float32Array(N),stamp=new Uint32Array(N),hits=new Uint32Array(N),rgb=new Uint8ClampedArray(4*N);
 let batch=0;
 const light=vec(-.4,.65,1).normalize(),v=vec(),n=vec(),eye=vec(),normalMatrix=new M.Matrix3(),objects=[];
 group.traverse(o=>{if(o.isMesh&&o.visible&&o.material.opacity>0)objects.push(o)});
 for(const o of objects.sort((a,b)=>a.renderOrder-b.renderOrder)){
  const G=o.geometry,m=o.material,at=G.attributes,pos=at.position,ns=at.normal,index=G.index?.array,limit=index?.length||pos.count;
  const col=m.color.clone().convertLinearToSRGB(),tex=m.map?.image,uv=at.uv,vertices=new Float32Array(pos.count*6);
  normalMatrix.getNormalMatrix(o.matrixWorld);
  batch++;let count=0;
  for(let i=0;i<pos.count;i++){
   const j=i*6;
   v.fromBufferAttribute(pos,i).applyMatrix4(o.matrixWorld);
   vertices[j+5]=m.clippingPlanes?.some(cp=>cp.distanceToPoint(v)<0)?1:0;
   if(ns){
    n.fromBufferAttribute(ns,i).applyMatrix3(normalMatrix).normalize();
    eye.subVectors(camera.position,v).normalize();
    const facing=Math.abs(n.dot(eye)),kd=.71+.22*n.dot(light)+.26*facing;
    vertices[j+3]=kd*(at.color?Math.sqrt(at.color.getX(i)):1);
    vertices[j+4]=m.userData.shell?.45+.55*(1-facing)**1.25:1;
    if(m.userData.window){
     let f=Math.hypot((v.x+44)/19,(v.y-14)/24,(v.z-31)/19);
     vertices[j+4]=.09+.91*M.MathUtils.smoothstep(f,.7,1.8)
    }
   }else{vertices[j+3]=vertices[j+4]=1}
   v.applyMatrix4(vp);vertices[j]=(1+v.x)*w/2;vertices[j+1]=(1-v.y)*h/2;vertices[j+2]=v.z;
  }
  for(let i=0;i<limit;i+=3){
   const ia=index?index[i]:i,ib=index?index[i+1]:i+1,ic=index?index[i+2]:i+2,a=ia*6,b=ib*6,c=ic*6,V=vertices;
   if(V[a+5])continue;
   const x0=V[a],y0=V[a+1],x1=V[b],y1=V[b+1],x2=V[c],y2=V[c+1];
   const bx=x1-x0,by=y1-y0,cx=x2-x0,cy=y2-y0,D=bx*cy-cx*by;
   if((D>0&&m.side!==M.DoubleSide)||Math.abs(D)<1e-8)continue;
   const left=Math.max(0,Math.ceil(Math.min(x0,x1,x2))),right=Math.min(w-1,Math.floor(Math.max(x0,x1,x2)));
   const top=Math.max(0,Math.ceil(Math.min(y0,y1,y2))),bottom=Math.min(h-1,Math.floor(Math.max(y0,y1,y2)));
   const line=m.wireframe?1/Math.sqrt(Math.abs(D)):0;
   for(let y=top;y<=bottom;y++)for(let x=left;x<=right;x++){
    let t=((x-x0)*cy-(y-y0)*cx)/D,s=(bx*(y-y0)-by*(x-x0))/D,r=1-t-s;
    if(Math.min(r,s,t)<-1e-6||(line&&Math.min(r,s,t)>line))continue;
    const k=x+y*w,z=V[a+2]*r+V[b+2]*t+V[c+2]*s;
    if(stamp[k]===batch){if(depth[k]<z)continue}else{hits[count++]=k;stamp[k]=batch}
    depth[k]=z;let j=k*4;
    if(tex){
     const u=r*uv.getX(ia)+t*uv.getX(ib)+s*uv.getX(ic),v=r*uv.getY(ia)+t*uv.getY(ib)+s*uv.getY(ic);
     const h0=Math.round((tex.height-1)*v),w0=Math.round((tex.width-1)*u),l=(h0*tex.width+w0)*4;
     rgb[j]=tex.data[l];rgb[j+1]=tex.data[l+1];rgb[j+2]=tex.data[l+2];rgb[j+3]=tex.data[l+3]*m.opacity;
    }else{
     let k0=255*(V[a+3]*r+V[b+3]*t+V[c+3]*s);
     rgb[j]=col.r*k0;rgb[j+1]=col.g*k0;rgb[j+2]=col.b*k0;rgb[j+3]=255*m.opacity*(V[a+4]*r+V[b+4]*t+V[c+4]*s)
    }
   }
  }
  for(let i=0;i<count;i++){
   const j=hits[i]*4,alpha=rgb[j+3]/255,beta=out[j+3]/255*(1-alpha),sum=alpha+beta;
   if(!sum)continue;
   for(let c=0;c<3;c++)out[j+c]=(rgb[j+c]*alpha+out[j+c]*beta)/sum;
   out[j+3]=sum*255;
  }
 }
 ctx.putImageData(img,0,0)
}

function mountScene(cv,opt){
 let ctx=cv.getContext('2d'),gl=getGL(),scene=new M.Scene(),world=new M.Group(),cam=new M.PerspectiveCamera(26,1,1,2600),brain=opt.kind==='brain',home=opt.home;
 cv.dataset.engine=gl?'webgl':'software';
 let alpha=opt.alpha??1,applyOpacity=true;
 scene.add(world);scene.add(new M.HemisphereLight(0xfffcf9,0x8097b3,1.55));
 let key=new M.DirectionalLight(0xfff9f1,2.1);key.position.set(-80,65,123);scene.add(key);
 let back=new M.DirectionalLight(0xbde9ff,1.1);back.position.set(70,-40,70);scene.add(back);
 let initial={az:brain?2.88:-1.35,el:brain?.31:.36,zoom:1,dx:0,dy:0},view={...initial},config=opt.config||{},drag=new Map(),orig,alive=true,frame,rebuild=true,ro,visible=true;
 const focus=brain?vec(0,-17,8):vec(0,0,0);
 function refresh(){
 if(!alive||!visible||!cv.clientWidth||!cv.clientHeight)return;
 if(rebuild){release3(world);if(brain)brainContent(world,config,home,!gl);else fillDiagram(world,opt.term,config);rebuild=false;applyOpacity=true}
 if(applyOpacity){
  world.traverse(o=>{if(!o.isMesh)return;let m=o.material;
   m.userData.original??={opacity:m.opacity,transparent:m.transparent,write:m.depthWrite};
   let initial=m.userData.original;
   m.opacity=initial.opacity*alpha;m.transparent=alpha<1||initial.transparent;m.depthWrite=(alpha===1||brain)&&initial.write;
  });
  cv.dataset.opacity=String(alpha);applyOpacity=false
 }
 const w=cv.clientWidth,h=cv.clientHeight,r=Math.min(devicePixelRatio||1,!gl?1:home?2:1.75),W=Math.round(w*r),H=Math.round(h*r);
 if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
 if(brain){if(config.isolated)focus.set(-44,14,31);else focus.set(0,-17,8)}
 const {az,el,zoom,dx,dy}=view,aspect=w/h,span=brain?Math.max(185,202/aspect):Math.max(154,218/aspect),dist=span/(2*Math.tan(13*Math.PI/180));
 cam.position.copy(focus).addScaledVector(vec(Math.cos(az)*Math.cos(el),Math.sin(az)*Math.cos(el),Math.sin(el)),dist);
 cam.up.set(0,0,1);cam.lookAt(focus);cam.zoom=zoom;cam.aspect=aspect;cam.setViewOffset(W,H,-dx*r,-dy*r,W,H);cam.updateProjectionMatrix();cam.updateMatrixWorld();
 if(gl){if(gl.domElement.width!==W||gl.domElement.height!==H)gl.setSize(W,H,false);gl.render(scene,cam);ctx.clearRect(0,0,W,H);ctx.drawImage(gl.domElement,0,0)}else cpuProject(world,cam,ctx,W,H);
 cv.dataset.pose=[az,el,zoom].map(x=>x.toFixed(3)).join('/');cv.dataset.layers=String(world.children.length);
 if(home)$$('[data-anchor]',cv.parentElement).forEach(el=>{
 const pt=vec(...el.dataset.anchor.split(',').map(Number)).project(cam);el.style.left=w*(pt.x+1)/2+'px';el.style.top=h*(1-pt.y)/2+'px';
 el.hidden=Math.abs(view.az-initial.az)>.36||Math.abs(view.el-initial.el)>.3||Math.abs(zoom-1)>.14||Math.abs(dx)+Math.abs(dy)>4})
 }
 function queue(){cancelAnimationFrame(frame);frame=requestAnimationFrame(refresh)}
 function camera(p){Object.assign(view,p);view.el=Math.max(-1.568,Math.min(1.568,view.el));view.zoom=Math.max(.45,Math.min(5,view.zoom));queue()}
 const reset=()=>camera(initial),zoom=z=>camera({zoom:view.zoom*z}),turn=(x,y)=>camera({az:view.az+x,el:view.el+y});
 function start(){let pts=[...drag.values()];if(!pts.length)return;
 orig={...view,x:pts[0][0],y:pts[0][1],span:pts[1]?Math.max(.5,Math.hypot(pts[0][0]-pts[1][0],pts[0][1]-pts[1][1])):0}}
 cv.onpointerdown=e=>{drag.set(e.pointerId,[e.clientX,e.clientY]);cv.setPointerCapture(e.pointerId);start()};
 cv.onpointermove=e=>{if(!drag.has(e.pointerId)||!orig)return;drag.set(e.pointerId,[e.clientX,e.clientY]);let pts=[...drag.values()];
 if(pts.length>1&&orig.span)camera({zoom:orig.zoom*Math.hypot(pts[0][0]-pts[1][0],pts[0][1]-pts[1][1])/orig.span});
 else{let x=e.clientX-orig.x,y=e.clientY-orig.y;camera(e.shiftKey||opt.pan?{dx:orig.dx+x,dy:orig.dy+y}:{az:orig.az-x*.012,el:orig.el+y*.012})}};
 cv.onlostpointercapture=e=>{drag.delete(e.pointerId);start()};
 cv.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0018))};
 cv.onkeydown=e=>{let cmd={ArrowLeft:()=>turn(.16,0),ArrowRight:()=>turn(-.16,0),ArrowUp:()=>turn(0,.15),ArrowDown:()=>turn(0,-.15),Home:reset,'+':()=>zoom(1.13),'=':()=>zoom(1.13),'-':()=>zoom(1/1.13)}[e.key];if(cmd){e.preventDefault();e.stopPropagation();cmd()}};
 let controls=$$('.orbitbar [data-orbit]',cv.parentElement);controls.forEach(b=>b.onclick=()=>({left:()=>turn(.38,0),up:()=>turn(0,view.el>1.3?-2.65:.22),plus:()=>zoom(1.2),minus:()=>zoom(1/1.2),reset}[b.dataset.orbit]()));
 const obj={cv,view,camera,zoom,turn,reset,opacity(v){alpha=v;applyOpacity=true;queue()},update(p){Object.assign(config,p);rebuild=true;queue()},refresh,get config(){return config},pan(v){opt.pan=v},dispose(){alive=false;cancelAnimationFrame(frame);ro?.disconnect();release3(world);atlasViews.delete(obj)}};
 atlasViews.add(obj);ro=new ResizeObserver(queue);ro.observe(cv);if(home)refresh();else queue();return obj
}
function clearScenes(){[...atlasViews].forEach(v=>v.dispose())}
function shapeLayer(g,entry,radius,opacity,color,day,order,clip){
 const shape=new M.SphereGeometry(1,48,36),ps=shape.attributes.position;
 for(let i=0;i<ps.count;i++){
 let a=ps.getX(i)*15*radius,b=ps.getY(i)*19*radius,d=ps.getZ(i)*14*radius;
 let x=a-44,y=b+14,z=d+31;
 for(let j=0;j<4;j++){x=a-44-2*Math.sin(.19*y);y=b+14-3*Math.sin(.18*z);z=d+31-2*Math.cos(.21*x)}
 ps.setXYZ(i,x,y,z)}
 shape.computeVertexNormals();let mesh=put(g,shape,mat(color,opacity,{clippingPlanes:clip,depthWrite:false}),0,0,0,order);
 mesh.name=entry;
 // Reduce direct glare over deeper layers while retaining a distinct silhouette.
 if(!['density','necrosis'].includes(entry)&&opacity<1){
  mesh.material.userData.shell=true;
  mesh.material.onBeforeCompile=shader=>{
   shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>', `float edge = pow(clamp(1.0-abs(dot(normal,normalize(vViewPosition))),0.0,1.0),1.25);
   diffuseColor.a*=mix(.45+.55*edge,1.,smoothstep(.75,1.,diffuseColor.a));
   #include <opaque_fragment>`);
  };
 }
 return mesh
}
function brainContent(group,o={},home=false,cpu=false){
 const clip=o.cut? [new M.Plane([vec(-1,0,0),vec(0,-1,0),vec(0,0,-1)][o.axis||0],o.clip)]:[];
 const layers=o.layers||{},day=o.day||0,threshold=o.threshold??.33,scale=(1+day/200)*Math.sqrt(-2*Math.log(threshold));
 for(let [key,color,def,order] of [['cortex',0x8bc4d6,home?.77:.24,21],['gray',0xb8a8ca,0,19],['white',0xe1ccb1,home?.035:.12,17],['ventricles',0x2a88ae,home?.25:.68,1]]){
 let opacity=layers[key]??def;if(opacity<=0)continue;
 let geo=tissueGeometry(cpu&&key==='cortex'?'preview':key),m=mat(color,opacity,{vertexColors:true,transparent:true,clippingPlanes:clip,depthWrite:key==='cortex'||opacity>=.6});
 let shell=put(group,geo,m,0,0,0,order);shell.name=key;
 if(key==='cortex'&&(home||layers.enhancing>0||layers.necrosis>0)){
 m.userData.window=true;
 m.onBeforeCompile=shader=>{
 shader.vertexShader='varying vec3 atlasPoint;\n'+shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n atlasPoint=position;');
 shader.fragmentShader='varying vec3 atlasPoint;\n'+shader.fragmentShader.replace('#include <opaque_fragment>', 'float fade=smoothstep(.7,1.8,length((atlasPoint-vec3(-44.,14.,31.))/vec3(19.,24.,19.))); diffuseColor.a*=mix(.12+.88*fade,1.,smoothstep(.80,1.,diffuseColor.a));\n#include <opaque_fragment>');
 };
 }
 }
 for(let [key,col,rad,def,order] of [['necrosis',0x42123a,.43,.98,2],['nonenhancing',0xfa8937,.68,.71,3],['enhancing',0xf23a09,1,.75,4],['infiltration',0xffad0d,1.32,.29,5],['edema',0x00b8c5,1.58,.18,6],['target',0xdead22,1.81,0,7]]){
 let opacity=layers[key]??def;if(opacity>0)shapeLayer(group,key,scale*rad,opacity,col,day,order,clip)
 }
 if(layers.tract!=null){
  for(let i=0;i<18;i++){
   let offset=(i-8.5)*(.24+.8*layers.tract),points=range(22).map(k=>{
    let t=k/21;
    return [-31+offset*.72+6*Math.cos(t*4),-72+112*t,11+30*Math.sin(t*Math.PI)+offset]
   });
   let path=tube(group,points,i%3?0x086c88:0xe6782e,.84,.83);path.renderOrder=11
  }
 }
 if(layers.molecular>0)for(let i=0;i<18;i++){
 let a=i*2.3999;let m=ball(group,[-44+13*Math.cos(a),14+15*Math.sin(a),31+16*Math.sin(i*.72)],3+(i%3),i%2?0x8144b2:0x44c4ae,layers.molecular);m.renderOrder=10;m.material.clippingPlanes=clip}
 if(layers.volume>0){
 for(let j=0;j<20;j++){let v=.11+.041*j;shapeLayer(group,'density',Math.sqrt(-2*Math.log(v))*(1+day/200),layers.volume*(.024+.065*v),new M.Color(0x108393).lerp(new M.Color(0xff6830),v),day,9-j*.04,clip)}
 }
 const pos=o.pos||[-44,14,31];
 for(let k=0;k<3;k++)if(layers['plane'+k]>0)planeMesh(group,k,pos,layers['plane'+k]);
 if(o.marker){
 for(let axis=0;axis<3;axis++){let a=[...pos],b=[...pos];a[axis]=low[axis]+8;b[axis]=low[axis]+dims[axis]-8;let l=tube(group,[a,b],0x105760,.53,.9);l.material.depthTest=false;l.renderOrder=24}
 ball(group,pos,2.1,0x003545);if(o.origin){ball(group,o.origin,2,0xbc4a23);if(Math.hypot(...o.origin.map((v,i)=>v-pos[i]))>.1)tube(group,[pos,o.origin],0xc74a19,1.5)}
 }
}
function planeMesh(g,axis,pos,opacity){
 volume??=unpack('volume');let {a,b,s}=planes[axis],p=[...pos],w=dims[a],h=dims[b],data=new Uint8Array(4*w*h);
 for(let j=0;j<h;j++)for(let i=0;i<w;i++){
 p[a]=i+low[a];p[b]=j+low[b];let k=4*(i+j*w),t=volume[p[0]+84+168*(p[1]+120+204*(p[2]+68))];
 data[k]=t;data[k+1]=t;data[k+2]=Math.min(255,t*1.04);data[k+3]=t?255:24
 }
 let tex=new M.DataTexture(data,w,h,M.RGBAFormat);tex.needsUpdate=true;tex.colorSpace=M.SRGBColorSpace;tex.magFilter=M.LinearFilter;
 let mid=low.map((v,i)=>v+dims[i]/2);mid[s]=pos[s];let m=new M.MeshBasicMaterial({map:tex,transparent:true,opacity,side:M.DoubleSide,depthWrite:false});let o=put(g,new M.PlaneGeometry(w,h),m,...mid,12+axis);
 if(axis===1)o.rotation.x=Math.PI/2;if(axis===2){o.rotation.order='ZXY';o.rotation.z=Math.PI/2;o.rotation.x=Math.PI/2}
}
