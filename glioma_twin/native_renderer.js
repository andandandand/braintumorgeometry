/* Indexed surfaces in right-anterior-superior voxel coordinates. No cutting planes. */
(()=>{
"use strict";
const vertex=`#version 300 es
layout(location=0) in vec3 point;
layout(location=1) in vec4 normal;
uniform mat3 basis;
uniform vec3 center,scale;
uniform float size;
out vec3 N;
out float relief;
out float z;
void main(){
  vec3 v=basis*(point-center);
  gl_Position=vec4(v*scale,1.);
  gl_PointSize=size;
  N=basis*normal.xyz;relief=normal.w;z=v.z;
}`;
const fragment=`#version 300 es
precision highp float;
in vec3 N;
in float relief;
in float z;
uniform vec3 tint;
uniform float opacity;
uniform int mode;
out vec4 outColor;
void main(){
  if(mode==2||mode==3){
    vec2 d=gl_PointCoord*2.-1.;
    float r=length(d);if(r>1.||(mode==3&&r<0.68))discard;
    outColor=vec4(tint*(mode==2?1.06-.18*r:1.),opacity);
    return;
  }
  vec3 n=normalize(N);
  if(n.z<0.) n=-n;
  vec3 key=normalize(vec3(-.57,.82,.59));
  vec3 fill=normalize(vec3(.64,.13,.45));
  float a=max(0.,dot(n,key)),b=max(0.,dot(n,fill));
  float f=pow(1.-clamp(n.z,0.,1.),2.);
  float s=pow(max(0.,dot(n,normalize(vec3(-.32,.46,.88)))),23.);
  if(mode==4){
    outColor=vec4(tint*(.61+.31*a+.17*b)+.035*f,1.);
    return;
  }
  if(mode==0){
    float k=(.22+.60*a+.27*b+.08*s)*relief;
    vec3 col=mix(vec3(.14,.28,.44),vec3(.76,.89,1.),clamp(k,0.,1.));
    col+=.24*f*vec3(.74,.93,1.)+.045*clamp(z/85.,-.7,1.);
    float alpha=opacity*clamp(.65+.44*k+.60*f,.32,1.55);
    outColor=vec4(col,opacity>=1.?1.:clamp(alpha,0.,1.));
  } else {
    vec3 base=tint*(.48+.44*a+.19*b)*(.74+.26*relief);
    vec3 col=base+vec3(.21,.22,.21)*s+(.30*f)*mix(vec3(1.),tint,.50);
    outColor=vec4(col,clamp(opacity+(1.-opacity)*f*.77,0.,1.));
  }
}`;
function geometry(pos,tri){
  const n=pos.length/3,vec=new Float32Array(4*n),sum=new Float32Array(4*n);
  let min=[1e6,1e6,1e6],max=[-1e6,-1e6,-1e6],volume=0;
  for(let i=0;i<pos.length;i+=3)for(let k=0;k<3;k++){
    const v=pos[i+k];if(v<min[k])min[k]=v;if(v>max[k])max[k]=v;
  }
  if(tri){
    for(let i=0;i<tri.length;i+=3){
      const a=tri[i]*3,b=tri[i+1]*3,c=tri[i+2]*3;
      const ux=pos[b]-pos[a],uy=pos[b+1]-pos[a+1],uz=pos[b+2]-pos[a+2];
      const vx=pos[c]-pos[a],vy=pos[c+1]-pos[a+1],vz=pos[c+2]-pos[a+2];
      const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
      volume+=nx*pos[a]+ny*pos[a+1]+nz*pos[a+2];
      for(let j=0;j<3;j++){
        const k=tri[i+j]*4,j1=tri[i+(j+1)%3]*3;
        vec[k]+=nx;vec[k+1]+=ny;vec[k+2]+=nz;
        sum[k]+=pos[j1];sum[k+1]+=pos[j1+1];sum[k+2]+=pos[j1+2];sum[k+3]++;
      }
    }
    const sign=volume<0?-1:1;
    for(let i=0;i<n;i++){
      const k=i*4;
      const mag=sign/(Math.sqrt(vec[k]**2+vec[k+1]**2+vec[k+2]**2)||1);
      let h=0;
      for(let j=0;j<3;j++){
        vec[k+j]*=mag;
        h+=(pos[3*i+j]-sum[k+j]/(sum[k+3]||1))*vec[k+j];
      }
      vec[k+3]=Math.min(1.23,Math.max(.26,.94+1.6*h));
    }
  }
  return {pos,tri,vec,min,max,center:min.map((v,k)=>(v+max[k])/2),extent:max.map((v,k)=>v-min[k])};
}
function basis(yaw,pitch){
  const s=Math.sin(yaw),c=Math.cos(yaw),h=Math.sin(pitch),v=Math.cos(pitch);
  return [c,-s*h,s*v,s,c*h,-c*v,0,v,h];
}
class GliomaGL{
  static geometry(p,i){return geometry(p instanceof Float32Array?p:new Float32Array(p),i?(ArrayBuffer.isView(i)?i:new Uint32Array(i)):null)}
  static basis(y,p){return basis(y,p)}
  static async unpack(input){
    const bytes=new Uint8Array(input);
    if(bytes[0]===31&&bytes[1]===139){
      const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Response(stream).arrayBuffer();
    }
    return input;
  }
  static async decode(input){
    const data=await GliomaGL.unpack(input),bank=new Map();
    let i=0;
    while(i<data.byteLength){
      const [m,day,level,n,nf]=new Uint32Array(data,i,5);i+=20;
      if(!n||!nf||m>6||n>5000000||nf>10000000)throw Error('Invalid 3D block');
      let p=new Uint16Array(data,i,n*3);i+=6*n;
      const xyz=new Float32Array(n*3);
      for(let j=0;j<p.length;j++)xyz[j]=p[j]/128;
      const Type=n>=65536?Uint32Array:Uint16Array;
      if(n>=65536)i=(i+3)&~3;
      let tri=new Type(data,i,nf*3);
      for(let j=1;j<tri.length;j++)tri[j]+=tri[j-1];
      i=(i+tri.byteLength+3)&~3;
      const key=[m,day,level].join(':');
      if(bank.has(key))throw Error('Duplicate 3D block');
      const obj=geometry(xyz,tri);
      if(!Number.isFinite(obj.vec[0]))throw Error('Nonfinite 3D surface');
      bank.set(key,obj);
    }
    if(i!==data.byteLength||!bank.size)throw Error('Incomplete 3D data');
    return bank;
  }
  constructor(){
    const canvas=this.canvas=document.createElement('canvas');
    const g=this.gl=canvas.getContext('webgl2',{alpha:true,antialias:true,depth:true,premultipliedAlpha:true,preserveDrawingBuffer:false,powerPreference:'high-performance'});
    if(!g)throw Error('WebGL 2 unavailable');
    this.objects=new Map();
    const prog=this.program=g.createProgram();
    for(const [kind,src] of [[g.VERTEX_SHADER,vertex],[g.FRAGMENT_SHADER,fragment]]){
      const shader=g.createShader(kind);g.shaderSource(shader,src);g.compileShader(shader);
      if(!g.getShaderParameter(shader,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(shader));
      g.attachShader(prog,shader);g.deleteShader(shader);
    }
    g.linkProgram(prog);if(!g.getProgramParameter(prog,g.LINK_STATUS))throw Error(g.getProgramInfoLog(prog));
    this.loc=Object.fromEntries(['basis','center','scale','tint','size','opacity','mode'].map(s=>[s,g.getUniformLocation(prog,s)]));
    g.useProgram(prog);g.enable(g.DEPTH_TEST);g.disable(g.CULL_FACE);
    g.blendFuncSeparate(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA,g.ONE,g.ONE_MINUS_SRC_ALPHA);
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.lost=true});
  }
  bind(mesh){
    const g=this.gl;
    let o=this.objects.get(mesh);
    if(!o){
      o={vao:g.createVertexArray(),buffers:[]};g.bindVertexArray(o.vao);
      const upload=(target,arr)=>{const b=g.createBuffer();o.buffers.push(b);g.bindBuffer(target,b);g.bufferData(target,arr,g.STATIC_DRAW)};
      upload(g.ARRAY_BUFFER,mesh.pos);g.enableVertexAttribArray(0);g.vertexAttribPointer(0,3,g.FLOAT,false,0,0);
      if(mesh.tri){
        upload(g.ARRAY_BUFFER,mesh.vec);g.enableVertexAttribArray(1);g.vertexAttribPointer(1,4,g.FLOAT,false,0,0);
        upload(g.ELEMENT_ARRAY_BUFFER,mesh.tri);
      }
      this.objects.set(mesh,o);
    }
    g.bindVertexArray(o.vao);
  }
  dispose(mesh){
    const o=this.objects.get(mesh);if(!o)return;
    for(const b of o.buffers)this.gl.deleteBuffer(b);this.gl.deleteVertexArray(o.vao);this.objects.delete(mesh);
  }
  paint(dest,{brain,center=brain.center,width=190,yaw=.25,pitch=.87,alpha=.37,layers=[],offset=[0,0]}){
    if(this.lost)throw Error('Graphics context lost');
    const w=dest.width,h=dest.height,k=Math.min(w,h)*2/width,g=this.gl,u=this.loc;
    if(this.canvas.width!==w)this.canvas.width=w;
    if(this.canvas.height!==h)this.canvas.height=h;
    g.viewport(0,0,w,h);g.clearColor(0,0,0,0);g.clearDepth(1);g.depthMask(true);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
    g.uniformMatrix3fv(u.basis,false,basis(yaw,pitch));g.uniform3fv(u.center,center);
    g.uniform3f(u.scale,k/w,k/h,-1/420);
    const draw=({mesh,color=[.13,.91,.77],opacity=1,mode=1,size=1,over=false})=>{
      if(!mesh||opacity<=0)return;
      this.bind(mesh);
      g.uniform3fv(u.tint,color);g.uniform1f(u.opacity,opacity);g.uniform1i(u.mode,mode);g.uniform1f(u.size,size);
      const surface=()=>g.drawElements(g.TRIANGLES,mesh.tri.length,mesh.tri instanceof Uint32Array?g.UNSIGNED_INT:g.UNSIGNED_SHORT,0);
      if(over||mode===0)g.clear(g.DEPTH_BUFFER_BIT);
      g.depthFunc(g.LESS);
      if(mesh.tri&&opacity<1){
        // Only composite the nearest sheet of a translucent surface. The
        // depth pre-pass avoids piling up alpha in narrow cortical folds.
        g.colorMask(false,false,false,false);g.disable(g.BLEND);surface();
        g.colorMask(true,true,true,true);g.depthFunc(g.EQUAL);
      }
      if(opacity<1)g.enable(g.BLEND);else g.disable(g.BLEND);
      if(mesh.tri)surface();else g.drawArrays(g.POINTS,0,mesh.pos.length/3);
    };
    for(const item of layers)if(!item.last)draw(item);
    if(brain&&alpha>0)draw({mesh:brain,mode:0,opacity:alpha});
    for(const item of layers)if(item.last)draw(item);
    const ctx=dest.getContext('2d');ctx.clearRect(0,0,w,h);ctx.drawImage(this.canvas,0,0);
    return dest;
  }
}
window.GliomaGL=GliomaGL;
})();

/* CPU z-buffer for browsers that disable WebGL. It uses the same full meshes,
   orthographic camera, and independently composited layers as the GPU path. */
class Software3D {
  constructor(){this.cache=new WeakMap()}
  dispose(mesh){this.cache.delete(mesh)}
  paint(canvas,{center,brain,width,alpha,yaw,pitch,layers}){
    const w=canvas.width,h=canvas.height,unit=Math.min(w,h)/width;
    const r=GliomaGL.basis(yaw,pitch),ctx=canvas.getContext('2d'),key=[w,h,width,...center,alpha,yaw,pitch].join(',');
    ctx.clearRect(0,0,w,h);
    let voxelDepth;
    const paint=({mesh,mode=1,size=1,opacity=1,color=[.13,.91,.77]})=>{
      if(!mesh||!opacity)return;
      const {pos:p,vec:v,tri}=mesh;
      if(mode===0&&this.cache.get(mesh)?.id===key){ctx.drawImage(this.cache.get(mesh).layer,0,0);return}
      const count=p.length/3,px=new Float32Array(count),py=new Float32Array(count),z=new Float32Array(count);
      const light=new Float32Array(count),rim=new Float32Array(count);
      for(let j=0;j<count;j++){
        const k=3*j, m=4*j,X=p[k]-center[0],Y=p[k+1]-center[1],Z=p[k+2]-center[2];
        px[j]=w*.5+(X*r[0]+Y*r[3]+Z*r[6])*unit;py[j]=h*.5-(X*r[1]+Y*r[4]+Z*r[7])*unit;
        z[j]=X*r[2]+Y*r[5]+Z*r[8];
        if(!tri)continue;
        let x=v[m]*r[0]+v[m+1]*r[3],y=v[m]*r[1]+v[m+1]*r[4]+v[m+2]*r[7],t=v[m]*r[2]+v[m+1]*r[5]+v[m+2]*r[8];
        if(t<0){t=-t;x=-x;y=-y}
        const a=Math.max(0,-.49*x+.71*y+.51*t),b=Math.max(0,.82*x+.16*y+.57*t);
        rim[j]=(1-t)**2;light[j]=mode===0?(.22+.6*a+.27*b)*v[m+3]:(.48+.44*a+.19*b)*(.74+.26*v[m+3]);
      }
      if(!tri){
        ctx.save();ctx.globalAlpha=opacity;ctx.fillStyle=ctx.strokeStyle='rgb('+color.map(x=>Math.floor(255*x)).join(',')+')';
        ctx.lineWidth=Math.max(2,size*.16);
        if(mode===3){ctx.beginPath();ctx.arc(px[0],py[0],size*.42,0,2*Math.PI);ctx.stroke()}
        else for(let j=0;j<count;j++)ctx.fillRect(px[j]-size/2,py[j]-size/2,size,size);
        ctx.restore();return;
      }
      const buf=mode===4?(voxelDepth??=new Float32Array(w*h).fill(-1e9)):new Float32Array(w*h).fill(-1e9),layer=document.createElement('canvas');
      layer.width=w;layer.height=h;const c=layer.getContext('2d'),img=c.createImageData(w,h),out=img.data;
      for(let j=0;j<tri.length;j+=3){
        const i=tri[j],a=tri[j+1],b=tri[j+2],x0=px[i],y0=py[i];
        const u=px[a]-x0,v=py[a]-y0,s=px[b]-x0,t=py[b]-y0,det=u*t-v*s;
        if(Math.abs(det)<1e-8)continue;
        const xl=Math.max(0,Math.ceil(Math.min(x0,px[a],px[b]))),xr=Math.min(w-1,Math.floor(Math.max(x0,px[a],px[b])));
        const yl=Math.max(0,Math.ceil(Math.min(y0,py[a],py[b]))),yr=Math.min(h-1,Math.floor(Math.max(y0,py[a],py[b])));
        for(let y=yl;y<=yr;y++)for(let x=xl;x<=xr;x++){
          const l=((x-x0)*t-(y-y0)*s)/det,m=((y-y0)*u-(x-x0)*v)/det,n=1-l-m;
          if(l<0||m<0||n<0)continue;
          const d=z[i]*n+z[a]*l+z[b]*m,idx=y*w+x;
          if(buf[idx]>=d)continue;buf[idx]=d;
          const f=rim[i]*n+rim[a]*l+rim[b]*m,k=light[i]*n+light[a]*l+light[b]*m,q=idx*4;
          if(mode===0){
            out[q]=36+158*k+43*f;out[q+1]=71+156*k+58*f;out[q+2]=112+143*k+61*f;out[q+3]=255*opacity*(.65+.44*k+.60*f);
          }else if(mode===4){
            for(let channel=0;channel<3;channel++)out[q+channel]=255*(color[channel]*(.22+.78*k)+.035*f);
            out[q+3]=255;
          }else{
            for(let channel=0;channel<3;channel++)out[q+channel]=255*(color[channel]*k+.24*f);
            out[q+3]=255*(opacity+(1-opacity)*f*.77);
          }
        }
      }
      c.putImageData(img,0,0);ctx.drawImage(layer,0,0);
      if(mode===0)this.cache.set(mesh,{id:key,layer});
    };
    for(const a of layers)if(!a.last)paint(a);
    paint({mesh:brain,mode:0,opacity:alpha});
    for(const a of layers)if(a.last)paint(a);
  }
}
