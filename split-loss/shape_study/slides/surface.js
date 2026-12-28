/* CPU triangle rasterizer for a sampled 3D isosurface. Offline, no WebGL required. */
(() => {
  const {n, m, radii, curvature} = window.phantom;
  const count = n*(m+1);
  const vectors = new Float32Array(count*3);
  const faces = [];
  for(let j=0;j<=m;j++) for(let i=0;i<n;i++) {
    const k=j*n+i, l=j*n+(i+1)%n, a=i*2*Math.PI/n, e=(j/m-.5)*Math.PI;
    vectors.set([Math.cos(a)*Math.cos(e),Math.sin(a)*Math.cos(e),Math.sin(e)],k*3);
    if(j<m) faces.push(k,l,k+n, k+n,l,l+n);
  }
  const meshes = radii.map(rr => {
    const points = vectors.map((x,i)=>x*rr[Math.floor(i/3)]/100), normals = new Float32Array(count*3);
    for(let i=0;i<faces.length;i+=3) {
      const a=3*faces[i], b=3*faces[i+1], c=3*faces[i+2];
      const x=points[b]-points[a], y=points[b+1]-points[a+1], z=points[b+2]-points[a+2];
      const X=points[c]-points[a], Y=points[c+1]-points[a+1], Z=points[c+2]-points[a+2];
      for(const k of [a,b,c]) {
        normals[k]+=y*Z-z*Y; normals[k+1]+=z*X-x*Z; normals[k+2]+=x*Y-y*X;
      }
    }
    for(let i=0;i<normals.length;i+=3) {
      const len=Math.hypot(normals[i],normals[i+1],normals[i+2])||1;
      for(let j=i;j<i+3;j++) normals[j]/=len;
    }
    return {points,normals};
  });
  const clamp=x=>Math.max(0,Math.min(1,x));
  const palettes=[[23,94,152],[52,186,185],[166,227,191],[246,182,117],[251,106,65]];
  function render(canvas, turn, tilt, moving) {
    const mode=canvas.dataset.mode, mesh=meshes[Number(canvas.dataset.level||0)];
    const {points,normals}=mesh, w=canvas.width=canvas.height=Math.round(Math.min(moving?460:1280,canvas.clientWidth*(moving?1:2.25)));
    if(!w) return;
    const ctx=canvas.getContext('2d'), frame=ctx.createImageData(w,w), pixels=frame.data;
    const depth=new Float32Array(w*w).fill(-Infinity), pos=new Float32Array(count*3), colors=new Float32Array(count*3);
    const ca=Math.cos(turn),sa=Math.sin(turn),cb=Math.cos(tilt),sb=Math.sin(tilt), unit=w/71;
    function project(d,i) {
      const x=d[i],y=d[i+1],z=d[i+2], ny=sa*x+ca*y;
      return [ca*x-sa*y,cb*z+sb*ny,sb*z-cb*ny];
    }
    for(let k=0;k<count;k++){
      const i=k*3, [X,Y,Z]=project(points,i), [ax,ay,az]=project(normals,i);
      pos.set([w*.50+unit*X,w*.50-unit*Y,Z],i);
      const h=curvature[k];
      const value=mode==='map' ? (h<0?2*clamp((h+75)/75):2+2*clamp(h/135)) :
                  mode==='cover'?4*clamp((h+69)/207):1.52;
      const low=Math.min(3,Math.floor(value)), t=value-low, c1=palettes[low], c2=palettes[low+1];
      const light=.42+.59*clamp(-ax*.54+ay*.65+az*.55)+.12*az;
      const rim=Math.pow(1-clamp(az),3)*.65, spec=28*Math.pow(clamp(-ax*.32+ay*.45+az*.835),16);
      for(let j=0;j<3;j++) colors[i+j]=light*((1-t)*c1[j]+t*c2[j])+rim*[96,176,178][j]+spec;
    }
    for(let i=0;i<faces.length;i+=3){
      const a=3*faces[i],b=3*faces[i+1],c=3*faces[i+2];
      const x0=pos[a],y0=pos[a+1],x1=pos[b],y1=pos[b+1],x2=pos[c],y2=pos[c+1];
      const denom=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);
      if(Math.abs(denom)<1e-6) continue;
      const xMin=Math.max(0,Math.ceil(Math.min(x0,x1,x2))), xMax=Math.min(w-1,Math.floor(Math.max(x0,x1,x2)));
      const yMin=Math.max(0,Math.ceil(Math.min(y0,y1,y2))), yMax=Math.min(w-1,Math.floor(Math.max(y0,y1,y2)));
      for(let y=yMin;y<=yMax;y++) for(let x=xMin;x<=xMax;x++) {
        const u=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/denom, v=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/denom, r=1-u-v;
        if(u<-.00001||v<-.00001||r<-.00001) continue;
        const index=y*w+x, z=u*pos[a+2]+v*pos[b+2]+r*pos[c+2];
        if(z<=depth[index]) continue;
        depth[index]=z;
        const X=u*points[a]+v*points[b]+r*points[c], Y=u*points[a+1]+v*points[b+1]+r*points[c+1], Z=u*points[a+2]+v*points[b+2]+r*points[c+2];
        let stroke=0;
        if(mode==='grid'){
          const s=Number(canvas.dataset.grid||16), line=t=>Math.abs(t-s*Math.round(t/s));
          stroke=.78*clamp((.24-Math.min(line(X),line(Y),line(Z)))*6);
        } else if(mode==='cover'){
          const f=(Z+.23*X-.16*Y)/1.1;
          stroke=.285*clamp((.073-Math.abs(f-Math.round(f)))*20);
        }
        for(let l=0;l<3;l++) pixels[index*4+l]=(u*colors[a+l]+v*colors[b+l]+r*colors[c+l])*(1-stroke)+stroke*16;
        pixels[index*4+3]=255;
      }
    }
    ctx.putImageData(frame,0,0);
  }
  window.bindSurface = canvas => {
    let turn=-.54,tilt=.40,start=null,raf;
    const draw=()=>{ cancelAnimationFrame(raf);raf=requestAnimationFrame(()=>render(canvas,turn,tilt,!!start)) };
    canvas.addEventListener('pointerdown', e=>{
      start=[e.clientX,e.clientY,turn,tilt];canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e=>{
      if(!start) return;
      turn=start[2]+(e.clientX-start[0])*.009;
      tilt=Math.max(-1.5,Math.min(1.5,start[3]+(e.clientY-start[1])*.009));
      draw();
    });
    canvas.addEventListener('lostpointercapture',()=>{start=null;draw()});
    canvas.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key))return;
      e.stopPropagation();e.preventDefault();
      if(e.key==='Home'){turn=-.54;tilt=.40}
      else {turn+=e.key==='ArrowRight'?.2:e.key==='ArrowLeft'?-.2:0;tilt+=e.key==='ArrowUp'?.2:e.key==='ArrowDown'?-.2:0;}
      draw();
    });
    const resize=new ResizeObserver(()=>{if(canvas.clientWidth)draw()});
    resize.observe(canvas);canvas.redraw=draw;draw();
  };
})();
