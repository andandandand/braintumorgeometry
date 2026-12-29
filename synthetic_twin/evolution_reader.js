// GTV1, schema 2. Open the directory once. Read and verify only selected arrays.
async function openDemo() {
  const bytes=typeof Uint8Array.fromBase64==='function'
    ? Uint8Array.fromBase64(DEMO_BASE64)
    : Uint8Array.from(atob(DEMO_BASE64),c=>c.charCodeAt(0));
  return openBundle(new Blob([bytes]));
}

async function openBundle(file) {
  function check(ok,reason) {
    if(!ok) throw new Error('Cannot open this trajectory · '+reason);
  }
  const hex=b=>Array.from(new Uint8Array(b),n=>n.toString(16).padStart(2,'0')).join('');
  const hash=async b=>hex(await crypto.subtle.digest('SHA-256',b));
  const read=(offset,n)=>file.slice(offset,offset+n).arrayBuffer();
  const header=await read(0,40);
  check(header.byteLength===40 && new DataView(header).getUint32(0)===0x47545631,'expected a GTV1 file');
  const bytes=new DataView(header).getUint32(4,true);
  check(bytes>0 && bytes<=4194304 && file.size>=40+bytes,'missing or invalid manifest');
  const dir=await read(40,bytes),id=await hash(dir);
  check(id===hex(header.slice(8)),'manifest integrity check failed');
  const m=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(dir));
  check(m.schema===2 && m.register===1 && m.order==='ZYX' && m.space==='RAS' &&
        m.center==='voxel' && m.byteOrder==='little' && JSON.stringify(m.spacingMm)==='[1,1,1]',
        'expected a version 2 trajectory on a 1 mm RAS grid');
  check(Array.isArray(m.blocks) && m.blocks.length && m.blocks.length<=16384 &&
        Array.isArray(m.sets) && m.sets.length===1,'invalid directory');
  const size={'<f4':4,'<f8':8,'|u1':1};
  let pos=0;
  for(const b of m.blocks) {
    check(b.offset===pos && Number.isSafeInteger(b.length) && b.length>0 && b.length<=16777216 &&
          Number.isSafeInteger(b.decoded) && b.decoded>0 && b.decoded<=16777216 &&
          Object.hasOwn(size,b.dtype) && /^[a-f0-9]{64}$/.test(b.sha256) &&
          /^[a-f0-9]{64}$/.test(b.sourceHash),'invalid or overlapping array block');
    pos+=b.length;
  }
  const start=40+bytes;
  check(pos+start===file.size,'missing or unlisted data');
  const s=m.sets[0], fields=['brain','P','I','N','E','O','V'];
  const vec=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite);
  const dates=a=>Array.isArray(a)&&a.length>1&&a.length<=1024&&a[0]===0&&
        a.every((d,i)=>Number.isFinite(d)&&(!i||d>a[i-1]));
  check(s.id==='coupled' && s.kind==='coupled' && typeof s.title==='string' && s.title.length<=100,
        'expected a coupled simulation');
  check(vec(s.shape)&&s.shape.every(x=>Number.isInteger(x)&&x>0&&x<=64)&&vec(s.origin),'invalid extent');
  const affine=[[1,0,0,s.origin[0]],[0,1,0,s.origin[1]],[0,0,1,s.origin[2]],[0,0,0,1]];
  check(JSON.stringify(s.affine)===JSON.stringify(affine),'inconsistent spatial transform');
  check(vec(s.cropXYZ)&&s.cropXYZ.every((n,i)=>Number.isInteger(n)&&n>=0&&n+s.shape[2-i]<=64&&
        s.origin[i]===n-31.5),'invalid crop origin or extent');
  check(dates(s.days)&&JSON.stringify(s.arms)==='["M2","M4"]','invalid time or model axis');
  check(Array.isArray(s.fields)&&s.fields.length===fields.length&&fields.every(k=>s.fields.includes(k))&&
        s.hasLabels===true&&s.refs,'missing biological field or annotation');
  const count=s.shape.reduce((a,b)=>a*b);
  for(const key of [...fields,'labels']) {
    const maps=s.refs[key];
    check(Array.isArray(maps)&&maps.length===s.arms.length,'missing required field');
    for(const row of maps) {
      check(Array.isArray(row)&&row.length===s.days.length,'missing time');
      for(const n of row) {
        const block=m.blocks[n],dtype=key==='labels'?'|u1':key==='O'?'<f8':'<f4';
        check(Number.isSafeInteger(n)&&block&&block.dtype===dtype&&block.decoded===count*size[dtype],
              'incorrect block shape or precision for '+key);
        if(['brain','labels'].includes(key))check(n===maps[0][0],'static reference changed');
      }
    }
  }
  check(vec(s.lesionCenter)&&s.landmarks&&Object.values(s.landmarks).length<=32 &&
        ['Core','Enhancing','Peritumoral'].every(name=>vec(s.landmarks[name]))&&
        Object.values(s.landmarks).every(p=>vec(p)&&p.every((v,i)=>v>=s.origin[i]&&
          v<s.origin[i]+s.shape[2-i]&&Number.isInteger(v-s.origin[i]))),'invalid physical landmark');
  check(dates(s.metricDays)&&s.days.every(d=>s.metricDays.includes(d))&&
        Array.isArray(s.metrics)&&s.metrics.length===2&&s.metricScope==='Full simulation domain'&&
        s.metricUnits?.viable==='mL'&&s.metricUnits?.necrotic==='mL'&&s.metricUnits?.edema==='index·mL',
        'missing full-domain metrics or incorrect units');
  for(const curve of s.metrics){
    check(Array.isArray(curve)&&curve.length===s.metricDays.length&&
          curve.every((r,i)=>r.day===s.metricDays[i]&&['viable','necrotic','edema'].every(k=>
                  Number.isFinite(r[k])&&r[k]>=0)),'invalid full-domain time course');
  }
  async function load(ident,arm,day,key,signal) {
    check(ident===s.id&&[...fields,'labels'].includes(key),'field unavailable');
    const entry=s.refs[key][s.arms.indexOf(arm)]?.[s.days.indexOf(day)];
    check(Number.isSafeInteger(entry),'no saved state for this request');
    signal?.throwIfAborted();
    const b=m.blocks[entry],compressed=await read(start+b.offset,b.length);
    check(await hash(compressed)===b.sha256,'block integrity check failed');
    signal?.throwIfAborted();
    const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const decoded=new Uint8Array(b.decoded);
    let at=0;
    try {
      for(;;) {
        signal?.throwIfAborted();
        const {done,value}=await stream.read();
        if(done)break;
        check(at+value.length<=decoded.length,'decoded size exceeded');
        decoded.set(value,at);at+=value.length;
      }
    } finally {await stream.cancel().catch(()=>{});}
    check(at===decoded.length&&await hash(decoded)===b.sourceHash,'decoded block integrity failed');
    const result=b.dtype==='|u1'?decoded:b.dtype==='<f8'?new Float64Array(decoded.buffer):new Float32Array(decoded.buffer);
    for(let i=0;i<result.length;i++)check(Number.isFinite(result[i]),'nonfinite data');
    return result;
  }
  return {id,sets:m.sets,load};
}
