// GTV1 uses a bounded JSON directory and independently checked, gzip-encoded blocks.
async function openDemo() {
  const decoded = atob(DEMO_BASE64), bytes = new Uint8Array(decoded.length);
  for(let i=0;i<bytes.length;i++) bytes[i]=decoded.charCodeAt(i);
  return openBundle(new Blob([bytes]));
}

async function openBundle(file) {
  function check(ok,reason) {
    if(!ok) throw new Error('Cannot open this volume · '+reason);
  }
  const hex = b=>Array.from(new Uint8Array(b),n=>n.toString(16).padStart(2,'0')).join('');
  const hash = async b=>hex(await crypto.subtle.digest('SHA-256',b));
  const read = (offset,n)=>file.slice(offset,offset+n).arrayBuffer();
  const header = await read(0,40);
  check(header.byteLength===40 && new DataView(header).getUint32(0)===0x47545631,'expected a GTV1 file');
  const bytes=new DataView(header).getUint32(4,true);
  check(bytes>0 && bytes<=4194304 && file.size>=40+bytes,'missing or invalid manifest');
  const dir=await read(40,bytes), id=await hash(dir);
  check(id===hex(header.slice(8)),'manifest integrity check failed');
  const m=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(dir));
  check(m.schema===1 && m.register===1 && m.order==='ZYX' && m.space==='RAS' &&
        m.center==='voxel' && m.byteOrder==='little' && String(m.spacingMm)==='1,1,1',
        'unsupported grid or version');
  check(Array.isArray(m.blocks) && m.blocks.length && m.blocks.length<=16384 &&
        Array.isArray(m.sets) && m.sets.length && m.sets.length<=32,'invalid directory');
  const size={'<f4':4,'<f8':8,'|u1':1};
  let pos=0;
  for(const b of m.blocks) {
    check(b.offset===pos && Number.isSafeInteger(b.length) && b.length>0 && b.length<=134217728 &&
          Number.isSafeInteger(b.decoded) && b.decoded>0 && b.decoded<=134217728 &&
          Object.hasOwn(size,b.dtype) && /^[a-f0-9]{64}$/.test(b.sha256) &&
          /^[a-f0-9]{64}$/.test(b.sourceHash),'invalid or overlapping array block');
    pos+=b.length;
  }
  const start=40+bytes;
  check(pos+start===file.size,'missing or unlisted data');
  const sets=new Map();
  for(const s of m.sets) {
    check(/^[a-z0-9_-]{1,32}$/.test(s.id) && !sets.has(s.id) &&
      /^[A-Za-z0-9 .()_-]{1,90}$/.test(s.title) &&
      ['scripted','computed','benchmark'].includes(s.kind),'unrecognized data set');
    check(Array.isArray(s.shape) && s.shape.length===3 && s.shape.every(x=>Number.isInteger(x)&&x>0&&x<=512) &&
          Array.isArray(s.origin) && s.origin.length===3 && s.origin.every(Number.isFinite),'invalid extent');
    const expected=[[1,0,0,s.origin[0]],[0,1,0,s.origin[1]],[0,0,1,s.origin[2]],[0,0,0,1]];
    check(JSON.stringify(s.affine)===JSON.stringify(expected),'inconsistent spatial transform');
    check(Array.isArray(s.days) && s.days.length>0 && s.days[0]===0 &&
        s.days.every((d,i)=>Number.isFinite(d)&&(!i||d>s.days[i-1])) &&
        ['M2,M4','Reference'].includes(String(s.arms)) && Array.isArray(s.arms),'invalid time or model axis');
    const count=s.shape.reduce((a,b)=>a*b);
    check(count<=16777216 && Array.isArray(s.fields) && s.fields.includes('brain') && s.fields.includes('E') &&
      new Set(s.fields).size===s.fields.length && s.fields.every(f=>['brain','E','P','I','N','V','O'].includes(f)),
      'invalid field list');
    for(const key of [...s.fields,...(s.hasLabels?['labels']:[]),
                       ...['coverage','marker','projectedE'].filter(key=>s.refs[key])]) {
      const maps=s.refs[key];
      check(Array.isArray(maps) && maps.length===s.arms.length,'missing required field');
      for(const row of maps) {
        check(Array.isArray(row) && row.length===s.days.length,'missing time');
        for(const n of row){
          const block=m.blocks[n];
          check(Number.isSafeInteger(n) && block && block.decoded===count*size[block.dtype] &&
                (block.dtype==='|u1')===['labels','marker'].includes(key),'incorrect block shape');
          check(key==='E'||n===maps[0][0],'unsupported time-varying field');
        }
      }
    }
    sets.set(s.id,s);
  }
  if(sets.has('full') && sets.has('crop')) {
    const full=sets.get('full'), crop=sets.get('crop');
    check(Array.isArray(crop.cropXYZ) && crop.cropXYZ.length===3 &&
      crop.cropXYZ.every((n,i)=>Number.isInteger(n) && n>=0 &&
        n+crop.shape[2-i]<=full.shape[2-i] && crop.origin[i]===full.origin[i]+n),'inconsistent crop');
  }
  async function load(ident,arm,day,key){
    const s=sets.get(ident);
    check(s && (s.fields.includes(key)||['coverage','labels','marker','projectedE'].includes(key)),'field unavailable');
    const entry=s.refs[key]?.[s.arms.indexOf(arm)]?.[s.days.indexOf(day)];
    check(Number.isSafeInteger(entry),'no saved state for this request');
    const b=m.blocks[entry], compressed=await read(start+b.offset,b.length);
    check(await hash(compressed)===b.sha256,'block integrity check failed');
    const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const decoded=new Uint8Array(b.decoded);
    let at=0;
    for(;;) {
      const {done,value}=await stream.read();
      if(done) break;
      if(at+value.length>decoded.length){await stream.cancel(); check(false,'decoded size exceeded');}
      decoded.set(value,at); at+=value.length;
    }
    check(at===decoded.length && await hash(decoded)===b.sourceHash,'decoded block integrity failed');
    const result=b.dtype==='|u1'?Float32Array.from(decoded):b.dtype==='<f8'?new Float64Array(decoded.buffer):new Float32Array(decoded.buffer);
    for(let i=0;i<result.length;i++) check(Number.isFinite(result[i]),'nonfinite data');
    // Merge the orientation marker only into the display copy of the label map.
    if(key==='labels' && s.refs.marker) {
      const marker=await load(ident,arm,day,'marker');
      for(let i=0;i<result.length;i++) if(marker[i]) result[i]=4;
    }
    return result;
  }
  return {id,sets:m.sets,load};
}
