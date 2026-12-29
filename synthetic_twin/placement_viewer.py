"""Generate an offline private compositor without changing the public demo.

python -m synthetic_twin.placement_viewer --out /private/location/PlacementViewer.html
Use --bundle only for a private copy. That HTML contains the selected source data.
"""
import argparse
import base64
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).parent
PART = 3 * 256 * 1024  # complete base64 triples, 1 MiB text nodes


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected viewer template near {old[:80]!r}')
    return source.replace(old, new)


def _between(source, first, last, new):
    start = source.index(first)
    end = source.index(last, start + len(first))
    return source[:start] + new + source[end:]


def _reader():
    reader = (HERE / 'evolution_reader.js').read_text()
    reader = _between(reader, 'async function openDemo()', 'async function openBundle(file)', '')
    reader = _once(reader, 'm.schema===2', "m.source==='Private composite' && m.schema===2")
    reader = _once(reader, 'b.length<=16777216', 'b.length<=34603008')
    reader = _once(reader, 'b.decoded<=16777216', 'b.decoded<=33554432')
    reader = _once(reader, 'Number.isInteger(x)&&x>0&&x<=64)&&vec(s.origin)',
                   'x===160)&&vec(s.origin)&&s.origin.every(Number.isInteger)')
    reader = _between(reader, '  check(vec(s.cropXYZ)', '  check(dates(s.days)', """  check(vec(s.cropXYZ)&&s.cropXYZ.every(n=>n===0),'unexpected crop offset');
  check(vec(s.lesionRadii)&&s.lesionRadii.every(r=>r>0&&r<=80)&&
        vec(s.lesionCenter)&&s.lesionCenter.every((x,i)=>x>=s.origin[i]&&x<=s.origin[i]+159),
        'invalid lesion bounds');
""")
    reader = _once(reader, "    return result;", """    if(key==='labels')for(const v of result)check(v<=3,'invalid fixed label');
    if(key==='brain')for(const v of result)check(v>=0&&v<=1,'anatomy outside normalized range');
    return result;""")
    return reader


def _template():
    page = (HERE / 'evolution.html').read_text()
    page = _once(page, '/*READER*/', _reader())
    page = _once(page, '<title>Glioma evolution · Coupled model</title>',
                 '<title>Private research · Glioma placement</title>')
    page = _once(page, '<h1>Glioma evolution</h1>', '<h1>Glioma placement</h1>')
    page = _once(page, '<span id="origin"></span>', '<span id="origin">Private research composite</span>')
    page = _once(page, "        $('origin').textContent='Computed · synthetic';",
                 "        $('origin').textContent='Private research composite';")
    page = _once(page, 'Opening synthetic volume…', 'Opening private volume…')
    page = _once(page, 'glioma-evolution-view.json', 'private-placement-view.json')
    page = _between(page, "        $('provenance').textContent=", '        chartDay=undefined;',
                    """        $('provenance').textContent='Private research composite. A tumor annotation is placed in generated anatomy. Trajectories are simulations, not clinical forecasts. Curves cover the full grid. Edema integrates the fluid index.';
""")
    page = _once(page, '<div id="app">', """<div id="welcome">
<div><h2>Open a private research composite</h2>
<p>Select a local GTV bundle to explore a simulated tumor in generated anatomy. The viewer reads selected data from this device and makes no network requests.</p>
<button class="primary" id="browse"><svg><use href="#openIcon"/></svg>Choose local bundle</button>
<small>Research use only · Keep files and screenshots private</small></div>
</div>
<div id="app" inert>""")
    page = _once(page, '</style>', """#origin{color:#ffd184;font-weight:600}
#welcome{position:absolute;inset:56px 0 0;background:#0b141f;z-index:3;display:grid;place-items:center}
#welcome>div{max-width:480px;margin:26px}
#welcome h2{font-size:24px;letter-spacing:-.025em}
#welcome p{font-size:15px;line-height:1.55;color:#bdcfe1;margin:13px 0 22px}
#welcome button{min-height:39px;padding:8px 14px}
#welcome small{display:block;margin-top:16px}
#guide{max-width:calc(100% - 12px);overflow-x:auto}
#guide button{padding-inline:7px}
#guide button[data-preset=brain]{color:#ccdae9}
@media(max-width:780px){#welcome{inset:100px 0 0}}
</style>""")
    page = _once(page, '<button data-preset="cutaway">', '<button data-preset="brain">Brain context</button><button data-preset="cutaway">')
    page = _once(page, "        if(data!==demo)$('dataset').add(new Option('Return to built-in demo','@demo'));",
                 """        if(demo&&data!==demo)$('dataset').add(new Option('Return to embedded volume','@demo'));
        $('dataset').disabled=$('dataset').options.length===1;
        $('app').inert=false;$('welcome').hidden=true;$('open').disabled=false;
        for(const k of ['dataset','save','restore'])$(k).hidden=false;""")
    page = _once(page, 'const crop=g.size.some(n=>n<64);', 'const crop=false;')
    page = _once(page, "data===demo?'Built-in':'Local'", "data===demo?'Embedded':'Local'")
    page = _once(page, "const CPU_BUDGET=96*1024*1024, GPU_BUDGET=64*1024*1024;",
                 "const CPU_BUDGET=768*1024*1024, GPU_BUDGET=256*1024*1024;")
    page = _once(page, 'the 64 MiB limit', 'the 256 MiB limit')
    page = _once(page, "pin:pointFor(set,1),camera:[.53,.81,1.08],axis:2,cut:set.lesionCenter[2]+1,",
                 "pin:pointFor(set,0),camera:[.53,.81,1],context:false,axis:2,cut:set.landmarks.Core[2]+.5,")
    page = _once(page, 'step:.5,linked:true', 'step:1,linked:true')
    page = _once(page, "['pair','outline','linked','combined','chartDelta']", "['pair','outline','linked','combined','chartDelta','context']")
    page = page.replace("'cutaway','composite','tumor','edema','necrosis'", "'brain','cutaway','composite','tumor','edema','necrosis'")
    page = _once(page, "cut:name==='cutaway'?set.lesionCenter[2]+1:g.high[2]",
                 "context:name==='brain',cut:name==='cutaway'?set.landmarks.Core[2]+.5:g.high[2]")
    page = _once(page, "    if(name==='cutaway')v.camera=[.53,.81,1.08];", """    if(name==='cutaway'||name==='brain'||view.context)v.camera=[.53,.81,1];
    if(name==='brain')appearance[0].opacity=21;""")
    page = _once(page, "$('fit').onclick=()=>setCamera(.53,.81,1.08);",
                 "$('fit').onclick=()=>{view.context=false;view.preset=null;refreshGuide();setCamera(.53,.81,1);};")
    page = _once(page, 'const base=36;', 'const base=view.context?210:Math.max(32,2.95*Math.max(...set.lesionRadii));')
    page = _once(page, '    const center=set.lesionCenter;\n    const width=',
                 '    const center=view.context?g.low.map((lo,i)=>lo+g.size[i]/2):set.lesionCenter;\n    const width=')
    page = _once(page, 'return {width:gl.drawingBufferWidth', 'return {spanMm:geometry().span,metricDays:set.metricDays.slice(),width:gl.drawingBufferWidth')
    # Never substitute the phantom ellipsoid for the placed, irregular annotation.
    # Sample categorical values at nearest centers in the fourth texture channel.
    page = _between(page, '        if(view.outline && set.hasLabels) {', '        const [px,py]=project(view.pin);', '')
    page = _once(page, "const list=kind==='base'?keys.slice(0,4):keys.slice(4);",
                 "const list=kind==='base'?keys.slice(0,4):[...keys.slice(4),'labels'];")
    page = _once(page, 'uniform bool signedMap,linearOutput,combinedTumor;', 'uniform bool signedMap,linearOutput,combinedTumor,showAnnotation;')
    page = _once(page, 'float trans=1., moment=0., mass=0.;', 'float trans=1., moment=0., mass=0., labelDepth=0.;')
    page = _once(page, '        vec4 c=coefficients(p);', """        if(showAnnotation && !linearOutput) {
            ivec3 cell=ivec3(clamp(floor(p*gridSize),vec3(0.),gridSize-1.));
            if(texelFetch(stateTex,cell,0).a>.5)labelDepth+=ds;
        }
        vec4 c=coefficients(p);""")
    page = _once(page, '    outPixel=vec4(toSRGB(radiance+trans*background),1.);', """    vec3 displayed=radiance+trans*background;
    if(showAnnotation && labelDepth>0.)
        displayed=mix(displayed,vec3(.36,.8,.99),.045+.64*exp(-.30*labelDepth));
    outPixel=vec4(toSRGB(displayed),1.);""")
    page = _once(page, "    gl.uniform1i(u('combinedTumor'),view.combined);",
                 "    gl.uniform1i(u('combinedTumor'),view.combined);gl.uniform1i(u('showAnnotation'),view.outline);")
    page = _once(page, "    $('open').onclick=()=>$('bundle').click();", """    $('open').onclick=()=>$('bundle').click();
    $('browse').onclick=$('open').onclick;""")
    page = _once(page, """    demo=await openDemo();
    await apply(initial(demo.sets[0]),demo);$('app').inert=false;
    new ResizeObserver(()=>resize(null,null)).observe($('stage'));
    return stats();""", """    new ResizeObserver(()=>resize(null,null)).observe($('stage'));
    $('loading').hidden=true;
    if(!embeddedSource)return null;
    $('browse').disabled=true;$('open').disabled=true;
    $('browse').textContent='Opening embedded volume…';
    try {
        demo=await openBundle(embeddedSource);
        await apply(initial(demo.sets[0]),demo);
        return stats();
    } finally {
        $('open').disabled=false;$('browse').disabled=false;
        $('browse').textContent='Choose local bundle';
    }""")
    page = _once(page, "    $('app').inert=true;wire();setupGL();resize();", """    $('app').inert=true;
    for(const k of ['dataset','save','restore'])$(k).hidden=true;
    wire();setupGL();resize();""")
    page = _once(page, "    $('loading').textContent='Checking local trajectory…';", """    if(!view){$('browse').disabled=true;$('browse').textContent='Reading local volume…';}
    $('loading').textContent='Checking local trajectory…';""")
    page = _once(page, """        if(ticket===generation)showError(e);
        throw e;
    }
}
async function preset""", """        if(ticket===generation)showError(e);
        throw e;
    } finally {
        if(ticket===generation){$('browse').disabled=false;$('browse').textContent='Choose local bundle';}
    }
}
async function preset""")
    return page


# Use inert base64 text nodes for optional self-contained private exports. Only
# requested ranges are decoded, with at most one 768 KiB input chunk at a time.
EMBEDDED = """
const embeddedSource={size:EMBED_SIZE,slice(start,end){
    return {async arrayBuffer(){
        const out=new Uint8Array(end-start),chunk=EMBED_CHUNK;
        for(let offset=start;offset<end;){
            const index=Math.floor(offset/chunk),a=offset%chunk;
            const size=Math.min(end-offset,chunk-a);
            const first=Math.floor(a/3),last=Math.ceil((a+size)/3);
            const encoded=document.getElementById('gtv-'+index).textContent.slice(4*first,4*last);
            const raw=atob(encoded),skip=a-3*first;
            for(let j=0;j<size;j++)out[offset-start+j]=raw.charCodeAt(skip+j);
            offset+=size;
        }
        return out.buffer;
    }};
}};
"""


def write_viewer(path, bundle=None):
    """Write the standalone picker, or a private HTML with indexed embedded bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page = _template()
    source = 'const embeddedSource=null;'
    if bundle is not None:
        bundle = Path(bundle)
        if path.resolve() == bundle.resolve():
            raise ValueError('Viewer output would replace its data source')
        source = EMBEDDED.replace('EMBED_SIZE', str(bundle.stat().st_size)).replace('EMBED_CHUNK', str(PART))
    page = _once(page, '/*EMBED*/', source)
    begin, end = page.split('<script>\n"use strict";', 1)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(begin.encode())
            if bundle is not None:
                with bundle.open('rb') as src:
                    index = 0
                    while raw := src.read(PART):
                        out.write(f'<script type="application/octet-stream" id="gtv-{index}">'.encode())
                        out.write(base64.b64encode(raw))
                        out.write(b'</script>\n')
                        index += 1
            out.write(b'<script>\n"use strict";')
            out.write(end.encode())
            out.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bundle', type=Path)
    args = parser.parse_args()
    write_viewer(args.out, args.bundle)
