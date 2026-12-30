"""Assemble the self-contained atlas without package downloads or a web server."""
from pathlib import Path
import subprocess,base64,csv,json,re,sys,collections,hashlib
root=Path(__file__).resolve().parents[1]
src=root/'source'
sur=root.parent
def read(f):return f.read_text(encoding="utf-8")
def b64(p):return base64.b64encode(p.read_bytes()).decode('ascii')
def data(f):return list(csv.DictReader(f.open(encoding="utf-8-sig",newline="")))
def load(f):return json.loads(read(f))
def encode(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
partial='--preview' in sys.argv
papers=data(sur/'literature/evidence.csv')
for p in papers:
    p['doi']=p['doi'].lower()
K=root/'knowledge'
entries=[]
for name in ['clinical','methods','extensions']:
    f=K/(name+'.json')
    if f.exists():entries.extend(load(f))
    elif not partial:raise FileNotFoundError(f)
index={a['id']:a for a in entries}
if len(index)!=len(entries):raise ValueError([i for i,n in collections.Counter(a['id'] for a in entries).items() if n>1])
sections=[]
for section in 'opening imaging models molecular inverse treatment datasets experiments discussion'.split():
    sections.extend(re.findall(r'\\section\{([^}]+)\}',read(sur/('manuscript/sections/'+section+'.tex'))))
payload=dict(terms=entries, papers=papers,sections=sections,
    trials=data(sur/'literature/trial-links.csv'),tasks=data(sur/'benchmarks/tasks.csv'),
    datasets=data(sur/'datasets/catalogue.csv'),methods=data(sur/'literature/core-methods.csv'),
    bib={b.split('{',1)[1].split(',')[0]:'@'+b.strip() for b in re.split('^@',read(sur/'manuscript/references.bib'),flags=re.M) if b.strip()},
    experiments={f.stem:data(f) for f in sorted((sur/'experiments').glob('*.csv'))},
    anatomy={f.stem:b64(f) for f in sorted((root/'assets').glob('*.zlib'))},
    licenses={f.stem:read(f) for f in sorted((root/'licenses').glob('*.txt'))})
for item in ['equations','teaching','guides','sources','links','visual-questions','clinical-plates','methods-plates','extensions-plates']:
    if (K/(item+'.json')).exists():payload[item]=load(K/(item+'.json'))
if 'equations' in payload:
    js="const k=require('./tools/katex.cjs');const data=JSON.parse(require('fs').readFileSync(0,'utf-8')); console.log(JSON.stringify(data.map(v=>k.renderToString(v.latex,{output:'mathml',displayMode:true,strict:'ignore',throwOnError:true}))));"
    math=json.loads(subprocess.check_output(['node','-e',js],cwd=root,input=encode(payload['equations']).encode()))
    for item,markup in zip(payload['equations'],math):item['markup']=markup
if not partial:
    ids={p['key'] for p in papers}
    assert len(entries)>=330 and len(ids)==155
    for t in entries:
        assert set(t['related'])<=set(index) and set(t['refs'])<=ids and t['refs'],t['id']
        assert all(t[x] for x in 'definition detail example limit term visual'.split()),t['id']
        assert 1<=t['section']<=16 and 0<=t['domain']<16 and 1<=t['tier']<=3
css=''
for font,name,weight,style in [('Inter','inter','100 900','normal'),('Source Serif 4','serif','200 900','normal'),('Source Serif 4','italic','200 900','italic'),('IBM Plex Mono','mono','400','normal'),('STIX Two Math','math','400','normal')]:
    css+="@font-face{font-family:'%s';src:url(data:font/woff2;base64,%s) format('woff2');font-style:%s;font-weight:%s;font-display:swap}\n"%(font,b64(root/'assets'/(name+'.woff2')),style,weight)
for f in ['style.css','labs.css','graph.css']:
    if (src/f).exists():css+=read(src/f)+'\n'
library=read(root/'assets/fflate.min.js')+';\n'+read(root/'assets/three.min.js')
body=''
for s in ['base','brain','anatomy','visuals','home','reference','learning','explore','graph','app']:
    f=src/(s+'.js')
    if f.exists():body+=read(f)+'\n'
    elif not partial:raise FileNotFoundError(f)
lab=read(src/'labs.js') if (src/'labs.js').exists() and not partial else ''
html=read(src/'shell.html').replace('/*STYLE*/',css).replace('/*LIBRARY*/',library).replace('/*DATA*/',encode(payload)).replace('/*LABS*/',lab).replace('/*APP*/',body)
file=root/('.build/preview.html' if partial else 'index.html')
file.parent.mkdir(exist_ok=True)
file.write_text(html,encoding="utf-8")
print(file.name,len(entries),'entries,',len(papers),'studies,',round(file.stat().st_size/1e6,2),'MB')
