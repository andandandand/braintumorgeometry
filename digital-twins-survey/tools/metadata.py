"""Resolve cited DOIs and retain only bibliographic fields. Never persist full abstracts."""
from pathlib import Path
import csv, subprocess, json, time, urllib.parse, sys, re, html
base=Path(__file__).resolve().parents[1]
folder=base/'literature'
db=folder/'metadata.json'
meta=json.loads(db.read_text()) if db.exists() else {}
def norm(d):return d.lower().strip().removeprefix('https://doi.org/')
def compact(x):return re.sub(r'\s+',' ',html.unescape(re.sub('<[^>]+>','',x or ''))).strip()
def fetch(d):
    url='https://api.crossref.org/works/'+urllib.parse.quote(d,safe='/():;')
    b=subprocess.check_output(['curl','-fsSL','--max-time','17','--retry','1',url])
    o=json.loads(b)['message']
    assert norm(o['DOI'])==d
    y=lambda k:(o.get(k,{}).get('date-parts') or [[None]])[0][0]
    year=y('published-print') or y('published') or y('issued')
    if year and year>2026 and y('published-online'):year=y('published-online')
    return dict(title=compact(o['title'][0]),authors=[[a.get('family',a.get('name','')),a.get('given','')] for a in o.get('author',[])],year=year,venue=compact((o.get('container-title') or [o.get('publisher','')])[0]),volume=o.get('volume',''),pages=o.get('page',o.get('article-number','')),kind=o['type'],doi=o['DOI'],online=y('published-online'))
paths=list(folder.glob('*.tsv'))
dois=[norm(r[1]) for p in paths for r in csv.reader(p.open(),delimiter='\t') if r]
if '--preload' in sys.argv:
    rows=list(csv.DictReader((folder/'screening/retrieved.csv').open()))
    dois.extend([rows[i-1]['doi'] for i in [2,10,16,21,24,25,35,39,40,49,61,62,64,66,67,68,69,71,76,81,88,89,99,102,106,112,119,121,143,149,150,152,154,155,157,158,161,162,163,165,176,180,182,190,226,238,245,247,248,250]])
for d in dict.fromkeys(dois):
    if not d.startswith('10.') or d in meta:continue
    try:
        meta[d]=fetch(d)
        db.write_text(json.dumps(meta,ensure_ascii=False,indent=1,sort_keys=True)+'\n')
        print(len(meta),d,meta[d]['title'][:45],flush=True)
    except Exception as e: print('ERROR',d,str(e),flush=True)
    time.sleep(.28)
