"""Bounded discovery, Python standard library. Pass an empty output directory."""
import csv, json, time, sys, pathlib, urllib.parse, subprocess, re
root=pathlib.Path(__file__).resolve().parents[1]
out=pathlib.Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
cache=out/'.cache'
cache.mkdir(exist_ok=True)
ncbi='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
def get(key,base,**kwargs):
    f=cache/(key+'.json')
    url=base+'?'+urllib.parse.urlencode(kwargs)
    if f.exists():return json.loads(f.read_text())
    time.sleep(.42)
    raw=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','25',url])
    obj=json.loads(raw)
    if 'error' in obj: raise RuntimeError(obj['error'])
    f.write_bytes(raw)
    return obj
def clean(s):return re.sub(r'\s+',' ',s or '').strip()
records=[]; queries=[]
for name,term in csv.reader((root/'literature/search-queries/pubmed.tsv').open(),delimiter='\t'):
    try:
        term='('+term+') AND ("1000/01/01"[dp] : "2026/12/30"[dp])'
        res=get(name,ncbi+'esearch.fcgi',db='pubmed',term=term,sort='relevance',retmax=30,retmode='json')['esearchresult']
        ids=res['idlist']
        sms=get(name+'meta',ncbi+'esummary.fcgi',db='pubmed',id=','.join(ids),retmode='json')['result'] if ids else {}
        for j,k in enumerate(ids,1):
            o=sms[k];doi=next((x['value'] for x in o['articleids'] if x['idtype']=='doi'),'')
            records.append(['PubMed',name,j,k,doi.lower(),clean(o['title'])])
        queries.append(['PubMed',name,term,res['count'],len(ids),str(res.get('warninglist',''))])
        print(name,res['count'],len(ids),flush=True)
    except Exception as e:print(name,str(e),flush=True)
oa='https://api.openalex.org/works'
for name,params in [('model',{'search':'glioma personalized growth model MRI treatment planning'}),('twin',{'search':'glioblastoma digital twin radiogenomics'}),('forward',{'filter':'cites:W7135183259'}),('backward',{'filter':'cited_by:W7135183259'})]:
    params['filter']=(params.get('filter','')+',to_publication_date:2026-12-30').strip(',')
    try:
        res=get(name,oa,**params,**{'per_page':25,'select':'id,doi,title'})
        for j,o in enumerate(res['results'],1):
            records.append(['OpenAlex',name,j,o['id'].rsplit('/',1)[1],(o['doi'] or '').lower().replace('https://doi.org/',''),clean(o['title'])])
        queries.append(['OpenAlex',name,json.dumps(params),res['meta']['count'],len(res['results']),''])
        print(name,res['meta']['count'],len(res['results']),flush=True)
    except Exception as e:print(name,str(e),flush=True)
for path,data,head in [('queries',queries,'index group query hits sampled warnings'),('retrieved',records,'index group rank id doi title')]:
    with (out/(path+'.csv')).open('w',newline='') as fh:
        writer=csv.writer(fh,lineterminator="\n");writer.writerow(head.split());writer.writerows(data)
