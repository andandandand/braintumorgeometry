"""Rebuild the public extraction, rank-level ledger, bibliography and typeset counts."""
from pathlib import Path
import csv, json, re, collections, unicodedata
base=Path(__file__).resolve().parents[1]
folder=base/'literature'
meta=json.loads((folder/'metadata.json').read_text())
def norm(s):return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKD',s).lower())
def clean(s):
    return s.replace('‐','-').replace('–','--').replace('’',"'").replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def put(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
scols='key doi title design cohort input endpoint finding limitation capability molecular design_code role'.split()
rows={}
for p in sorted(folder.glob('*.tsv')):
    for line in csv.reader(p.open(),delimiter='\t'):
        if not line:continue
        assert len(line)==13,line
        r=dict(zip(scols,line));doi=r['doi'].lower()
        assert doi not in rows,doi
        o=meta[doi]
        if r['key'] in ('compKansal','expWave'):
            o['authors']=[[a.title(),b] for a,b in o['authors']]
        if r['key']=='molCDKN':o.update(volume='21',pages='1519-1528') # PMID 31832685
        if r['key']=='sRobust':o.update(volume='3') # PMID 30758984
        if r['key']=='molCurtin':o.update(volume='advance online publication')
        if r['key']=='rBTIP':
            # Crossref omits the author list. PubMed 26250565 provides the byline.
            o['authors']=[[a,''] for a in ('Ellingson BM','Bendszus M','Boxerman J','Barboriak D','Erickson BJ','Smits M','Nelson SJ','Gerstner E','Alexander B','Goldmacher G','Wick W','Vogelbaum M','Weller M','Galanis E','Kalpathy-Cramer J','Shankar L','Jacobs P','Pope WB','Yang D','Chung C','Knopp MV','Cha S','van den Bent MJ','Chang S','Yung WK','Cloughesy TF','Wen PY','Gilbert MR')]
            o['authors']=[[a.rsplit(' ',1)[0],'. '.join(a.rsplit(' ',1)[-1])+'.'] for a,b in o['authors']]+[['Jumpstarting Brain Tumor Drug Development Coalition Imaging Standardization Steering Committee','']]
            o.update(volume='17',pages='1188-1198')
        if r['key']=='rNASEM':o['authors']=[['National Academies of Sciences, Engineering, and Medicine','']]
        if r['key']=='rHE':o['venue']='medRxiv (preprint)'
        assert o['authors'] and o['title'] and o['year']<=2026 and doi==o['doi'].lower()
        r.update(title=o['title'],year=o['year'],first_author=o['authors'][0][0],venue=o['venue'],doi=o['doi'],url='https://doi.org/'+o['doi'])
        r['authors']=' | '.join(a+(', '+b if b else '') for a,b in o['authors'])
        rows[doi]=r
# Numbers are one-based positions in the frozen discovery export. They document
# human-readable scope triage and are intentionally not portable to a new search.
other=set(map(int,'1 6 7 11 12 13 15 17 20 22 26 29 30 31 32 33 34 36 37 38 41 42 43 44 46 47 48 50 51 52 54 55 58 59 60 63 65 70 72 74 75 77 78 79 80 82 83 85 86 87 91 93 97 101 109 124 125 126 127 129 130 135 136 137 146 179 184 187 192 193 195 196 197 198 199 200 201 202 203 204 206 207 208 209 210 211 212 214 215 216 217 218 219 220 221 223 224 225 227 228 229 230 231 232 233 235 240 241 242 243 245 246 249'.split()))
ledger=[];seen={};tt={norm(r['title']):d for d,r in rows.items()}
samples=collections.defaultdict(list)
records=list(csv.DictReader((folder/'screening/retrieved.csv').open()))
for i,r in enumerate(records,1):
    doi=r['doi'].lower() or tt.get(norm(r['title']),'')
    ident=doi or norm(r['title'])
    key=rows[doi]['key'] if doi in rows else ''
    if ident in seen: reason='Repeat of row '+str(seen[ident])
    elif key:reason='Extracted'
    elif i in (19,90): reason='Earlier or alternate version'
    elif i in other:reason='Outside selected modeling or observation tasks'
    else:reason='Adjacent literature, not selected for focal synthesis'
    seen.setdefault(ident,i)
    if key:samples[key].append(str(i))
    ledger.append(dict(row=i,**r,disposition=reason,key=key))
put(folder/'screening/decisions.csv',ledger)
bib=[]
for d,r in rows.items():
    k=r['key'];o=meta[d];r['search_rows']=' '.join(samples[k]) or 'targeted'
    names=[clean(a)+', '+clean(b) if b else '{'+clean(a)+'}' for a,b in o['authors']]
    # Full bylines are preserved in evidence.csv. Abbreviate long consortium bylines in print.
    authors=' and '.join(names if len(names)<=8 else names[:6]+['others'])
    typ={'book-chapter':'incollection','posted-content':'misc','edited-book':'book'}.get(o['kind'],'article')
    b=dict(author=authors,title='{'+clean(o['title'])+'}',year=str(o['year']))
    b[dict(book='publisher',incollection='booktitle',misc='howpublished').get(typ,'journal')]=clean(o['venue'])
    if typ=='incollection':b['publisher']='Springer'
    if o['volume']:b['volume']=o['volume']
    if o['pages']:b['pages']=clean(o['pages']).replace('---','--')
    b['doi']=o['doi']
    bib.append('@'+typ+'{'+k+',\n'+',\n'.join('  '+field+' = {'+value+'}' for field,value in b.items())+'\n}')
put(folder/'evidence.csv',list(rows.values()))
(base/'manuscript/references.bib').write_text('\n\n'.join(bib)+'\n')
stats=collections.Counter('repeat' if a['disposition'].startswith('Repeat') else a['disposition'] for a in ledger)
counts=dict(Records=len(ledger),Unique=len(seen),Included=len(rows),Matched=stats['Extracted'],Targeted=len(rows)-stats['Extracted'],Duplicates=stats['repeat'],Outside=stats['Outside selected modeling or observation tasks'],Adjacent=stats['Adjacent literature, not selected for focal synthesis'],Versions=stats['Earlier or alternate version'])
for typ in ('core','enabling','contextual'):counts[typ.capitalize()]=sum(r['role'].lower()==typ for r in rows.values())
print(counts)
print(collections.Counter(r['design_code'] for r in rows.values()),collections.Counter(r['capability'] for r in rows.values()))
(base/'manuscript/counts.tex').write_text(''.join('\\newcommand{\\n'+k+'}{'+str(v)+'}\n' for k,v in counts.items()))
