"""Cross-check a packaged HTML viewer against its source and published synthetic audit."""
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from .archive import html

HERE = Path(__file__).parent
RESULTS = HERE/'results'


def check():
    page = (HERE/'demo/GliomaLab.html').read_text()
    payload = base64.b64decode(page.split('const DEMO_BASE64="',1)[1].split('"',1)[0], validate=True)
    magic,size = struct.unpack('<4sI',payload[:8])
    data = payload[40:40+size]
    assert magic==b'GTV1' and sha256(data).digest()==payload[8:40]
    assert payload[:128]==(HERE/'demo/broken.gtv').read_bytes()
    doc = json.loads(data)
    assert doc == json.loads((RESULTS/'manifest.json').read_text())
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/'phantom.gtv').write_bytes(payload)
        html(folder)
        assert page==(folder/'GliomaLab.html').read_text(), 'Rebuild HTML from the current template'
    blocks = []
    pos = 0
    for b in doc['blocks']:
        assert pos==b['offset']
        start = 40+size+pos
        packed = payload[start:start+b['length']]
        assert sha256(packed).hexdigest()==b['sha256']
        raw = gzip.decompress(packed)
        assert sha256(raw).hexdigest()==b['sourceHash'] and len(raw)==b['decoded']
        blocks.append(np.frombuffer(raw,b['dtype']))
        pos += b['length']
    assert 40+size+pos==len(payload)
    sets = {s['id']:s for s in doc['sets']}

    def field(name,k,model=0,time=0):
        s = sets[name]
        return blocks[s['refs'][k][model][time]].reshape(s['shape'])

    for k,arms in sets['full']['refs'].items():
        for arm,days in enumerate(arms):
            for day in range(len(days)):
                a = field('full',k,arm,day)
                b = field('crop',k,arm,day)
                np.testing.assert_array_equal(a[20:52,14:54,6:54],b)

    geometry = json.loads((RESULTS/'geometry.json').read_text())
    numerics = json.loads((RESULTS/'numerics.json').read_text())
    report = json.loads((RESULTS/'browser.json').read_text())
    performance = json.loads((RESULTS/'performance.json').read_text())
    assert geometry['oxygen']['relative_residual']<1e-6 and numerics['passed']
    for name,value in numerics['source_sha256'].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==value
    for run in (report,performance):
        assert run['offline'] and not any(run['storedKeys'].values())
        assert not run['httpOrSocketRequests'] and not run['uncaughtErrors']
    assert performance['performance']['config']['set']=='stress'
    assert performance['performance']['passed']
    tests = report['tests']
    for key,name,k,time in [('uniform','fluid','E',1),('pulse','pulse','E',1),
                             ('oxygen','full','O',0),('left','full','E',1)]:
        probe = tests[key]
        val = field(name,k,time=time)[tuple(reversed(probe['index']))]
        assert float(val)==probe['value']
    assert tests['uniform']['value']==numerics['checks']['fast_fluid']['probe_float32']
    assert tests['relativeError']<.01 and max(s['error'] for s in tests['slab'])<=.005
    assert tests['left']['difference']==-tests['right']['difference']==-.125
    for case in ('phantom','constant'):
        metadata = json.loads((RESULTS/'native'/case/'frames.json').read_text())
        assert metadata['scene']==case+'.usda'
    assert (RESULTS/'native/phantom/day0.png').read_bytes()==(RESULTS/'native/constant/day0.png').read_bytes()
    with zipfile.ZipFile(HERE/'demo/Omniverse-phantom.zip') as archive:
        assert archive.testzip() is None
        assert len([f for f in archive.namelist() if f.endswith('.vdb')])==10
        assert 'phantom.usda' in archive.namelist() and 'constant.usda' in archive.namelist()
    print(f"Verified the HTML build, {len(blocks)} unique arrays, all crops, source probes and reports.")


if __name__=='__main__':
    check()
