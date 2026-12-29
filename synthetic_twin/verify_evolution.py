"""Reproduce the published numerical tables and cross-check the embedded trajectory."""
import argparse
import base64
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import zipfile
import zlib

import numpy as np

from .evolution import HERE, DYNAMIC, ARMS, WEEKLY, read_fields, embed, timeline
from .evolution_plot import render
from .evolution_report import experiments, summarize

RESULTS=HERE/'results/evolution'
DEMO=HERE/'demo'


def pack_logs(root):
    """Include compact synthetic logs and the base replay, never bulk snapshots."""
    with zipfile.ZipFile(RESULTS/'profiles.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,*_ in experiments():
            for file in ('daily.jsonl','report.json','run.json'):
                z.write(root/name/file,f'{name}/{file}')
        z.write(root/'coupled/replay.npz','coupled/replay.npz')


def check_profiles(where):
    expected={f'{name}/{file}' for name,*_ in experiments() for file in ('run.json','report.json','daily.jsonl')}
    expected.add('coupled/replay.npz')
    with zipfile.ZipFile(RESULTS/'profiles.zip') as archive:
        assert set(archive.namelist())==expected and not archive.testzip()
        archive.extractall(where)
    checks=summarize(where,where)
    for name in ('comparisons.csv','sensitivity.json'):
        assert (where/name).read_bytes()==(RESULTS/name).read_bytes()
    for name in ('run.json','report.json','daily.jsonl'):
        assert (where/'coupled'/name).read_bytes()==(RESULTS/name).read_bytes()
    source=json.loads((RESULTS/'run.json').read_text())
    for name,checksum in source['source_sha256'].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==checksum
    digest=sha256((where/'coupled/replay.npz').read_bytes()).hexdigest()
    for name,*_,flag in experiments():
        if flag=='fixed':
            assert json.loads((where/name/'run.json').read_text())['history_sha256']==digest
    with np.load(where/'coupled/replay.npz',allow_pickle=False) as r:
        assert r['history'].shape==(56,4096) and r['uniforms'].shape==(56,4096)
        np.testing.assert_array_equal(np.sort(r['permutation']),np.arange(4096))
        assert np.all(r['lower_ras']==-32) and r['groups'].shape==(64,64,64)
    rows=timeline(RESULTS)
    assert render(rows)==(RESULTS/'trajectories.svg').read_text()
    with (RESULTS/'daily.csv').open() as source:
        entries=list(csv.DictReader(source))
        assert len(entries)==228
        for line in entries:
            metrics=rows[int(line['day'])]['arms'][line['arm']]
            assert all(np.isclose(float(v),metrics[k],rtol=2e-7,atol=1.e-8)
                       for k,v in line.items() if k not in ('day','arm'))
    print('Reproduced',checks['completed_runs'],'profile summaries, 228 arm/dates and the SVG.')


def check_bundles(where,full=None):
    page=(DEMO/'GliomaEvolution.html').read_text()
    package=base64.b64decode(page.split('const DEMO_BASE64="',1)[1].split('"',1)[0],validate=True)
    weekly=where/'weekly.gtv'
    weekly.write_bytes(package)
    embed(weekly,where/'review.html')
    assert page==(where/'review.html').read_text()
    rows=timeline(RESULTS)
    audit=json.loads((RESULTS/'audit.json').read_text())
    assert audit['snapshots']==228 and audit['maximum_oxygen_residual']<=1e-6
    for j,arm in enumerate(ARMS):
        for d in WEEKLY:
            data,fields=read_fields(weekly,arm,d)
            assert data['days']==list(WEEKLY)
            low=data['cropXYZ'][::-1]
            window=tuple(slice(k,k+n) for k,n in zip(low,data['shape']))
            if full:
                meta,original=read_fields(full,arm,d)
                assert meta['days']==list(range(57))
                for k,v in fields.items():
                    np.testing.assert_array_equal(v,original[k][window])
            for k in DYNAMIC:
                for point,ref in zip(audit['probe_zyx'],audit['probes'][f'{arm}-{d}'][k]):
                    assert fields[k][tuple(np.subtract(point,low))]==ref
        for i,entry in enumerate(data['metrics'][j]):
            ref=rows[i]['arms'][arm]
            assert entry['day']==i
            for key,source in (('viable','viable_ml'),('external','external_ml'),
                               ('edema','E_integral'),('necrotic','N_ml')):
                assert entry[key]==ref[source]
    report=json.loads((RESULTS/'browser.json').read_text())
    assert report['networkRequests']==report['uncaughtErrors']==0
    assert report['daily']['frames']==57 and report['returnedToEmbedded']
    print('Verified all 324 landmark readings, both daily curves and viewer source.')
    check_atlases(weekly,full)


def check_atlases(weekly,full):
    """Decode the native RGB16 tiles and check their registration against browser arrays."""
    days=range(57) if full else WEEKLY
    with zipfile.ZipFile(DEMO/'Omniverse-evolution.zip') as stage:
        assert stage.testzip() is None
        assert stage.read('Light/coupled_native.mdl')==(HERE/'coupled_native.mdl').read_bytes()
        assert len([n for n in stage.namelist() if n.endswith('.png')])==115
        for day in days:
            data,fields=read_fields(full or weekly,'M2',day)
            crop=tuple(slice(k,k+n) for k,n in zip(data['cropXYZ'][::-1],data['shape']))
            groups=[(f'{group}{day:03}',group) for group in ('PIN','EOV')]
            if not day:
                groups.append(('brain',['brain']*3))
            for name,keys in groups:
                png=stage.read(f'Light/textures/{name}.png')
                # The writer emits a single IDAT in unfiltered, big-endian RGB16.
                assert png[24:26]==bytes((16,2)) and png[37:41]==b'IDAT'
                size=int.from_bytes(png[33:37],'big')
                lines=np.frombuffer(zlib.decompress(png[41:41+size]),'u1').reshape(512,3073)
                assert not lines[:,0].any()
                pixels=lines[:,1:].copy().view('>u2').reshape(512,512,3)
                slices=np.stack([pixels[y:y+64,x:x+64][::-1]
                                 for y in range(0,512,64) for x in range(0,512,64)])
                for j,k in enumerate(keys):
                    source=fields[k].astype('f4').astype('f8')
                    target=np.rint(np.clip(source,0,1)*65535).astype('u2')
                    np.testing.assert_array_equal(slices[crop][...,j],target)
    print('Verified native atlas channels against M2 on',len(days),'dates.')


def check_captures(where):
    from .coupled_native_check import measure
    for name in ('native-controls','native-daily'):
        with zipfile.ZipFile(RESULTS/(name+'.zip')) as archive:
            assert archive.testzip() is None
            archive.extractall(where)
    assert (where/'all-days/frames.json').read_bytes()==(RESULTS/'native-frames.json').read_bytes()
    assert measure(where/'proof',where/'all-days')==json.loads((RESULTS/'native-controls.json').read_text())
    print('Verified isolated RTX controls, stage comparisons and 56 daily transitions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack-logs',type=Path)
    parser.add_argument('--daily',type=Path)
    parser.add_argument('--native',action='store_true',help='remeasure the RTX captures with Pillow')
    args=parser.parse_args()
    if args.pack_logs:
        pack_logs(args.pack_logs)
    with tempfile.TemporaryDirectory() as tmp:
        check_profiles(Path(tmp))
        check_bundles(Path(tmp),args.daily)
        if args.native:
            check_captures(Path(tmp))
