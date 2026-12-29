"""Generate an owner-only HTML report and paired summaries for a single placement."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from .placement_audit import _controls
from .evolution import timeline

ARMS=('M1','M2','M3','M4')
COLORS=('#bdc7da','#69e6cb','#fabc65','#c799ff')
SEEDS=list(range(42,50))


def statistics(draws):
    if [d['seed'] for d in draws]!=SEEDS:
        raise ValueError('Require exactly one result per registered seed')
    values=[d['delta_external_ml'] for d in draws]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Nonfinite endpoint')
    return dict(paired_draws=len(draws),positive=sum(v>0 for v in values),
                negative=sum(v<0 for v in values),ties=values.count(0),
                mean_ml=mean(values),median_ml=median(values),min_ml=min(values),max_ml=max(values),
                reversals=sum(d['delta_020_ml']*d['delta_030_ml']<0 for d in draws))


def chart(title,unit,values):
    low=min(min(v) for v in values.values())
    high=max(max(v) for v in values.values())
    scale=max(high-low,1e-6)
    if high==low:
        low-=scale/2
        high+=scale/2
    content=[f'<article><h3>{title} <small>{unit}</small></h3>',
             f'<svg role="img" aria-label="{title}, day zero through day 56" viewBox="0 0 540 210">']
    for i in range(5):
        y=19+39*i
        content.append(f'<path d="M75 {y}h446" stroke="#30455b"/><text x="65" y="{y+4}" text-anchor="end">{high-i*scale/4:.3f}</text>')
        content.append(f'<text x="{75+i*111.5}" y="201" text-anchor="middle">{i*14}</text>')
    if low<0<high:
        content.append(f'<path d="M75 {19+156*high/scale}h446" stroke="#d3dde6" stroke-dasharray="4 4"/>')
    for arm,series in values.items():
        color=COLORS[ARMS.index(arm)] if arm in ARMS else COLORS[1]
        points=' '.join(f'{75+446*j/56:.2f},{19+156*(high-v)/scale:.2f}' for j,v in enumerate(series))
        content.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.8" fill="none"><title>{arm} · {series[-1]:.4f} {unit}</title></polyline>')
    return ''.join(content)+('</svg></article>')


def page(rows,draws,stats,main,audit):
    start=rows[0]['arms']['M2']
    end=rows[-1]['arms']
    case=end['M2']
    def series(k):
        return {arm:[r['arms'][arm][k] for r in rows] for arm in ARMS}
    def lowest(k):
        return min(rows,key=lambda x:x['arms']['M2'][k])['day']
    def peak(k):
        return max(rows,key=lambda x:x['arms']['M2'][k])['day']
    plots=[chart('Viable burden','mL',series('viable_ml')),
           chart('Edema index integral','index·mL',series('E_integral')),
           chart('Necrotic occupancy','mL',series('N_ml')),
           chart('Outside gain, M2 minus M4','µL',{'Paired contrast':[r['delta_external_ml']*1000 for r in rows]})]
    headings=('Deterministic','Local automaton','Global match','Regional match')
    legend=''.join(f'<b style="color:{c}">{a} · {name}</b>' for a,name,c in zip(ARMS,headings,COLORS))
    table=''
    for label,v in [('Day 0',start),*end.items()]:
        numbers=''.join(f'<td>{v[f]:.3f}</td>' for f in ('viable_ml','external_change_ml','E_integral','N_ml','volume_020_ml','volume_030_ml'))
        table+=f'<tr><th>{label}</th>{numbers}</tr>'
    pairs=''.join(f'<tr><th>{d["seed"]}</th>'+''.join(f'<td>{d[f]*1000:+.2f}</td>' for f in
        ('delta_external_ml','delta_020_ml','delta_030_ml'))+'</tr>' for d in draws)
    memory=(f"Peak allocated CUDA tensors used {main['peak_cuda_bytes']/2**30:.2f} GiB."
            if main['peak_cuda_bytes'] is not None else "This test used a CPU worker.")
    change='rose' if case['viable_ml']>start['viable_ml'] else 'changed'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; media-src 'self' file:; img-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>Private study · Glioma evolution</title>
<style>
*{{box-sizing:border-box}}body{{background:#0b1521;color:#e8eff7;font:17px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1220px;margin:auto;padding:36px 5% 80px}}
h1{{font-size:clamp(34px,5vw,59px);letter-spacing:-.04em;margin:8px 0;line-height:1.12}}
h2{{margin:44px 0 12px;font-size:26px;letter-spacing:-.02em}}h3{{margin:0 0 12px;font-size:18px}}
a,.flag{{color:#69e6cb}}.flag{{font-size:14px;font-weight:650;letter-spacing:.13em}}p{{max-width:88ch;color:#ccdaea}}
small,caption{{color:#9ab1c8;font-weight:400}}strong{{color:#f9fbfe}}video{{display:block;width:100%;margin:16px 0;background:#05090e;border-radius:12px}}
nav,.legend{{display:flex;gap:12px 22px;flex-wrap:wrap;margin:20px 0;font-size:15px}}nav a{{padding:10px 14px;border:1px solid #416579;border-radius:7px;text-decoration:none}}
nav a:first-child{{background:#69e6cb;color:#09151f;font-weight:650}}.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:14px}}
article{{background:#101f30;padding:14px;border-radius:10px}}svg{{width:100%;fill:#bfccdb;font-size:13px;font-variant-numeric:tabular-nums}}
.table{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:10px 9px;border-bottom:1px solid #2d4357;white-space:nowrap}}th:first-child{{text-align:left}}thead th{{color:#aabed2;font-size:14px}}code{{color:#fabc65}}
</style>
<main><div class="flag">PRIVATE RESEARCH &nbsp; / &nbsp; DGX SPARK &nbsp; / &nbsp; 56 DAYS</div>
<h1>Glioma evolution in a generated brain</h1>
<p>One real BraTS training annotation was placed in a generated NV-Generate-MR-Brain T1. The host and the starting labels stay fixed. All later states are simulated. The measurements have no patient-specific calibration.</p>
<nav><a href="Weekly.html">Explore weekly in 3D ↗</a><a href="PlacementViewer.html">Open daily viewer</a><a href="Omniverse.zip">Omniverse stage</a><a href="audit/daily.csv">Daily table</a></nav>
<p>For daily playback, use <strong>Open bundle</strong> in the viewer and select <code>daily.gtv</code> in this folder. Choose a layer, drag to orbit and press Play. Compare links M2 and M4 to the same date and location.</p>
<video controls muted playsinline preload="metadata" src="film/private-evolution-M2.mp4"></video>
<p>In M2, viable burden {change} from <strong>{start['viable_ml']:.3f} to {case['viable_ml']:.3f} mL</strong>. Viable burden reached its minimum on day {lowest('viable_ml')}. Necrotic occupancy peaked on day {peak('N_ml')}, and the edema index reached its minimum on day {lowest('E_integral')}. The movie shows all 57 computed dates at a fixed scale for each channel.</p>
<h2>How the four models differed</h2><div class="legend">{legend}</div><div class="charts">{''.join(plots)}</div>
<p>The horizontal axis shows days. Outside gain integrates viable occupancy beyond the original annotation and subtracts its day-zero value. M3 matches the global switching rates in M2. M4 matches the two rates within eight baseline groups before oxygen feedback. Division and mobility parameters are shared.</p>
<div class="table"><table><thead><tr><th>Arm</th><th>Viable</th><th>Outside gain</th><th>Edema</th><th>Necrotic</th><th>≥ 0.20</th><th>≥ 0.30</th></tr></thead><tbody>{table}</tbody></table></div>
<p>Day 56, seed 42. The first row is the common baseline. Values use mL except for the fluid index integral, measured in index·mL. The two thresholds count the volume of voxels at or above the specified viable fraction. The fluid index cannot be read as an MRI edema volume.</p>
<h2>One placement, eight paired draws</h2>
<p>The outside difference was positive in {stats['positive']} draws, negative in {stats['negative']} and tied in {stats['ties']}. Its median was <strong>{stats['median_ml']*1000:+.2f} µL</strong>, with a range of {stats['min_ml']*1000:+.2f} to {stats['max_ml']*1000:+.2f} µL. The direction reversed between thresholds in {stats['reversals']} of eight draws. This describes stochastic variability within this host. It cannot establish an effect across patients.</p>
<details><summary>Each M2 minus M4 difference in µL</summary><div class="table"><table><thead><tr><th>Seed</th><th>Outside gain</th><th>≥ 0.20</th><th>≥ 0.30</th></tr></thead><tbody>{pairs}</tbody></table></div></details>
<h2>Omniverse RTX</h2><video controls muted playsinline preload="metadata" src="placement.mp4"></video>
<p>Extract <code>Omniverse.zip</code> and open <code>Stage/Placement.usda</code>. Use the authored camera and view variants. Each color channel has its own gain. The native verification used headless RTX, and the browser supports free orbit. The 16-bit display textures are separate from the source-precision measurements.</p>
<h2>Verification</h2><p>The worker took {main['wall_seconds']:.1f} seconds for the main run including output. {memory} Separate CPU readback checked all 228 snapshots. Maximum relative defects were {audit['maximum_oxygen_residual']:.2e} for oxygen, {audit['maximum_balance_residual']:.2e} for occupancy and {audit['maximum_external_residual']:.2e} for the exterior balance. The solver enforces no flux across the fixed host surface. Neither anatomy deformation nor treatment is modeled.</p>
<nav><a href="paired.csv">Paired results</a><a href="audit/audit.json">Numerical checks</a><a href="browser/browser.json">Viewer checks</a><a href="summary.json">Run summary</a></nav>
<small>Contains derived research data. Keep this folder in the approved environment.</small></main></html>"""


def summarize(root):
    audit=json.loads((root/'audit/audit.json').read_text())
    if not audit['passed'] or audit['snapshots']!=228 or audit['field_chunks']!=1368:
        raise ValueError('Incomplete primary archive')
    with np.load(root/'initial.npz',allow_pickle=False) as f:
        initial={k:f[k] for k in ('P','I','mask','diffusion','labels')}
    draws=[]
    for seed in SEEDS:
        run=root/('main' if seed==42 else f'draw-{seed}')
        meta=json.loads((run/'run.json').read_text())
        report=json.loads((run/'report.json').read_text())
        rows=timeline(run)
        names=ARMS if seed==42 else ARMS[1:]
        if seed==42:
            primary,main,config=rows,report,meta
            if audit['run_sha256']!=hashlib.sha256((run/'run.json').read_bytes()).hexdigest():
                raise ValueError('Archive identity mismatch')
        if not (report['passed'] and meta['seed']==report['seed']==seed and len(rows)==57 and
                report['completed_days']==meta['days']==56 and tuple(meta['arms'])==names and
                meta['volume_archive']==(seed==42) and all(meta[k]==config[k] for k in
                ('input_sha256','source_sha256','grid_size','origin_xyz','dt_days','contrast','device'))):
            raise ValueError('Incomplete or incompatible draw')
        for r in rows:
            step=r['step']
            if (set(r['arms'])!=set(names) or step['residual_max']>1e-6 or
                step['integrated_balance_max']>1e-6 or sum(step['accepted_dt'])!=int(r['day']>0)):
                raise ValueError('Incomplete step or oxygen failure')
            for arm,x in r['arms'].items():
                if max(x['balance_residual'],x['external_residual'])>1e-5:
                    raise ValueError('Balance error')
                if not r['day']:
                    # The exact input hash is checked above. Four and three CUDA lanes
                    # can sum the same float64 values in slightly different orders.
                    original=primary[0]['arms'][arm]
                    if (x.keys()!=original.keys() or x['ledger'] or any(
                          not math.isclose(x[k],original[k],rel_tol=0,abs_tol=1.e-12)
                          for k in original if k!='ledger')):
                        raise ValueError('Baseline changed')
            for k,field in [('external','external_change_ml'),('020','volume_020_ml'),('030','volume_030_ml')]:
                if abs(r['arms']['M2'][field]-r['arms']['M4'][field]-r['delta_'+k+'_ml'])>1e-10:
                    raise ValueError('Contrast inconsistent with arm values')
        _controls(run,meta,initial,rows)
        record={k:report[k] for k in ('seed','delta_external_ml','delta_020_ml','delta_030_ml',
                   'mean_disruption','max_balance','max_residual','matched_max_error','rejected_substeps',
                   'wall_seconds','peak_cuda_bytes')}
        if any(rows[-1][k]!=record[k] for k in record if k.startswith('delta_')):
            raise ValueError('Final contrast changed')
        record.update(warning_days=len(report['factor_warning_days']),
                      preference_reversals=sum(r['match']['preference_reversals'] for r in rows[1:]))
        draws.append(record)
    stats=statistics(draws)
    stats.update(deterministic_runs=1,stochastic_trajectories=24,full_trajectories=4,
                 final=primary[-1]['arms'],baseline=primary[0]['arms']['M2'],
                 max_balance=max(d['max_balance'] for d in draws),max_oxygen=max(d['max_residual'] for d in draws),
                 warnings=sum(d['warning_days'] for d in draws))
    with (root/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=draws[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(draws)
    (root/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    (root/'index.html').write_text(page(primary,draws,stats,main,audit),encoding='utf-8')
    return stats


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)
    print('Private report saved for the verified placement and eight paired draws.')
