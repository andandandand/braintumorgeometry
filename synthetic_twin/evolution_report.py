"""Summarize paired sensitivity and convergence without treating a date as a replicate."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, mean

from .evolution import timeline
from .evolution_audit import compare_levels,ARMS


def direction(a,b):
    if not a or not b:
        return 'tie'
    if a*b>0:
        return 'same sign'
    return 'positive-to-negative' if a>0 else 'negative-to-positive'


def load(path):
    rows=timeline(path)
    config=json.loads((path/'run.json').read_text())
    report=json.loads((path/'report.json').read_text())
    if not report['passed'] or len(rows)!=57 or config['days']!=56 or report['completed_days']!=56:
        raise ValueError(f'Incomplete study {path.name}')
    for row in rows:
        a=row['arms']
        if set(a)!=set(ARMS):
            raise ValueError('Missing arm')
        for arm in a.values():
            if max(arm['balance_residual'],arm['external_residual'])>1e-5:
                raise ValueError('Balance check failed')
        if row['step']['residual_max']>1e-6:
            raise ValueError('Oxygen check failed')
        for cut in ('020','030'):
            value=(a['M2']['count_'+cut]-a['M4']['count_'+cut])*config['spacing_mm']**3/1000
            if abs(value-row['delta_'+cut+'_ml'])>1e-12:
                raise ValueError('Threshold contrast does not match counts')
    return rows,config,report


def experiments():
    """Name, spacing in mm, coupling interval in days, random seed, optional mechanism."""
    yield 'coupled',1,.25,42,''
    yield 'prescribed-base',1,.25,42,'fixed'
    for mode in ('','fixed'):
        for h,dt,kind in [(2,.25,'coarse-space'),(.5,.25,'space'),(1,.5,'coarse-time'),
                          (1,.125,'refine-time'),(.5,.125,'joint')]:
            name='fixed-'+kind if mode else {'space':'refine-space','joint':'joint-fine'}.get(kind,kind)
            yield name,h,dt,42,mode
    for name,switch in [('neighbors-off','--no-neighbors'),('direct-off','--no-direct-oxygen'),
                        ('patch-off','--no-patch-oxygen'),('zero-contrast','--contrast 0')]:
        yield name,1,.25,42,switch
    for seed in range(43,50):
        yield 'draw-'+str(seed),1,.25,seed,''


def summarize(root,destination):
    destination.mkdir(exist_ok=True,parents=True)
    records={}
    base,original,_=load(root/'coupled')
    for name,h,dt,seed,mode in experiments():
        rows,cfg,report=load(root/name)
        if (cfg['dt_days']!=dt or cfg['spacing_mm']!=h or cfg['seed']!=seed
                or cfg['source_sha256']!=original['source_sha256'] or cfg['device']!=original['device']
                or cfg['mode']!=('prescribed' if mode=='fixed' else 'coupled')
                or cfg['neighbors']!=(mode!='--no-neighbors') or cfg['patch_oxygen']!=(mode!='--no-patch-oxygen')
                or cfg['gamma']!=(0 if mode=='--no-direct-oxygen' else .5)
                or cfg['contrast']!=(0 if mode=='--contrast 0' else .5)):
            raise ValueError('Unexpected settings for '+name)
        if name=='prescribed-base' and any(r['arms']!=b['arms'] for r,b in zip(rows,base)):
            raise ValueError('Prescribed replay differs from saved trajectory')
        final=rows[-1]
        a=final['arms']
        record=dict(name=name,seed=seed,spacing_mm=h,dt_days=dt,mode=cfg['mode'],
            **{arm+'_external_change_ml':a[arm]['external_change_ml'] for arm in ARMS},
            **{key:final[key] for key in ('delta_external_ml','delta_020_ml','delta_030_ml')},
            threshold_direction=direction(final['delta_020_ml'],final['delta_030_ml']),
            warning_days=len(report['factor_warning_days']),
            switch_fraction=mean(r['match']['switch_fraction'] for r in rows[1:]),
            **{key:report[key] for key in ('mean_disruption','max_balance','max_residual','matched_max_error',
                'accepted_substeps','rejected_substeps','wall_seconds','peak_cuda_bytes')})
        records[name]=record
    with (destination/'comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records['coupled'].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records.values())
    def x(name):
        return records[name]['delta_external_ml']
    checks={}
    for earlier,later in [('coupled','refine-space'),('coupled','refine-time'),
                          ('refine-space','joint-fine'),('refine-time','joint-fine'),
                          ('prescribed-base','fixed-space'),('prescribed-base','fixed-refine-time'),
                          ('fixed-space','fixed-joint'),('fixed-refine-time','fixed-joint')]:
        checks[earlier+' vs '+later]=compare_levels(x(earlier),x(later))
    draws=[records['coupled']]+[records['draw-'+str(j)] for j in range(43,50)]
    paired=[r['delta_external_ml'] for r in draws]
    days=base[1:]
    result=dict(expected_runs=len(list(experiments())),completed_runs=len(records),
        seeds=[r['seed'] for r in draws],positive_external_count=sum(v>0 for v in paired),
        mean_ml=mean(paired),median_ml=median(paired),range_ml=[min(paired),max(paired)],
        positive_to_negative_count=sum(r['threshold_direction']=='positive-to-negative' for r in draws),
        negative_to_positive_count=sum(r['threshold_direction']=='negative-to-positive' for r in draws),
        refinement=checks,base_replay_all_arm_metrics_identical=True,
        neighbors_effect_ml=x('coupled')-x('neighbors-off'),
        base_switch_fraction=records['coupled']['switch_fraction'],
        no_neighbors_switch_fraction=records['neighbors-off']['switch_fraction'],
        reversal_crossings_days=[r['day'] for a,r in zip(days,days[1:])
                                 if a['delta_external_ml']*r['delta_external_ml']<0],
        mean_oxygen_iterations=mean(r['step']['oxygen_iterations']/len(r['step']['accepted_dt']) for r in days),
        day0_seconds=base[0]['wall_seconds'],
        median_daily_compute_seconds=median(r['compute_seconds'] for r in days),
        mean_day_io_seconds=mean(r['io_seconds'] for r in days),
        preference_reversal_voxel_days=sum(r['match']['preference_reversals'] for r in days),
        total_voxel_days=56*64**3,all_arms_max_error=max(r['max_balance'] for r in records.values()),
        all_runs_max_oxygen_residual=max(r['max_residual'] for r in records.values()))
    (destination/'sensitivity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(summarize(args.root,args.out),indent=2))
