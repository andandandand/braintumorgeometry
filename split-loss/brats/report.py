"""Subject-level paired summaries and private figures for the completed study."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from brats.study import AXES, SCORE_KEYS, STEPS

TOL = 1e-12
METHODS = ("count","moments","aligned","split")
NAMES = ("Soft count","Moments (2, 3)","Aligned area L1","Local split")


def preference(left, right):
    """Fraction strictly higher with half credit for ties, averaged within subject."""
    difference = left-right
    return ((difference>TOL) + .5*(np.abs(difference)<=TOL)).mean(axis=1)


def interval(case_values):
    case_values = np.asarray(case_values)
    if case_values.ndim!=1:
        raise ValueError("one summary per subject required")
    rng = np.random.default_rng(2023)
    boot = rng.choice(case_values,(10000,len(case_values))).mean(1)
    lo,hi = np.quantile(boot,[.025,.975])
    return dict(mean=float(case_values.mean()),low=float(lo),high=float(hi))


def read(out):
    with (out/"scores.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    data = {}
    for r in rows:
        key = (int(r.pop("subject")),int(r.pop("origin")),r.pop("variant"))
        if key in data:
            raise ValueError("duplicate comparison")
        data[key] = {k:float(v) if v else None for k,v in r.items()}
    if len(data)!=960:
        raise ValueError("missing comparison")
    return data


def aggregate(data, out):
    cases = range(1,21)
    def vector(v,k,o=0):
        return np.array([data[i,o,v][k] for i in cases])
    def grid(prefix,k,origins=(0,1),steps=STEPS):
        return np.stack([vector(f"{prefix}_{axis}_{mm}",k,o)
                         for o in origins for axis in AXES for mm in steps],1)
    variants = [v for i,o,v in data if i==1 and o==0]
    fields = ("dice","count","moments","aligned","split","overlap_energy","peak_hit",
              "max_log_count","max_log_moment")+tuple(f"k{i}" for i in range(6))
    summary = []
    for origin in (0,1):
        for v in variants:
            row=dict(origin=origin,variant=v,subjects=20)
            for key in fields:
                a = vector(v,key,origin)
                if None in a:
                    if v!="identity":
                        raise ValueError("unexpected zero energy")
                    continue
                q = np.percentile(a,[25,50,75])
                for suffix,x in zip(("p25","median","p75"),q):
                    row[key+"_"+suffix] = float(x)
            summary.append(row)
    with (out/"summary.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=summary[1].keys())
        writer.writeheader()
        writer.writerows(summary)
    for k in ("change","volume","dice"):
        if not np.array_equal(grid("focal",k),grid("shift",k)):
            raise ValueError("volume or overlap mismatch")
    assert np.array_equal(grid("shift","volume"),np.repeat(vector("identity","volume")[:,None],18,axis=1))
    s = dict(subjects=20,comparisons=len(data),matched_pairs=360,unique_pairs=180,
             bootstrap_replicates=10000,bootstrap_seed=2023,tie_tolerance=TOL)
    s["mirror_sorted_max_mm2"]=float(vector("mirror","sorted_gap").max())
    s["mirror_dice_median"]=float(np.median(vector("mirror","dice")))
    s["mirror_dice_range"]=[float(x) for x in np.percentile(vector("mirror","dice"),[0,100])]
    s["lower_dice_after_reflecting_erosion"]=int((vector("erode_mirror","dice")<vector("erode","dice")).sum())
    s["methods"]={}
    rates={}
    for k in METHODS:
        x=grid("focal",k)
        y=grid("shift",k)
        rates[k]=preference(x,y)
        e = vector("erode",k)
        em = vector("erode_mirror",k)
        center = vector("mirror",k)
        z = vector("erode_mirror",k,1)-vector("erode",k,1)
        dose = [grid("shift",k,steps=[step]) for step in STEPS]
        m=dict(mirror_median=float(np.median(center)),mirror_max=float(center.max()),
               mirror_min=float(center.min()),mirror_offset_median=float(np.median(vector("mirror",k,1))),
               mirror_positive=int((center>TOL).sum()),erosion_median=float(np.median(e)),
               reflected_erosion_median=float(np.median(em)),erosion_reflection_gap_max=float(abs(em-e).max()),
               erosion_reflection_higher=int((em-e>TOL).sum()),
               erosion_reflection_offset_higher=int((z>TOL).sum()),
               erosion_reflection_ties=int((abs(em-e)<=TOL).sum()),
               matched_focal_higher=interval(rates[k]),matched_focal_strict=int((x-y>TOL).sum()),
               matched_ties=int((abs(x-y)<=TOL).sum()),
               dose_increasing=int(((dose[0]<dose[1])&(dose[1]<dose[2])).sum()),
               focal_by_step=[float(preference(grid("focal",k,steps=[step]),grid("shift",k,steps=[step])).mean()) for step in STEPS],
               by_origin=[float(preference(grid("focal",k,[o]),grid("shift",k,[o])).mean()) for o in [0,1]])
        s["methods"][k]=m
    for other in ("count","moments","aligned"):
        s["split_minus_"+other]=interval(rates["split"]-rates[other])
    s["focal_finest_energy_in_changed_boxes"]=interval(grid("focal","overlap_energy").mean(1))
    s["focal_peak_hit"]=int(grid("focal","peak_hit").sum())
    s["focal_mean_changed_box_fraction"]=float(grid("focal","affected_boxes").mean()/32**3)
    s["identity_max"]=float(max(vector("identity",k,o).max() for k in METHODS for o in (0,1)))
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    return s


if __name__=="__main__":
    from brats.figures import cohort, example
    dest=Path(sys.argv[1])
    values=read(dest)
    stats=aggregate(values,dest)
    cohort(stats,dest)
    # Choose the closest subject to the median mirror split loss, with a stable tie break.
    med=stats["methods"]["split"]["mirror_median"]
    idx=min(range(1,21),key=lambda i:(round(abs(values[i,0,"mirror"]["split"]-med),12),i))
    pages = dest/"panels"
    pages.mkdir(exist_ok=True,mode=0o700)
    for i in range(1,21):
        example(values,i,dest,representative=i==idx)
    print(json.dumps(stats,indent=2))
