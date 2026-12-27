"""Patient-paired native-grid scoring, without any checkpoint selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from cv.data import folds
from cv.metrics import evaluate
from cv.morphology import describe
from cv.report import _describe
from boundary.roughness import roughness, roughness_error

ARMS = ("base","global","split")
ROOT = Path("/out")
METRICS = ("rough_error","rough_bias","roughness","ref_roughness",
           "error_2mm","error_4mm","surface_factor_error","local_error",
           "dice","surface_dice_2mm","hd95_mm","assd_mm","volume_error_pct",
           "detached_fp_ml","pred_count","empty")


def paired_metrics(pred, target, ref=None):
    """Measure disagreement at each physical scale before averaging."""
    s = evaluate(pred,target)
    p = roughness(pred)
    g = roughness(target) if ref is None else ref
    geom = describe(pred,target)
    def delta(k):
        return None if s["empty"] else p[k]-g[k]
    def error(k):
        return None if s["empty"] else abs(delta(k))
    return dict(**s,**p,ref_roughness=g["roughness"],ref_2mm=g["roughness_2mm"],
                ref_4mm=g["roughness_4mm"],rough_error=roughness_error(p,g),
                rough_bias=delta("roughness"),error_2mm=error("roughness_2mm"),
                error_4mm=error("roughness_4mm"),surface_factor_error=error("surface_factor_1mm"),
                local_error=.5*(geom["ball4"]+geom["ball8"]),
                detached_fp_ml=geom["detached_fp_ml"],pred_count=geom["pred_count"])


def summarize(rows):
    by_key={(r["fold"],r["arm"],r["index"]):r for r in rows}
    keys={(k,a,i) for k,(_,hold) in enumerate(folds(),1) for i in hold for a in ARMS}
    if set(by_key)!=keys or len(rows)!=len(keys):
        raise ValueError("Expected each of 20 patients once per arm, in the assigned fold")
    out={"n":20,"folds":5,"bootstrap":{"replicates":10000,"seed":2027},"arms":{},
         "empty":{}}
    scores={}
    for arm in ARMS:
        a=np.array([[[by_key[k,arm,i][m] for m in METRICS] for i in hold]
                    for k,(_,hold) in enumerate(folds(),1)],dtype=float)
        scores[arm]=a
        out["empty"][arm]=int(a[:,:,-1].sum())
        out["arms"][arm]={m:_describe(a[...,j]) for j,m in enumerate(METRICS)}
    for first,second in [("global","base"),("split","base"),("split","global")]:
        d=scores[first]-scores[second]
        comparison={}
        for j,m in enumerate(METRICS):
            direction=1 if m in ("dice","surface_dice_2mm") else -1
            if m in ("roughness","ref_roughness","rough_bias","pred_count"):
                direction=None
            comparison[m]=_describe(d[...,j],direction)
        out[f"{first}_minus_{second}"]=comparison
    return out


def read_mask(root,fold,arm,i):
    with np.load(root/f"f{fold}_{arm}"/f"pred_{i:02d}.npz") as f:
        return f["mask"]


def run(root, follow=False):
    rows=[]
    deadline=time.monotonic()+3600
    for fold, (train,hold) in enumerate(folds(),1):
        for arm in ARMS:
            dest=root/f"f{fold}_{arm}"
            while follow and not (dest/"fit.json").exists() and time.monotonic()<deadline:
                time.sleep(3)
            fit=json.loads((dest/"fit.json").read_text())
            if (fit["train"],fit["held_out"],fit["fold"],fit["arm"])!=(train,hold,fold,arm):
                raise ValueError("Unexpected holdout or training assignments")
            def score(i):
                g=np.load(root/f"target_{i:02d}.npy")
                p=read_mask(root,fold,arm,i)
                return dict(index=i,arm=arm,fold=fold,**paired_metrics(p,g))
            with ThreadPoolExecutor(4) as pool:
                part=list(pool.map(score,hold))
            (dest/"scores.json").write_text(json.dumps(part,indent=2,allow_nan=False))
            rows.extend(part)
            print("Scored",len(rows),"of 60 held-out masks",flush=True)
    stats=summarize(rows)
    (root/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    (root/"paired.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("Empty predictions",stats["empty"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--follow",action="store_true",help="Wait for each completed fit")
    run(ROOT,cli.parse_args().follow)
