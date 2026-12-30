"""Matched 1 mm 3D U-Net arms on the 20 BraTS development scans."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi
import torch

from cv.data import folds
from cv.geometry import auxiliary
from cv.model import infer
from cv.train import Stream, checkpoint, new_model, rate, STEPS, WARM, CAL, RAMP
from miccai.data import Cohort

ROOT = Path("/out")
ARMS = ("base", "global", "split")
LEVELS = 5


def distance_map(y):
    """Signed center-to-center distance on the full 1 mm label, clipped at 20 mm."""
    out = np.ones(y.shape, dtype=np.float32)
    if not y.any():
        return out
    # Beyond the margin every voxel saturates at +1.
    roi = tuple(slice(max(0, s.start-21), min(n, s.stop+21))
                for s, n in zip(ndi.find_objects(y, max_label=1)[0], y.shape))
    inside = y[roi]
    d = ndi.distance_transform_edt(~inside) - ndi.distance_transform_edt(inside)
    out[roi] = np.clip(d/20., -1., 1.)
    return out


class BatchStream:
    """Apply one crop and transform to MRI, signed distances and binary labels."""
    def __init__(self, cases, train):
        packed = {}
        for i in train:
            x, y, d = cases[i]
            packed[i] = (torch.cat((d[None].to(x.dtype), x), 0), y)
        self.stream = Stream(packed, train)

    def batch(self, seed):
        packed, y = self.stream.batch(seed)
        # Distance stays out of the network. The last sampling channel is FLAIR.
        return packed[:,1:].contiguous(memory_format=torch.channels_last_3d), y, packed[:,:1]


def base_terms(p, y, d):
    dims = (-3,-2,-1)
    dice = 1 - ((2*(p*y).sum(dims)+1e-5)/((p+y).sum(dims)+1e-5)).mean()
    boundary = (((p-y)*d).mean(dims)*(y.amax(dims)>0)).mean()
    return dice, boundary


def objective(z, y, d, arm, weight, levels=LEVELS):
    p = z.sigmoid()
    dice, boundary = base_terms(p, y, d)
    geom = (z.new_zeros(()) if arm=="base" else
            auxiliary(p, y, arm, spacing=1., levels=levels))
    return dice + boundary + weight*geom, geom


def read_cases():
    cohort = Cohort("/input", cache_size=1)
    cases = {}
    def load(i):
        scan = cohort.get(i)
        y = scan.label[0].bool()
        return (scan.image.clamp_(-5,5).half(), y,
                torch.from_numpy(distance_map(y.numpy())).half())
    with ThreadPoolExecutor(4) as pool:
        for i, record in enumerate(pool.map(load, range(len(cohort)))):
            cases[i] = tuple(v.cuda() for v in record)
            np.save(ROOT/f"target_{i:02d}.npy",record[1].numpy())
    return cases, cohort.manifest_sha256


def calibrate(net, stream, seed):
    norms = []
    net.eval()
    for i in range(CAL):
        x,y,d = stream.batch(seed*10000 + 5000+i)
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            z = net(x).float()
        z.requires_grad_()
        row = []
        for arm in ARMS:
            loss = (objective(z,y,d,"base",0)[0] if arm=="base" else
                    auxiliary(z.sigmoid(),y,arm,spacing=1.,levels=LEVELS))
            row.append(torch.autograd.grad(loss,z)[0].norm())
        norms.append(torch.stack(row))
    values = torch.stack(norms).cpu().numpy()
    med = np.median(values,axis=0)
    if not np.isfinite(values).all() or not (med>0).all():
        raise ValueError("Invalid training-only gradient calibration")
    weights = {a:float(.1*med[0]/v) if j else 0. for j,(a,v) in enumerate(zip(ARMS,med))}
    return weights, dict(zip(ARMS,map(float,med)))


def fit(net,opt,stream,seed,arm,weight,first,last,loss_fn=objective):
    net.train()
    history = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(first,last+1):
        x,y,d = stream.batch(seed*10000+step)
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z = net(x).float()
        lam = weight * min(1.,max(0.,(step-WARM)/RAMP))
        loss, geom = loss_fn(z,y,d,arm,lam)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        history.append(torch.stack((loss.detach(),geom.detach(),grad,
                                   (y.amax((2,3,4))==0).float().mean())))
    h = torch.stack(history).cpu().numpy()
    if not np.isfinite(h).all():
        raise FloatingPointError("Nonfinite optimization metric")
    return h, time.monotonic()-start


def predict(net, image):
    net.eval()
    p = infer(net,image)
    if not torch.isfinite(p).all():
        raise FloatingPointError("Nonfinite inference")
    return (p>=.5).cpu().numpy()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def main(*, arms=ARMS, calibrator=calibrate, loss_fn=objective, extra_sources=(),
         loss_factory=None, extra_config=None):
    """Run matched comparisons, sharing the Dice + boundary warm-up."""
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if (ROOT/"config.json").exists():
        raise FileExistsError("Use a fresh private output directory")
    print("Validating and caching native development volumes",flush=True)
    cases, manifest = read_cases()
    files = [Path(p) for p in ("split_loss.py","boundary/train.py","cv/train.py","cv/data.py",
                               "cv/model.py","cv/geometry.py","miccai/data.py",*extra_sources)]
    save_json(ROOT/"config.json",dict(arms=arms,folds=folds(),steps=STEPS,warm=WARM,
              ramp=RAMP,calibration_batches=CAL,gradient_ratio=.1,spacing_mm=1,patch=64,
              levels=LEVELS,threshold=.5,seed_start=17,manifest_hash=manifest,
              gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),cuda=torch.version.cuda,
              source={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
              **(extra_config or {})))
    print("Verified 100 source files. Starting 5 folds on",torch.cuda.get_device_name(),flush=True)
    for fold,(train,hold) in enumerate(folds(),1):
        seed=16+fold
        stream=BatchStream(cases,train)
        net,opt=new_model(seed)
        common, warm_s = fit(net,opt,stream,seed,"base",0.,1,WARM)
        shared=ROOT/f"warm_{fold}.pt"
        checkpoint(shared,net,opt,WARM)
        weights,med=calibrator(net,stream,seed)
        fold_loss = loss_fn if loss_factory is None else loss_factory(med)
        print(f"Fold {fold} calibrated weights {weights}", flush=True)
        for arm in arms:
            out=ROOT/f"f{fold}_{arm}"
            out.mkdir()
            net,opt=new_model(seed)
            s=torch.load(shared,map_location="cuda",weights_only=True)
            net.load_state_dict(s["model"])
            opt.load_state_dict(s["optimizer"])
            del s
            torch.cuda.reset_peak_memory_stats()
            trace, elapsed=fit(net,opt,stream,seed,arm,weights[arm],WARM+1,STEPS,fold_loss)
            peak=torch.cuda.max_memory_allocated()/2**20
            checkpoint(out/"final.pt",net,opt,STEPS)
            np.save(out/"history.npy",np.vstack((common,trace)))
            then=time.monotonic()
            for i in hold:
                pred=predict(net,cases[i][0])
                np.savez_compressed(out/f"pred_{i:02d}.npz",mask=pred)
            save_json(out/"fit.json",dict(fold=fold,seed=seed,arm=arm,weight=weights[arm],
                      median_norms=med,warmup_s=warm_s,train_s=elapsed,peak_mib=peak,
                      infer_s=time.monotonic()-then,held_out=hold,train=train))
            print(f"Fold {fold}/5 {arm} done | {elapsed:.1f}s train | "
                  f"{time.monotonic()-then:.1f}s inference | 4 native predictions",flush=True)
        del stream
    print(f"Complete: {len(folds())*len(arms)} fits, {len(cases)*len(arms)} predictions",flush=True)


if __name__=="__main__":
    main()
