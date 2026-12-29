"""Solve each complete, prepared crossing. Keep a single CUDA context for the batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .growth import CUTOFF, metrics, simulate


def compute(folder, sparse=True):
    with np.load(folder/"case.npz",allow_pickle=False) as f:
        case = {k:f[k] for k in f.files}
    opts = dict(device="cuda", seed=42, ensemble=8, rho=.025, contrast=.5, patch_mm=4.,
                shuffle_seed=1042, regional=True, time_refinement=1)
    data = simulate(case["c0"],case["diffusion"],case["mask"],case["spacing"],
                    tissue_only=sparse, **opts)
    result = dict(**opts, cutoff=CUTOFF,spacing_mm=float(case["spacing"]),
                  frames=metrics(data,case["mask"],case["spacing"]))
    return {**case, **data}, result


def compare(folder, arrays, report):
    with np.load(folder/"comparison.npz",allow_pickle=False) as ref:
        if set(ref.files) != arrays.keys():
            raise ValueError("Different simulation arrays")
        for key in ref.files:
            a = ref[key]
            if a.dtype != arrays[key].dtype or not np.array_equal(a, arrays[key]):
                raise ValueError(f"Replay differs in {key}, max absolute difference "
                                 f"{np.max(np.abs(a.astype('f8')-arrays[key]))}")
    if json.loads((folder/"comparison.json").read_text()) != report:
        raise ValueError("Replay summary differs")


def write(folder, arrays, report):
    with NamedTemporaryFile(dir=folder,delete=False) as stream:
        with ZipFile(stream,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for name,a in arrays.items():
                with archive.open(name+".npy","w",force_zip64=True) as f:
                    np.lib.format.write_array(f,np.asarray(a),allow_pickle=False)
    Path(stream.name).replace(folder/"comparison.npz")
    with NamedTemporaryFile('w',dir=folder,delete=False) as sidecar:
        json.dump(report,sidecar,allow_nan=False,indent=2)
    Path(sidecar.name).replace(folder/"comparison.json")
    print(folder.parent.name,folder.name,"committed",flush=True)


def run(root, replay, full_grid):
    cells = [root/f"B{i:02d}"/f"C{j:02d}" for i in range(1,11) for j in range(1,11)]
    if not all((p/"case.npz").is_file() for p in cells):
        raise ValueError("Missing one or more of the 100 prepared inputs")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for i,p in enumerate(cells):
            if i>=replay and (p/"comparison.json").exists():
                if not (p/"comparison.npz").is_file():
                    raise ValueError("Missing comparison archive")
                continue
            if len(pending)>=2:
                pending.pop(0).result()
            if i < replay and not (p/"comparison.json").exists():
                # Create a full-grid reference before checking the optimized path.
                arrays, reference = compute(p, sparse=False)
                write(p, arrays, reference)
                del arrays, reference
            t0=time.monotonic()
            data,report = compute(p,sparse=not full_grid)
            print(p.parent.name,p.name,"solved",round(time.monotonic()-t0,2),"seconds",flush=True)
            if i<replay:
                compare(p,data,report)
                print("Verified exact replay",p.parent.name,p.name,flush=True)
            else:
                pending.append(pool.submit(write,p,data,report))
            del data
        for future in pending:
            future.result()
    print("All 100 crossings complete",flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--replay",type=int,default=0,choices=range(101),
                        help="Check first N cells against existing outputs or fresh dense references")
    parser.add_argument("--full-grid",action="store_true")
    args=parser.parse_args()
    run(args.root,args.replay,args.full_grid)
