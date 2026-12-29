"""Audit each completed cell, then export both cutoff stages independently of CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time


def process(cell):
    deadline = time.monotonic()+3*3600
    while not (cell/"comparison.json").is_file():
        if time.monotonic() > deadline:
            raise TimeoutError("Missing complete simulation")
        time.sleep(2)
    here = Path(__file__).parent
    if not (cell/"checks.json").is_file() or (cell/"checks.json").stat().st_mtime_ns < (cell/"comparison.json").stat().st_mtime_ns:
        subprocess.run([sys.executable,here/"check_cohort_case.py",cell/"case.npz",
                        cell/"comparison.npz",cell/"checks.json"],check=True)
    ready = cell/"stage.ready"
    if not ready.exists() or ready.stat().st_mtime_ns < (cell/"comparison.json").stat().st_mtime_ns:
        subprocess.run([sys.executable,here/"anatomy_scene.py","export",
                        cell.parent.parent,cell.parent.name,cell.name],check=True)
        ready.touch(mode=0o600)
    print(cell.parent.name,cell.name,"checked and exported",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    os.environ["PXR_WORK_THREAD_LIMIT"]="4"
    cells = [args.root/f"B{i:02d}"/f"C{j:02d}" for i in range(1,11) for j in range(1,11)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(process,cells):
            pass
    here=Path(__file__).parent
    subprocess.run([sys.executable,here/"anatomy_stats.py",args.root],check=True)
    subprocess.run([sys.executable,here/"anatomy_scene.py","master",args.root],check=True)
    print("All pairings audited and composed",flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
