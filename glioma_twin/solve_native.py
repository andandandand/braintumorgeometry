"""Run the original four arms and independently check each native case on Spark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from .anatomy_stats import LESIONS
from .check_cohort_case import main as audit


def run(root, replay):
    folders = [root/name for name in LESIONS]
    if not all((p/'case.npz').is_file() and (p/'case.qc.json').is_file() for p in folders):
        raise ValueError("Native cohort is incomplete")
    for p in folders:
        qc = json.loads((p/'case.qc.json').read_text())
        if qc['case'] != p.name or qc['coverage'] != 1 or qc['position'] != 'native':
            raise ValueError("Native pairing mismatch")
        if any((p/f).exists() for f in ('comparison.json', 'comparison.npz', 'checks.json')):
            raise ValueError("Refusing to overwrite an existing comparison")

    from .solve_anatomy import compute, write, compare

    def save_and_check(p, data, report):
        write(p, data, report)
        audit([str(p/name) for name in ('case.npz', 'comparison.npz', 'checks.json')])
        print(p.name, "independent audit passed", flush=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for i, folder in enumerate(folders):
            start = time.monotonic()
            arrays, summary = compute(folder)
            print(folder.name, "CUDA solved", round(time.monotonic()-start, 1), "s", flush=True)
            if pending is not None:
                pending.result()
            pending = pool.submit(save_and_check, folder, arrays, summary)
            del arrays
            if i == 0 and replay:
                dense, report = compute(folder, sparse=False)
                pending.result()
                compare(folder, dense, report)
                del dense
                print("Exact full-grid replay passed", flush=True)
        pending.result()
    print("All ten cases verified", flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    run(args.root, args.replay)
