"""Generate paired 1 mm advection trajectories for the PhysicsNeMo pilot."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from simulate import evolve, initial_field


N_TRAIN = 24
DIFFUSIVITIES = (0.0, 0.35)


def designs():
    """Reserve the original shape and three more geometries for evaluation."""
    rng = np.random.default_rng(2027)
    rows = rng.uniform([5.5, 7.5, 9, 0.14, 0.15], [8.5, 10.5, 13, 0.30, 0.35], (28, 5))
    rows[N_TRAIN] = (7, 9, 11, 0.22, 0.25)
    return rows


def samples(design, d, h=1.0):
    a, b = design[-2:]
    initial = initial_field(h, design[:3])
    fields = evolve(initial, h=h, a=a, b=b, diffusivity=d, steps=24)
    x = np.empty((3, 5, *initial.shape), dtype=np.float32)
    x[:, 0] = initial
    x[:, 1:4] = np.array([a/0.3, b/0.35, d/0.35])[:, None, None, None]
    x[:, 4] = (np.arange(1, 4)/3)[:, None, None, None]
    return x, fields[1:, None].astype(np.float32)


def _case(task):
    return samples(*task)


def generate(path):
    cases = designs()
    tasks = [(row, d) for row in cases for d in DIFFUSIVITIES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(_case, tasks))
    x, y = (np.concatenate(group) for group in zip(*pairs))
    np.savez(path, x=x, y=y, designs=cases, split=N_TRAIN * len(DIFFUSIVITIES) * 3)
    print("Saved", len(tasks), "trajectories,", x.shape, y.shape, flush=True)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
