"""Export exact 1 mm overlap labels from the first saved pair of simulations.

Run inside a private result directory with comparison.npz and checks.json.
The JSON output contains lesion geometry. Keep it as private as the inputs.
Each record [z, y, x, length, label] covers integer voxel centers, including
the first x. Labels 1, 2 and 3 mean local only, regional only and both.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def runs(labels):
    """Run-length encode along X without merging across row boundaries."""
    interior = np.pad(labels, ((0, 0), (0, 0), (1, 1)))
    z, y, x = np.where(np.diff(interior, axis=2) != 0)
    keep = interior[z, y, x + 1] > 0
    lengths = np.diff(x, append=0)[keep]
    return np.column_stack((z[keep], y[keep], x[keep], lengths,
                            interior[z[keep], y[keep], x[keep] + 1])).tolist()


def overlap(local, regional, cutoff):
    if local.ndim != 3 or local.shape != regional.shape:
        raise ValueError("Both inputs must share one ZYX grid")
    if not 0 < cutoff <= 1:
        raise ValueError("Expected a positive normalized cutoff up to 1")
    for field in (local, regional):
        if field.dtype != np.float32 or not np.isfinite(field).all():
            raise ValueError("Expected finite float32 density fields")
    t = np.float32(cutoff)
    labels = (local >= t).astype(np.uint8) + 2 * (regional >= t).astype(np.uint8)
    counts = np.bincount(labels.ravel(), minlength=4)[1:].tolist()
    records = runs(labels)
    restored = np.zeros_like(labels)
    for z, y, x, n, category in records:
        restored[z, y, x:x+n] = category
    if not np.array_equal(restored, labels):
        raise ValueError("Voxel positions did not round-trip")
    return dict(cutoff=cutoff, counts=counts, runs=records)


def sweep_events(local, regional):
    """Emit the first excluded cutoff for each changing model/voxel pair.

    Cutoffs use integer millionths from 200000 to 300000. Within this range
    the .20 union, in ZYX scan order, contains every voxel we can count.
    The second integer is twice the ordinal in that union plus 0 for local
    or 1 for regional. Tied events must be applied together.
    """
    if local.ndim != 3 or local.shape != regional.shape:
        raise ValueError("Both inputs must share one ZYX grid")
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (local, regional)):
        raise ValueError("Expected finite float32 density fields")
    ticks = (np.arange(200000, 300001) / 1e6).astype(np.float32)
    union = (local >= ticks[0]) | (regional >= ticks[0])
    events = []
    for model, field in enumerate((local, regional)):
        values = field[union]
        changed = np.flatnonzero((values >= ticks[0]) & (values < ticks[-1]))
        first_out = np.searchsorted(ticks, values[changed], side='right')
        if not (np.all(ticks[first_out - 1] <= values[changed])
                and np.all(ticks[first_out] > values[changed])):
            raise ValueError("Threshold boundary mismatch")
        events.extend(zip((200000 + first_out).tolist(), (2 * changed + model).tolist()))
    return sorted(events)


def export(directory, sweep=False):
    directory = Path(directory)
    audit = json.loads((directory / 'checks.json').read_text())
    with np.load(directory / 'comparison.npz', allow_pickle=False) as data:
        if float(data['spacing']) != 1 or int(data['days'][-1]) != 56:
            raise ValueError("Expected a day 56 result with 1 mm spacing")
        local = data['hybrid'][-1].copy()
        regional = data['regional'][-1].copy()
        mask = data['mask']
        if mask.dtype != bool or mask.shape != local.shape or local[~mask].any() or regional[~mask].any():
            raise ValueError("Invalid tissue mask or nonzero density outside tissue")
    cuts = []
    for cutoff in (.20, .30):
        result = overlap(local, regional, cutoff)
        a, b, common = result['counts']
        ref, = (c for c in audit['last_day_cutoffs'] if c['cutoff'] == cutoff)
        pair = ref['pairs']['hybrid_minus_regional']
        recorded = (ref['volume_ml']['hybrid'], ref['volume_ml']['regional'],
                    pair['symmetric_difference_ml'])
        if [round(n * 1000) for n in recorded] != [a + common, b + common, a + b]:
            raise ValueError("Mismatch with saved model volumes or symmetric difference")
        cuts.append(result)
    result = dict(shape=list(local.shape), day=56, spacing=1, cuts=cuts)
    if sweep:
        result['events'] = sweep_events(local, regional)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default=Path.cwd(), type=Path)
    parser.add_argument('--sweep', action='store_true',
                        help='Include all voxel changes between 0.20 and 0.30')
    args = parser.parse_args()
    json.dump(export(args.directory, args.sweep), sys.stdout,
              separators=(',', ':'), allow_nan=False)
