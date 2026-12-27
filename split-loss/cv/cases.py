"""Post-hoc diagnostics on three sets of private, native-grid out-of-fold masks."""
from itertools import permutations
import base64
import json

import numpy as np
from scipy import ndimage as ndi
import torch

from cv.data import ROOT, CACHE, folds
from cv.metrics import evaluate, _surface
from cv.morphology import describe
from split_loss import box_pyramid, split_maps, surface_area

ARMS = ("base", "aligned", "split")
FACTORS = ("attached_fp_ml", "detached_fp_ml", "fn_ml")
OUT = ROOT / "cases"
PAD = (48, 8, 8)


def classify(a, b):
    if a*b == 0:
        return "Tie"
    return "Higher than both" if min(a, b) > 0 else "Lower than both" if max(a, b) < 0 else "Mixed"


def decompose(unified, other):
    """Shapley decomposition of the exact change in Dice, in percentage points."""
    v = unified["ref_ml"]
    def score(row):
        return 200 * (v-row["fn_ml"]) / (2*v-row["fn_ml"]+row["attached_fp_ml"]+row["detached_fp_ml"])
    phi = dict.fromkeys(FACTORS, 0.)
    for order in permutations(FACTORS):
        row = dict(other)
        for k in order:
            before = score(row)
            row[k] = unified[k]
            phi[k] += (score(row)-before)/6
    if not np.isclose(sum(phi.values()), 100*(unified["dice"]-other["dice"]), atol=1e-8):
        raise ValueError("Inconsistent Dice or component counts")
    return phi


def remove_islands(p, g):
    labels, n = ndi.label(p, np.ones((3,)*3, bool))
    keep = np.zeros(n+1, bool)
    keep[labels[g]] = True
    keep[0] = False
    return keep[labels]


def landmarks(g, preds):
    """Choose z from all methods together, without optimizing any arm's Dice."""
    area = lambda m: m.sum(axis=(1, 2))
    changes = np.logical_or.reduce(preds) ^ np.logical_and.reduce(preds)
    # A true 3D distance > 5 mm. Only compute distances for occupied voxels.
    from scipy.spatial import cKDTree
    fp = np.argwhere(np.logical_or.reduce(preds) & ~g)
    dist = cKDTree(np.argwhere(_surface(g)[0])).query(fp)[0]
    far = np.bincount(fp[dist > 5, 0], minlength=len(g))
    return dict(core=int(area(g).argmax()), change=int(area(changes).argmax()),
                remote=int(far.argmax()) if far.any() else int(area(changes).argmax()))


@torch.no_grad()
def compare_maps(g, preds, side=256, device="cuda", offset=(0, 0, 0)):
    """One common origin. Omit the 256-to-128 transition and retain 128→64 to 8→4."""
    levels = int(np.log2(side//4))
    before = np.array(PAD if side == 256 else (0, 0, 0)) + offset
    pads = list(zip(before, side-np.array(g.shape)-before))
    def pyramid(field):
        t = torch.as_tensor(np.pad(field, pads), device=device)[None, None]
        return box_pyramid(surface_area(t), levels)
    ref = pyramid(g)
    energies, fine = [], []
    for p in preds:
        maps = split_maps(pyramid(p), ref)[1:]
        energies.append([float(m.sum()) for m in maps])
        fine.append(maps[-1][0, 0].cpu().numpy())
    return np.array(energies), np.stack(fine)


def distances(p, g):
    from scipy.spatial import cKDTree
    pt, gt = [np.argwhere(_surface(a)[0]) for a in (p, g)]
    return dict(pred95=float(np.percentile(cKDTree(gt).query(pt)[0], 95)),
                ref95=float(np.percentile(cKDTree(pt).query(gt)[0], 95)))


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8)).decode("ascii")


def panels(g, preds, grid):
    """Only derived 2D sections leave the compute directory. Use identical coordinates."""
    zpos = landmarks(g, preds)
    fields = [g]+preds
    # Positive depth projection shows location only, not voxel overlap.
    packed = sum(np.any(x, axis=0).astype(np.uint8) << j for j, x in enumerate(fields))
    ys, xs = np.nonzero(packed)
    y0, x0 = max(0, int(ys.min())-9), max(0, int(xs.min())-9)
    y1, x1 = min(240, int(ys.max())+10), min(240, int(xs.max())+10)
    box = np.s_[y0:y1, x0:x1]
    inds = ((np.arange(g.shape[0])+PAD[0])//8)
    # Largest between-method difference in local 8 mm parent contributions.
    spread = np.ptp(grid, axis=0).sum((1, 2))
    hot = int(np.unique(inds)[np.argmax(spread[np.unique(inds)])])
    choices = np.where(inds == hot)[0]
    mass = sum(a[choices].sum((1, 2)) for a in fields)
    zpos["split"] = int(choices[np.argmax(mass)])
    scale = max(float(grid.max()), 1e-12)
    planes = {}
    for z in sorted({i for center in zpos.values()
                     for i in range(max(0, center-3), min(len(g), center+4))}):
        bits = sum(a[z][box].astype(np.uint8) << j for j, a in enumerate(fields))
        planes[z] = b64(bits)
    maps = {int(s): [b64(np.rint(255*np.sqrt(m/scale))) for m in grid[:, s]]
            for s in np.unique(inds[list(planes)])}
    return dict(bounds=[y0, x0, y1, x1], z=zpos, planes=planes, heat=maps,
                projection=b64(packed[box]), heat_peak=scale)


def analyze(fold, i, saved):
    g = np.load(CACHE/f"{i:02d}_native.npy")
    preds = []
    for arm in ARMS:
        with np.load(ROOT/f"f{fold}_{arm}"/f"pred_{i:02d}.npz") as f:
            preds.append(f["mask"])
    levels, grid = compare_maps(g, preds)
    shifted = [compare_maps(g, preds, offset=o)[0] for o in [(2, -3, 5), (-3, 4, -2)]]
    scores = {}
    for j, (arm, p) in enumerate(zip(ARMS, preds)):
        data = evaluate(p, g)
        if dict(index=i, **data) != saved[arm][i]:
            raise ValueError("Mismatch with verified pilot")
        box = ndi.find_objects(p | g, max_label=1)[0]
        a, b = p[box], g[box]
        data.update(describe(a, b), **distances(a, b))
        if not np.isclose(max(data["pred95"], data["ref95"]), data["hd95_mm"]):
            raise ValueError("Directional HD95 mismatch")
        keep = remove_islands(a, b)
        cleaned = evaluate(keep, b)
        if not np.isclose((a.sum()-keep.sum())/1000, data["detached_fp_ml"]):
            raise ValueError("Detached volume mismatch")
        data.update(clean_dice=cleaned["dice"], clean_hd=cleaned["hd95_mm"],
                    ball=(data["ball4"]+data["ball8"])/2, levels=levels[j].tolist(),
                    split_energy=float(levels[j].mean()),
                    shifted=[float(score[j].mean()) for score in shifted])
        scores[arm] = data
    u = scores["split"]
    delta = {arm: u["dice"]-scores[arm]["dice"] for arm in ARMS[:2]}
    contributions = {a: decompose(u, scores[a]) for a in ARMS[:2]}
    return dict(case=f"C{i+1:02d}", fold=fold, group=classify(*delta.values()),
                scores=scores, delta=delta, phi=contributions, images=panels(g, preds, grid))


def cohort(rows):
    if len(rows) != 20 or len({r["case"] for r in rows}) != 20:
        raise ValueError("Expected 20 complete paired cases")
    names = ("Higher than both", "Lower than both", "Mixed", "Tie")
    out = dict(groups={k: sum(r["group"] == k for r in rows) for k in names},
               cases=len(rows), means={}, contrasts={})
    def wins(metric, sign):
        return {r["case"] for r in rows
                if all(sign*(r["scores"]["split"][metric]-r["scores"][a][metric]) > 1e-12
                       for a in ARMS[:2])}
    dice = wins("dice", 1)
    surface = wins("surface_dice_2mm", 1)
    shape = wins("ball", -1)
    energy = wins("split_energy", -1)
    stable = {r["case"] for r in rows if r["case"] in energy and
              all(all(x < y for x, y in zip(r["scores"]["split"]["shifted"],
                                            r["scores"][a]["shifted"])) for a in ARMS[:2])}
    out["joint_wins"] = dict(dice=len(dice), surface_dice=len(surface), local_shape=len(shape),
                             dice_and_shape=len(dice & shape), split_energy=len(energy),
                             split_all_origins=len(stable), surface_and_stable_split=len(surface & stable),
                             dice_and_surface_and_shape=len(dice & surface & shape))
    keys = ("dice", "surface_dice_2mm", "hd95_mm", "clean_hd", "clean_dice", "fp_ml",
            "fn_ml", "attached_fp_ml", "detached_fp_ml", "far_fp_ml", "deep_fn_ml",
            "missed_component_ml", "ball4", "ball8", "ball", "split_energy")
    for a in ARMS:
        out["means"][a] = {k: float(np.mean([r["scores"][a][k] for r in rows])) for k in keys}
    for a in ARMS[:2]:
        stats = {}
        for k in keys:
            d = np.array([r["scores"]["split"][k]-r["scores"][a][k] for r in rows])
            sign = 1 if k in ("dice", "clean_dice", "surface_dice_2mm") else -1
            stats[k] = dict(mean=float(d.mean()), better=int((sign*d > 1e-12).sum()),
                            tied=int((np.abs(d) <= 1e-12).sum()))
        stats["consistent_energy_wins"] = sum(
            all(x < y for x, y in zip([r["scores"]["split"]["split_energy"]]+r["scores"]["split"]["shifted"],
                                      [r["scores"][a]["split_energy"]]+r["scores"][a]["shifted"]))
            for r in rows)
        stats["mean_dice_contributions_pp"] = {k: float(np.mean([r["phi"][a][k] for r in rows]))
                                               for k in FACTORS}
        deltas = np.array([r["delta"][a] for r in rows])
        omitted = (deltas.sum()-deltas)/(len(rows)-1)
        stats["leave_one_out_dice_min"] = float(omitted.min())
        stats["leave_one_out_dice_max"] = float(omitted.max())
        out["contrasts"][a] = stats
    return out


def main():
    OUT.mkdir(exist_ok=True, mode=0o700)
    rows = []
    for fold, (_, hold) in enumerate(folds(), 1):
        saved = {}
        for arm in ARMS:
            records = json.loads((ROOT/f"f{fold}_{arm}"/"scores.json").read_text())
            if sorted(r["index"] for r in records) != hold:
                raise ValueError("Unexpected holdout")
            saved[arm] = {r["index"]:r for r in records}
        for i in hold:
            rows.append(analyze(fold, i, saved))
            print("Checked", len(rows), "of 20")
    rows.sort(key=lambda r:r["case"])
    summary = cohort(rows)
    (OUT/"aggregate.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (OUT/"analysis.json").write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
