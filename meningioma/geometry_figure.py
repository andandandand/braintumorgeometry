"""Audit all hard Dice scores and summarize the paired 3D boundary experiment."""
import csv
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


NAMES = {"mse": "MSE", "global": "Global", "aligned": "Aligned",
         "split": "Local split", "band": "Width control"}
METRICS = ("width_abs_mm", "width_bias_mm", "ray_mae_mm", "ray_bias_mm",
           "dice", "relative_l2", "volume_error_pct")


def summarize(folder):
    with (folder / "fields.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product((2027, 2028, 2029), NAMES, (1., .5), range(4), (0., .35), (1, 2, 3)))
    for r in rows:
        key = (int(r["seed"]), r["arm"], float(r["h_mm"]), int(r["case"]),
               float(r["diffusivity"]), int(r["year"]))
        expected.remove(key)
        p, t, overlap = (int(r[k]) for k in ("pred_voxels", "ref_voxels", "overlap_voxels"))
        if not (0 <= overlap <= min(p, t) and 2*overlap/(p+t) == float(r["dice"])):
            raise ValueError(f"Inconsistent Dice counts for {key}")
        if r["rays"] != r["valid_rays"] or int(r["rays"]) != 128 or not r["width_abs_mm"]:
            raise ValueError(f"Incomplete width measurements for {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} field comparisons")
    summary = {}
    for h, arm, d in product((1., .5), NAMES, ("all", "0.0", "0.35")):
        group = [r for r in rows if r["arm"] == arm and float(r["h_mm"]) == h and
                 (d == "all" or r["diffusivity"] == d)]
        means = {k: np.mean([float(r[k]) for r in group]) for k in METRICS}
        summary[h, arm, d] = dict(h_mm=h, arm=arm, diffusivity=d, fields=len(group), **means)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(summary.values())).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary.values())
    return summary, rows


def plot(folder):
    summary, rows = summarize(folder)
    with (folder / "profiles.csv").open() as stream:
        profiles = [r for r in csv.DictReader(stream) if r["diffusivity"] == "0.35"]
    example = next(r for r in rows if (r["seed"], r["arm"], r["case"], r["year"],
                   r["h_mm"], r["diffusivity"]) == ("2027", "mse", "0", "3", "0.5", "0.35"))
    fig = plt.figure(figsize=(13, 6.6), facecolor="white")
    ink, gray, teal, ochre, light = "#162e44", "#4b6478", "#087d77", "#b65120", "#dce6eb"
    fig.text(.05, .90, "Similar Dice scores hide differences in boundary width",
             fontsize=21, weight="bold", color=ink)
    fig.text(.05, .839, "Synthetic meningioma     /     PhysicsNeMo on DGX Spark     /     "
             "1 mm training grid, 0.5 mm evaluation grid", color=gray, size=11)
    fig.text(.05, .734, "What a 50% mask misses", weight="bold", color=ink, size=14)
    fig.text(.05, .68, "Original shape, year 3 with diffusion, seed 2027", size=10.4, color=gray)
    left = fig.add_axes([.09, .265, .353, .36])
    depth = np.array([float(r["depth_mm"]) for r in profiles])
    for y in (.1, .5, .9):
        left.axhline(y, color=gray if y == .5 else light, lw=1, ls="--", zorder=0)
    for col, label, width, color in [("solver", "Solver", "ref_mm", ink),
                                     ("2027_mse", "MSE", "pred_mm", ochre)]:
        p = np.array([float(r[col]) for r in profiles])
        left.plot(depth, p, color=color, lw=2.3, label=f"{label}  {float(example[width]):.2f} mm")
        left.scatter(np.interp([.1, .9], p[::-1], depth[::-1]), [.1, .9], color=color,
                     s=35, zorder=4, edgecolor="white", lw=.65)
    left.set(xlim=(4, 13), ylim=(0, 1.03), xticks=[4, 6, 8, 10, 12], yticks=[.1, .5, .9])
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xlabel("Depth from the dura (mm)", labelpad=6, color=gray)
    left.legend(loc="lower left", bbox_to_anchor=(-.02, .10), fontsize=9.6,
                frameon=False, labelcolor="linecolor")
    left.text(12.9, .53, "Dice cutoff", ha="right", fontsize=9, color=gray)
    fig.text(.518, .734, "Reduction in width error vs. MSE", weight="bold", color=ink, size=14)
    fig.text(.518, .68, "Four held-out shapes, both diffusion settings, three seeds", size=10.4, color=gray)
    right = fig.add_axes([.628, .265, .318, .36])
    right.axvline(0, color=gray, lw=1)
    right.grid(axis="x", color=light, lw=.7)
    right.set_axisbelow(True)
    arms = list(NAMES)[1:]
    for key, offset, color, label in [("ray_mae_mm", .16, teal, "128 directions"),
                                      ("width_abs_mm", -.16, gray, "Centerline")]:
        base = summary[.5, "mse", "all"][key]
        gains = [100 * (1 - summary[.5, a, "all"][key]/base) for a in arms]
        positions = np.arange(4)[::-1] + offset
        right.barh(positions, gains, height=.245, color=color, label=label)
        for y, gain in zip(positions, gains):
            right.text(gain + np.sign(gain)*.15, y, f"{gain:+.1f}%", va="center",
                       ha="left" if gain > 0 else "right", color=color, size=9.1, weight="bold")
    right.set(xlim=(-5.45, 8.7), xticks=[-4, -2, 0, 2, 4, 6, 8], ylim=(-.55, 3.55))
    right.set_yticks(np.arange(4)[::-1], [NAMES[a] for a in arms])
    right.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.105), ncol=2, frameon=False,
                 labelcolor="linecolor", fontsize=9.6, handlelength=1.2)
    for ax in [left, right]:
        ax.tick_params(length=0, pad=6, colors=gray, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(light)
    fig.text(.05, .091, f"3D Dice was {float(example['dice']):.4f}. The dots mark the 90% and 10% crossings.",
             color=ink, size=10.1)
    fig.text(.518, .091, "Positive values mean a smaller mean absolute width error.", color=ink, size=10.1)
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
