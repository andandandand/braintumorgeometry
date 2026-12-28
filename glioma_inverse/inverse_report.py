"""Aggregate-only tables and plots. No identifiers, images or per-case records."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from aggregate import SEEDS, ARMS

MODES = ("fixed", "variable", "plain")
LABELS = ["MSE", "Global", "Aligned", "Local split"]


def extract(folder, mode):
    def read(stem):
        return json.loads((folder / (stem + ".json")).read_text())

    report, checks, fit = read("summary"), read("evaluation"), read("training")
    for run in (fit, checks):
        if [(r["seed"], r["arm"]) for r in run["runs"]] != [(s, a) for s in SEEDS for a in ARMS]:
            raise ValueError("Missing or out-of-order fits")
    for s in SEEDS:
        for key in ("warm_hash", "batches_hash"):
            if len({r[key] for r in fit["runs"] if r["seed"] == s}) != 1:
                raise ValueError("Unmatched fit")
    n_sim = report["n_subjects"]*report["trials_per_subject"]
    output = []
    for arm in ARMS:
        r = report["arms"][arm]
        comparison = r.get("vs_mse", {})
        runs = [x for x in checks["runs"] if x["arm"] == arm]
        row = dict(mode=mode, arm=arm, simulated=n_sim, real=report["n_real"])
        for key in ("mae_log", "median_ape_pct", "within_1_25", "mae_mm2", "shift_mae_log",
                    "real_q_median_mm2", "real_dice_core", "real_dice_whole"):
            row[key] = r[key]
        row.update(delta_log=comparison.get("delta_mae_log"),
                   ci_low=comparison.get("ci95", [None, None])[0],
                   ci_high=comparison.get("ci95", [None, None])[1],
                   win_fraction=comparison.get("subject_win_fraction"),
                   lookup_mae_log=checks["volume_mae_log"],
                   seed_error_mm=np.mean([v["seed_error_mm"] for v in runs]),
                   real_outside_pct=100*np.mean([v["outside_real"] for v in runs])/report["n_real"],
                   sim_outside_pct=100*np.mean([v["outside_sim"] for v in runs])/n_sim,
                   real_sensitivity=np.mean([v["real_sensitivity"] for v in runs]))
        row.update({f"log_error_{s}": r["mae_log_by_seed"][str(s)] for s in SEEDS})
        row.update({f"weight_{v['seed']}": v["weight"] for v in fit["runs"] if v["arm"] == arm})
        output.append(row)
    return output


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, gray, teal, amber, rule = "#152e44", "#4d6477", "#007d76", "#b65120", "#dce6eb"
    fig = plt.figure(figsize=(13, 6.3), facecolor="white")
    fig.text(.055, .90, "Recovering D/ρ from two glioma masks", color=ink, size=22, weight="bold")
    fig.text(.055, .838, "DGX Spark    /    PhysicsNeMo    /    436 simulations from 109 held-out BraTS shapes    /    3 training seeds",
             color=gray, size=11.5)
    fig.text(.055, .734, "How much do the thresholds matter?", color=ink, weight="bold", size=14)
    fig.text(.055, .675, "Median absolute percentage error, MSE training", color=gray, size=10.7)
    fig.text(.535, .734, "Does adding geometry help?", color=ink, weight="bold", size=14)
    fig.text(.535, .675, "Mask-only ResNet, variable thresholds, change in mean |log error|", color=gray, size=10.3)
    left = fig.add_axes([.198, .295, .255, .32])
    base = [r for r in rows if r["arm"] == "mse"]
    values = [float(r["median_ape_pct"]) for r in base]
    left.barh([2, 1, 0], values, height=.42, color=[gray, teal, ink])
    left.set_yticks([2, 1, 0], ["Compact model\nFixed thresholds", "Compact model\nVariable thresholds",
                              "Mask-only ResNet\nVariable thresholds"])
    left.set_xlim(0, max(values)*1.23)
    left.set_xticks([])
    left.set_ylim(-.5, 2.5)
    for i, v in enumerate(values):
        left.text(v+.025*max(values), 2-i, f"{v:.1f}%", color=ink, weight="bold", va="center", size=11)
    right = fig.add_axes([.646, .295, .292, .32])
    right.axvline(0, color=gray, lw=1.1)
    right.grid(axis="x", color=rule, lw=.7)
    right.set_axisbelow(True)
    rows = [r for r in rows if r["mode"] == "plain" and r["arm"] != "mse"]
    limit = max(abs(float(r[k])) for r in rows for k in ("ci_low", "ci_high"))*1.17
    for i, r in enumerate(rows):
        delta, a, b = [float(r[k]) for k in ("delta_log", "ci_low", "ci_high")]
        color = teal if delta < 0 else amber
        right.errorbar(delta, 2-i, xerr=[[delta-a], [b-delta]], fmt="o", color=color, capsize=5,
                       markersize=8, elinewidth=2.2, markeredgecolor="white")
    right.set(xlim=(-limit, limit), ylim=(-.5, 2.5))
    right.set_yticks([2, 1, 0], LABELS[1:])
    right.locator_params(axis="x", nbins=5)
    right.text(0, -.26, "← Lower error", color=teal, transform=right.transAxes, size=10.5)
    right.text(1, -.26, "Higher error →", color=amber, transform=right.transAxes, ha="right", size=10.5)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, labelsize=10, colors=gray)
    fig.text(.055, .165, "The compact model also receives mask volumes and the core centroid.",
             color=gray, size=9.6)
    fig.text(.055, .066, "Intervals resample source subjects and hold the three seeds fixed. True D/ρ is known only for the simulated tumors.",
             color=ink, size=10.6)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(private, output):
    output.mkdir(exist_ok=True, parents=True)
    fixed = private if (private / "summary.json").exists() else private / "fixed"
    rows = [row for mode in MODES for row in extract(fixed if mode == "fixed" else private / mode, mode)]
    with (output / "recovery.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, output / "comparison.png")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
