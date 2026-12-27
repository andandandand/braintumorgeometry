"""Plot the same region term across all arms and the paired fold contrasts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cv.audit import read_log, validate_events
from cv.data import ROOT
from cv.train import ARMS, STEPS, WARM

NAMES = ["Dice + CE", "+ Count and moments", "+ Aligned pooling", "+ Unified split"]
COLORS = ["#384751", "#3165A8", "#A74F12", "#007566"]


def main():
    report = ROOT/"report"
    events = read_log(ROOT)
    series, results = validate_events(events)
    summary = json.loads((report/"summary.json").read_text())
    resource = {}
    fig = plt.figure(figsize=(13, 8.5), dpi=150)
    grid = fig.add_gridspec(2, 2, top=.82, bottom=.14, left=.08, right=.965, hspace=.5, wspace=.37)
    ax, speed, dice, surface = [fig.add_subplot(g) for g in grid]
    fig.text(.055, .932, "Training and held-out performance", weight="bold", size=22, color="#172F43")
    fig.text(.055, .888, "Whole tumor   /   BraTS 2023     •     20 development cases     •     5 matched folds     •     DGX Spark",
             color="#496473", size=12)
    ax.axvspan(0, WARM, color="#E6EDF2")
    for a, name, color in zip(ARMS, NAMES, COLORS):
        seq = [[r["region_loss"] for r in series[f, a]] for f in range(1, 6)]
        ax.plot(np.arange(16, STEPS+1, 16), np.mean(seq, 0), lw=1.8, label=name, color=color)
        runs = [results[f, a] for f in range(1, 6)]
        ms = 1000*np.mean([r["train_seconds"] for r in runs])/(STEPS-WARM)
        resource[a] = dict(ms_per_update=float(ms), peak_MiB=max(r["peak_MiB"] for r in runs),
                           mean_eval_seconds=float(np.mean([r["eval_seconds"] for r in runs])))
        speed.barh(name, ms, height=.48, color=color)
        speed.text(ms+.6, name, f"{ms:.1f}", va="center", color=color, weight="bold")
    ax.set(xlim=(0, STEPS), xlabel="Optimizer update", ylabel="Mean Dice + CE loss")
    ax.set_xticks(np.arange(0, STEPS+1, 64))
    ax.set_title("Training loss averaged across folds", loc="left")
    speed.set_title("Mean time per update after warm-up", loc="left")
    speed.set_xlim(0, 1.15*max(d["ms_per_update"] for d in resource.values()))
    speed.invert_yaxis()
    speed.set_xlabel("Milliseconds per batch of two patches")
    for axis, key, title in [(dice, "dice", "Dice"), (surface, "surface_dice_2mm", "Surface Dice at 2 mm")]:
        axis.axhline(0, color="#657988", lw=1)
        for i, a in enumerate(ARMS[1:]):
            vals = summary["vs_base"][a][key]["fold_means"]
            axis.bar(np.arange(1, 6)+(i-1)*.23, np.array(vals)*100, width=.21, color=COLORS[i+1])
        axis.set_xticks(range(1, 6))
        axis.set(xlabel="Held-out fold", ylabel="Change in percentage points")
        axis.set_title(title + " relative to Dice + CE", loc="left")
    for axis in (ax, speed, dice, surface):
        axis.set_axisbelow(True)
        axis.grid(axis="x" if axis is speed else "y", alpha=.35, color="#B5C4CD")
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, colors="#496473", labelsize=9)
        axis.title.set_color("#172F43")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .033))
    fig.text(.5, .015, "The shaded region marks the shared 64 updates. Each held-out fold contains four patients. Positive changes favor the added loss.",
             ha="center", color="#496473", size=10)
    fig.savefig(report/"training.png")
    (report/"compute.json").write_text(json.dumps(resource, indent=2))


if __name__ == "__main__":
    main()
