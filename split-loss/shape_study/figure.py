"""Aggregate-only comparison from the paired summary. Run with INPUT_JSON OUT_PNG."""
import argparse
import json
import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

INK, MUTED, RULE = "#182F42", "#4A6073", "#D6DFE4"
ARMS = (("curvature", "Curvature", "#006F71", "o"),
        ("roughness", "Roughness", "#AC4719", "D"))
# Per-row axes preserve native units. Only overlap measures prefer higher values.
METRICS = (
    ("dice", "Whole-tumor Dice", "Overlap", 4),
    ("surface_dice_2mm", "Surface Dice", "2 mm tolerance", 4),
    ("hd95_mm", "HD95", "Distance in mm", 2),
    ("local_error", "Local shape error", "4 and 8 mm ball occupancy", 4),
    ("rough_error", "Roughness error", "Percentage points", 2),
    ("detached_fp_ml", "Detached false positives", "Volume in mL", 2),
)


def gain(stats, key):
    """Orient the *paired* mean and interval so positive always means better."""
    if stats["n"] < 2:
        return None
    mean = stats["mean"]
    lo, hi = stats["ci95"]
    if not all(map(math.isfinite, (lo, mean, hi))) or lo > hi:
        raise ValueError(f"Invalid paired statistics for {key}")
    return (mean, lo, hi) if key in ("dice", "surface_dice_2mm") else (-mean, -hi, -lo)


def draw(summary):
    """Only use case counts, arm means, paired effects and their intervals."""
    fig = Figure(figsize=(14, 8.6), facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=11, color=INK, bold=False, align="center"):
        fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                 weight="bold" if bold else "normal", family="DejaVu Sans")

    def line(x1, y1, x2, y2, color=RULE, width=.9, **kw):
        fig.add_artist(Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                              color=color, lw=width, **kw))

    def marker(x, y, color, shape):
        line(x, y, x, y, color, marker=shape, markersize=7, markeredgecolor="white")

    n, folds = int(summary["n"]), int(summary["folds"])
    label(.025, .945, "Whole-tumor segmentation with three shape losses", 21, bold=True, align="left")
    label(.025, .893, f"BraTS 2023   /   {n} patients   /   {folds} paired folds   /   1 mm MRI"
          "       Each column shows the mean for one shape loss added to Dice and boundary distance.",
          12, MUTED, align="left")
    line(.025, .852, .975, .852, INK, 1.2)
    label(.025, .81, "Metric", bold=True, align="left")
    label(.238, .81, "Local splits", bold=True)
    for x, (_, name, color, shape) in zip((.337, .441), ARMS):
        marker(x-.046, .81, color, shape)
        label(x, .81, name, color=color, bold=True)
    center, radius = .625, .119
    label(center, .827, "Paired improvement", bold=True)
    label(center, .794, "←  Favors splits       Favors alternative  →", 9, MUTED)
    label(.851, .81, "Mean gain [95% interval]", bold=True)
    label(.963, .81, "Pairs", bold=True)
    top, step = .77, .105
    for row, (key, name, unit, decimals) in enumerate(METRICS):
        y = top - step * (row + .5)
        line(.025, y+step/2, .975, y+step/2)
        label(.025, y+.014, name, 11, bold=True, align="left")
        label(.025, y-.018, unit, 9.5, MUTED, align="left")
        for x, arm, color in ((.238, "split", INK), (.337, "curvature", ARMS[0][2]),
                              (.441, "roughness", ARMS[1][2])):
            value = summary["arms"][arm][key]["mean"]
            label(x, y, "—" if value is None else f"{value:.{decimals}f}", 12, color)
        pairs = [summary[f"{arm}_minus_split"][key] for arm, *_ in ARMS]
        effects = [gain(pair, key) for pair in pairs]
        bound = max((abs(v) for e in effects if e for v in e), default=0.) or 1.
        line(center, y-.037, center, y+.037, "#8596A3", 1.1)
        for offset, (_, _, color, shape), pair, effect in zip((.019, -.019), ARMS, pairs, effects):
            cy = y + offset
            label(.963, cy, str(int(pair["n"])), 10, MUTED)
            if effect is None:
                label(.851, cy, "—", 11, MUTED)
                continue
            mean, low, high = (center + radius*v/bound for v in effect)
            line(low, cy, high, cy, color, 1.8, marker="|", markersize=7, markeredgewidth=1.3)
            marker(mean, cy, color, shape)
            m, a, b = [f"{v:+.{decimals}f}".replace("-", "−") for v in effect]
            label(.851, cy, f"{m}  [{a}, {b}]", 10, color)
    bottom = top - len(METRICS)*step
    line(.025, bottom, .975, bottom, INK, 1.2)
    label(.025, .106, "Positive gains indicate higher Dice or lower error, distance or volume. The vertical line marks zero."
          " Each row has its own scale.", 10.5, align="left")
    label(.025, .067, "Patient bootstrap intervals describe these fits. Roughness evaluation uses the same 1, 2 and 4 mm"
          " smoothing scales as the roughness loss.", 10.5, MUTED, align="left")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text())).savefig(args.output, dpi=180, format="png")
