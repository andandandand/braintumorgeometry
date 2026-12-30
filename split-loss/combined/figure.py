"""Plot the split versus combined aggregate summary. Run with INPUT_JSON OUT_PNG [--weak]."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from shape_study.figure import INK, MUTED, RULE, gain

TEAL = "#006F71"
METRICS = (
    ("dice", "Whole-tumor Dice", "Overlap", 4),
    ("surface_dice_2mm", "Surface Dice", "2 mm tolerance", 4),
    ("hd95_mm", "HD95", "Distance in mm", 2),
    ("local_error", "Local shape error", "4 and 8 mm ball occupancy", 5),
    ("curvature_error", "Curvature error", "2 mm smoothing · mm⁻¹", 6),
    ("rough_error", "Roughness error", "Percentage points", 3),
    ("detached_fp_ml", "Detached false positives", "Volume in mL", 2),
)


def draw(summary, *, weak=False):
    """Plot only arm means, paired effects, intervals and aggregate win counts."""
    fig = Figure(figsize=(12, 8), facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=11, color=INK, bold=False, align="center"):
        fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                 weight="bold" if bold else "normal", family="DejaVu Sans")

    def line(x1, y1, x2, y2, color=RULE, width=.9, **kw):
        fig.add_artist(Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                              color=color, lw=width, **kw))

    n = int(summary["n"])
    if weak:
        title = "Surface splits alone versus splits with weaker curvature"
        subtitle = (f"BraTS 2023  /  {n} development patients  /  5 folds  /  1 mm MRI"
                    "     At calibration, the median curvature gradient norm was one-quarter of the split norm.")
    else:
        title = "Adding local curvature to surface splits"
        subtitle = (f"BraTS 2023   /   {n} development patients   /   Five paired folds   /   1 mm MRI"
                    "       Both models use Dice and signed boundary distance.")
    label(.025, .945, title, 21, bold=True, align="left")
    label(.025, .892, subtitle, 10 if weak else 11, MUTED, align="left")
    line(.025, .854, .975, .854, INK, 1.2)
    label(.025, .81, "Metric", bold=True, align="left")
    for x, name, color in ((.260, "Splits", INK), (.367, "Combined", TEAL)):
        label(x, .825, name, color=color, bold=True)
        label(x, .795, "Mean", 10, MUTED)
    center, radius = .558, .121
    label(center, .825, "Paired improvement", bold=True)
    label(center, .795, "←  Splits better        Combined better  →", 9.5, MUTED)
    label(.797, .825, "Mean gain", bold=True)
    label(.797, .795, "95% bootstrap interval", 10, MUTED)
    label(.942, .825, "Wins", bold=True)
    label(.942, .795, "Combined", 10, MUTED)

    top, step = .77, .09
    for i, (key, name, unit, decimals) in enumerate(METRICS):
        y = top - step * (i + .5)
        line(.025, y+step/2, .975, y+step/2)
        label(.025, y+.014, name, 10.5, bold=True, align="left")
        label(.025, y-.016, unit, 9.5, MUTED, align="left")
        for x, arm, color in ((.260, "split", INK), (.367, "combined", TEAL)):
            value = summary["arms"][arm][key]["mean"]
            label(x, y, "—" if value is None else f"{value:.{decimals}f}", 11.5, color)

        stats = summary["combined_minus_split"][key]
        wins, valid = int(stats["wins"]), int(stats["n"])
        if not 0 <= wins <= valid <= n:
            raise ValueError(f"Invalid win count for {key}")
        label(.942, y, f"{wins} / {valid}" if valid else "—", 11)
        effect = gain(stats, key)
        if effect is None:
            label(.797, y, "—")
            continue

        # Symmetric limits center every comparison on no change, in its own units.
        bound = max(map(abs, effect)) or 1.
        mean, low, high = (center + radius*v/bound for v in effect)
        line(center, y-.03, center, y+.03, "#879AA7", 1.1)
        line(low, y, high, y, TEAL, 1.8, marker="|", markersize=8, markeredgewidth=1.4)
        line(mean, y, mean, y, TEAL, marker="o", markersize=8, markeredgecolor="white")
        m, a, b = [f"{v:+.{decimals}f}".replace("-", "−") for v in effect]
        label(.797, y+.014, m, 11.5, bold=True)
        label(.797, y-.016, f"[{a}, {b}]", 10, MUTED)

    bottom = top - len(METRICS)*step
    line(.025, bottom, .975, bottom, INK, 1.2)
    label(.025, .102, "Positive gains favor adding curvature. Higher Dice and lower errors, distances and volumes count as wins."
          " Each row has its own scale.", 10, align="left")
    label(.025, .064, "The vertical line marks zero. Intervals resample paired patients and describe these fits."
          " Wins are shown over all valid pairs, including ties.", 10, MUTED, align="left")
    return fig


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--weak", action="store_true",
                     help="Label the run with one-quarter curvature-to-split gradient calibration.")
    args = cli.parse_args(argv)
    fig = draw(json.loads(args.summary.read_text()), weak=args.weak)
    fig.savefig(args.output, dpi=200, format="png")


if __name__ == "__main__":
    main()
