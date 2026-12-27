"""Render selected, derived mask sections for the private case analysis."""
import base64
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


ARMS = ("base", "aligned", "split")
METRICS = (
    ("dice", "Dice", 4), ("fn_ml", "Missed tumor (mL)", 2),
    ("detached_fp_ml", "Detached FP (mL)", 2), ("hd95_mm", "HD95 (mm)", 1),
)
BG, TILE, RULE = "#101F31", "#071423", "#34495F"
INK, MUTED, ACCENT = "#F5FAFF", "#B6C7D9", "#75E4CD"
OVERLAP, FP, FN = "#96D2FF", "#FFB743", "#F779A5"
PALETTE = np.array([to_rgb(c) for c in (TILE, FN, FP, OVERLAP)])


def exemplars(rows):
    """Illustrative extremes, selected after inspecting the pilot."""
    wins = [r for r in rows if r["group"] == "Higher than both"]
    losses = [r for r in rows if r["group"] == "Lower than both"]
    low_island = [r for r in wins if max(x["detached_fp_ml"] for x in r["scores"].values()) < .05
                  and all(r["scores"]["split"]["fn_ml"] < r["scores"][a]["fn_ml"] for a in ARMS[:2])]
    core = max(low_island, key=lambda r:min(r["delta"].values()))
    island = max(wins, key=lambda r:r["scores"]["split"]["detached_fp_ml"])
    miss = min(losses, key=lambda r:r["delta"]["base"])
    distant = max(losses, key=lambda r:min(r["scores"]["split"]["hd95_mm"]-r["scores"][a]["hd95_mm"]
                                           for a in ARMS[:2]))
    return (
        (core["case"], "change", "Split missed less tumor", "fn_ml"),
        (island["case"], "remote", "Higher Dice despite a large detached FP", "detached_fp_ml"),
        (miss["case"], "change", "More missed tissue and detached FP", "fn_ml"),
        (distant["case"], "remote", "Detached FP and high HD95", "hd95_mm"),
    )


def section(images, landmark):
    """Crop once on the union of all four bit planes. Pixels are 1 mm square."""
    y0, x0, y1, x1 = images["bounds"]
    z = images["z"][landmark]
    packed = base64.b64decode(images["planes"][str(z)], validate=True)
    bits = np.frombuffer(packed, np.uint8).reshape(y1-y0, x1-x0)
    y, x = np.nonzero(bits)
    if not len(x):
        raise ValueError(f"No visible masks on selected slice {z}")
    return z, bits[y.min():y.max()+1, x.min():x.max()+1]


def plot(rows):
    data = {row["case"]: row for row in rows}
    width, height = 1210, 1050
    fig = Figure(figsize=(width/72, height/72), dpi=144, facecolor=BG)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, text, size=13, color=INK, bold=False, align="left"):
        ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                weight="bold" if bold else "normal")

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=-1))

    label(28, 33, "Whole-tumor segmentation errors", 25, bold=True)
    label(29, 66, "Four held-out cases  ·  Same axial slice, crop and scale across each row", 13, MUTED)
    for x, name, color in [(661, "Overlap", OVERLAP), (777, "False positive (FP)", FP),
                           (978, "Missed tumor (FN)", FN)]:
        rect(x, 32, 13, 13, color)
        label(x+21, 38, name, 13)

    left, tile_w, tile_h, stride = 28, 213, 200, 213
    note = 711
    for j, title in enumerate(("Baseline (Dice + CE)", "Aligned pooling", "Unified split")):
        label(left+j*(tile_w+7)+tile_w/2, 102, title, 14, ACCENT if j == 2 else INK, True, "center")
    label(note, 102, "Full 3D masks", 14, bold=True)

    cases = exemplars(rows)
    for i, (case, landmark, title, focus) in enumerate(cases):
        top = 120 + i*stride
        row = data[case]
        z, bits = section(row["images"], landmark)
        h, w = bits.shape
        # Leave a clear margin and a strip for the scale bar outside the masks.
        zoom = min((tile_w-20)/(w+8), (tile_h-32)/(h+8), 8.)
        y = top + (tile_h-20-h*zoom)/2
        for j in range(3):
            tile = left + j*(tile_w+7)
            rect(tile, top, tile_w, tile_h, TILE)
            x = tile + (tile_w-w*zoom)/2
            code = (bits & 1) + 2*((bits >> (j+1)) & 1)
            ax.imshow(PALETTE[code], origin="upper", interpolation="nearest", aspect="auto",
                      extent=(x, x+w*zoom, y+h*zoom, y))
            if not code.any():
                label(tile+tile_w/2, top+tile_h/2-8, "No mask on slice", 12, MUTED, align="center")
            bar = 10*zoom
            ax.plot([tile+13, tile+13+bar], [top+tile_h-14]*2, color=INK, lw=2,
                    solid_capstyle="butt")
            label(tile+21+bar, top+tile_h-14, "10 mm", 10, MUTED)

        label(note, top+17, case, 16, ACCENT, True)
        label(note+53, top+17, title, 15, bold=True)
        location = "Largest disagreement" if landmark == "change" else "Most FP voxels beyond 5 mm"
        label(note, top+44, f"{location}  ·  z = {z}", 12, MUTED)
        if not (bits & 1).any():
            label(width-28, top+44, "No reference on this slice", 12, FP, True, "right")

        columns = (977, 1082, width-28)
        for x, name in zip(columns, ("Baseline", "Aligned", "Split")):
            label(x, top+74, name, 12, ACCENT if name == "Split" else MUTED, True, "right")
        ax.hlines(top+87, note, width-28, color=RULE, lw=.9)
        for k, (metric, name, precision) in enumerate(METRICS):
            line = top + 104 + k*25
            label(note, line, name, 13, INK if metric == focus else MUTED, metric == focus)
            for x, arm in zip(columns, ARMS):
                value = row["scores"][arm][metric]
                text = "—" if value is None else f"{value:.{precision}f}"
                if metric.endswith("_ml") and value is not None and 0 < value < .01:
                    text = "<0.01"
                highlight = metric == focus and arm == "split"
                label(x, line, text, 13, ACCENT if highlight else INK, highlight, "right")
        if i < len(cases)-1:
            ax.hlines(top+206, note, width-28, color=RULE, lw=.9)

    ax.hlines(978, left, width-28, color=RULE, lw=1)
    label(left, 999, "A detached FP is a 3D prediction component with no reference overlap. "
          "HD95 is the larger directional 95th-percentile surface distance.", 12, MUTED)
    label(left, 1024, "Slices maximize either disagreement among predictions or the number of FP voxels "
          "more than 5 mm from the reference, counting all three methods together.", 12, MUTED)
    return fig


def main(folder=Path("/out/cases")):
    fig = plot(json.loads((folder / "analysis.json").read_text()))
    fig.savefig(folder / "examples.png")


if __name__ == "__main__":
    main()
