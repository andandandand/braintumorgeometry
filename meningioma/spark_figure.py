"""Plot the held-out year-three central sections on the 0.5 mm grid."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def plot(folder, output):
    results = json.loads((folder / "replay.json").read_text())
    rows = [r for r in results["year_3"] if r["h_mm"] == 0.5]
    fig = plt.figure(figsize=(12, 6.7), facecolor="white")
    ink, muted = "#172f43", "#496478"
    fig.text(0.055, 0.912, "PhysicsNeMo captures expansion but narrows the edge",
             size=20, weight="bold", color=ink)
    fig.text(0.055, 0.85, "Synthetic meningioma at year 3    /    NVIDIA GB10    /    Trained at 1 mm, evaluated at 0.5 mm",
             size=11, color=muted)
    density = LinearSegmentedColormap.from_list(
        "fraction", ["#0b2138", "#175575", "#249b9a", "#78cdc1", "#ffedb7"])
    residual = LinearSegmentedColormap.from_list(
        "error", ["#175575", "#62b4c6", "#f4f6f7", "#ee966e", "#ae371e"])
    for i, label in enumerate(["Numerical solver", "PhysicsNeMo FNO", "FNO minus solver"]):
        fig.text(0.184+i*0.264, 0.755, label, size=12, weight="bold", color=ink)
    with np.load(folder / "fine.npz") as data:
        for i, row in enumerate(rows):
            y = 0.505 - i*0.288
            ref, pred = (data[f"{key}_{i}"][-1, :, 48] for key in ("reference", "prediction"))
            fig.text(0.055, y+0.155, ["Advection", "Advection\n+ diffusion"][i],
                     color=ink, size=11.4, weight="bold")
            fig.text(0.055, y+0.086, f"Dice {row['dice']:.3f}", size=10.6, color=muted)
            for j, field in enumerate((ref, pred, pred-ref)):
                x = 0.184 + j*0.264
                ax = fig.add_axes([x, y, 0.249, 0.223])
                is_error = j == 2
                im = ax.imshow(field, extent=(-24, 24, 24, 0), interpolation="bilinear",
                               cmap=residual if is_error else density,
                               vmin=-0.14 if is_error else 0, vmax=0.14 if is_error else 1)
                ax.set(xlim=(-16, 16), ylim=(16, 0))
                ax.set_axis_off()
                if is_error:
                    error_image = im
                    ax.plot([9, 14], [14, 14], lw=2, color=ink)
                    ax.text(11.5, 13, "5 mm", size=8.5, color=ink, ha="center")
                else:
                    density_image = im
                    key = "solver_edge_mm" if j == 0 else "fno_edge_mm"
                    ax.text(-14.6, 14.4, f"Edge width  {row[key]:.2f} mm", size=9.8, color="white")
    for x, image, label, ticks in [(0.184, density_image, "Tumor fraction", [0, 0.5, 1]),
                                    (0.694, error_image, "Fraction error", [-0.14, 0, 0.14])]:
        fig.text(x, 0.102, label, color=muted, size=9.5)
        cb = fig.colorbar(image, cax=fig.add_axes([x+0.101, 0.102, 0.167, 0.016]),
                          orientation="horizontal", ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=8, colors=muted)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
