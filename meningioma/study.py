"""Reproduce the three synthetic trajectories, grid check and comparison plot."""
import argparse
import csv
from pathlib import Path

import numpy as np

from simulate import evolve, initial_field


CASES = {"advection": (True, 0.0), "combined": (True, 0.35), "diffusion": (False, 0.35)}


def metrics(c, h):
    """Measure an integrated fraction and two distinct interface observables."""
    line = c[:, c.shape[1] // 2, c.shape[2] // 2]
    if line[0] < 0.9 or line[-1] > 0.1 or np.any(np.diff(line) > 1e-10):
        raise ValueError("the central profile must decrease through both thresholds")
    z = (np.arange(len(line)) + 0.5) * h
    z10, z90 = np.interp([0.1, 0.9], line[::-1], z[::-1])
    return dict(integral_ml=c.sum() * h**3 / 1000,
                mask_ml=np.count_nonzero(c >= 0.5) * h**3 / 1000,
                edge_mm=z10 - z90)


def run(h, steps):
    initial = initial_field(h)
    fields, rows = {}, []
    for name, (adv, d) in CASES.items():
        fields[name] = evolve(initial, h=h, steps=steps, diffusivity=d, advection=adv)
        for year, c in enumerate(fields[name]):
            rows.append(dict(h_mm=h, steps_per_year=steps, case=name, year=year,
                             **metrics(c, h)))
    return fields, rows


def plot(fields, h, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted = "#172f43", "#496478"
    blue, coral = "#006c84", "#bf492c"
    cmap = LinearSegmentedColormap.from_list(
        "fraction", ["#0b2138", "#175575", "#249b9a", "#78cdc1", "#ffedb7"])
    fig = plt.figure(figsize=(12, 6.7), facecolor="white")
    fig.text(0.06, 0.925, "Diffusion broadens the simulated tumor edge",
             size=21, weight="bold", color=ink)
    fig.text(0.06, 0.87, "Synthetic 3D meningioma   /   Central cross-sections perpendicular to the dura"
             f"   /   {h:g} mm voxels", size=11, color=muted)
    initial = fields["advection"][0]
    images = [initial, fields["advection"][-1], fields["combined"][-1]]
    titles = ["Initial shape", "Growth + advection", "Growth + advection + diffusion"]
    colors = [muted, blue, coral]
    for i, (c, title, color) in enumerate(zip(images, titles, colors)):
        x0 = 0.06 + i * 0.3
        fig.text(x0, 0.797, title, weight="bold", size=11.7, color=color)
        ax = fig.add_axes([x0, 0.51, 0.28, 0.26])
        image = ax.imshow(c[:, c.shape[1]//2], cmap=cmap, vmin=0, vmax=1,
                          extent=(-24, 24, 24, 0), interpolation="bilinear")
        ax.set(xlim=(-16, 16), ylim=(16, 0))
        ax.set_axis_off()
        ax.text(-14.6, 14.55, "Start" if i == 0 else "Year 3", color="white", fontsize=9)
        ax.plot([9.5, 14.5], [14.2, 14.2], color="white", lw=2)
        ax.text(12, 13.2, "5 mm", ha="center", color="white", size=8.5)
        if i == 0:
            ax.annotate("Dura", xy=(11, 0.1), xytext=(12.5, 4), ha="center",
                        arrowprops=dict(arrowstyle="->", color="white"),
                        color="white", size=9)
    cax = fig.add_axes([0.727, 0.47, 0.208, 0.013])
    cb = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0, colors=muted)
    fig.text(0.61, 0.47, "Tumor fraction", size=10, color=muted)

    ax = fig.add_axes([0.097, 0.13, 0.405, 0.27])
    for i, (c, color) in enumerate(zip(images, colors)):
        line = c[:, c.shape[1]//2, c.shape[2]//2]
        ax.plot(h*(np.arange(len(line)) + 0.5), line, color=color,
                lw=2.3, ls="--" if i == 0 else "-")
    ax.set(xlim=(0, 15), ylim=(-0.03, 1.03), xticks=range(0, 16, 3),
           yticks=[0, 0.1, 0.5, 0.9, 1])
    ax.set_xlabel("Distance from the dura (mm)", color=muted, labelpad=6)
    ax.set_ylabel("Tumor fraction", color=muted, labelpad=6)
    ax.tick_params(length=0, labelsize=9, colors=muted, pad=5)
    ax.grid(axis="y", color="#dce6e9", lw=0.8)
    ax.spines[:].set_visible(False)
    fig.text(0.06, 0.436, "Central depth profile", size=12, weight="bold", color=ink)
    fig.text(0.56, 0.356, "Case", size=10.4, weight="bold", color=ink)
    fig.text(0.68, 0.356, "Volume integral", size=10.4, weight="bold", color=ink)
    fig.text(0.814, 0.356, "Edge width", size=10.4, weight="bold", color=ink)
    for i, (c, label, color) in enumerate(zip(images, ["Start", "D = 0", "D = 0.35"], colors)):
        stats = metrics(c, h)
        y = 0.297 - i * 0.065
        fig.text(0.56, y, label, weight="bold", size=10.7, color=color)
        fig.text(0.68, y, f"{stats['integral_ml']:.3f} mL", size=11.5, color=color)
        fig.text(0.815, y, f"{stats['edge_mm']:.2f} mm", size=11.5, color=color)
    fig.text(0.56, 0.094, "Edge width spans 90% to 10% along the central profile.",
             color=muted, size=9.4)
    fig.text(0.56, 0.054, "D is in mm²/year. Parameters are illustrative.", color=muted, size=9.4)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for coarse_steps in (12, 24):
        _, grid_rows = run(1.0, coarse_steps)
        rows.extend(grid_rows)
    h = 0.5
    fields, fine_rows = run(h, 24)
    rows.extend(fine_rows)
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / "fields.npz", spacing_mm=h, years=np.arange(4),
                        **{name: data.astype(np.float32) for name, data in fields.items()})
    plot(fields, h, args.out / "comparison.png")


if __name__ == "__main__":
    main()
