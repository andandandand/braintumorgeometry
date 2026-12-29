"""Compare FK, local CA and two shuffled controls. Keep the rendered PNG private."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

if __package__:
    from . import plot_control as base
else:
    import plot_control as base


def summarize(source):
    """Keep 3D volume statistics separate from the first draw's axial contrast."""
    stats = base.summarize(source)
    with np.load(source, allow_pickle=False) as data:
        local = data["ensemble_volumes_ml"].astype(float)
        volumes = data["regional_volumes_ml"].astype(float)
        if (volumes.shape != local.shape or not 0 <= volumes.min() <= volumes.max() < np.inf
                or not np.allclose(volumes[:, 0], local[:, 0])):
            raise ValueError("Invalid paired regional volumes")
        initial = data["c0"]
        regional = data["regional"]
        if (regional.shape != (len(stats["days"]), *initial.shape)
                or not np.array_equal(regional[0], initial)
                or not 0 <= regional.min() <= regional.max() <= 1.00001):
            raise ValueError("Invalid regional density field or time axis")
        ml = stats["spacing"]**3 / 1000
        measured = [np.count_nonzero(frame >= .20) * ml for frame in regional]
        if not np.allclose(volumes[0], measured, atol=1e-8, rtol=1e-6):
            raise ValueError("Regional volumes do not match the retained draw")
        z = stats["z"]
        plane = regional[-1, z].copy()
        del regional
        stats.update(regional_ml=volumes.mean(0), paired_regional_ml=local-volumes,
                     delta=data["hybrid"][-1, z] - plane)
    return stats


def _axes(fig, rect):
    ax = fig.add_axes(rect, facecolor=base.BG)
    ax.tick_params(colors=base.MUTED, labelsize=12, length=0, pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.grid(axis="y", color=base.GRID, lw=.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def figure(stats):
    fig = Figure(figsize=(16, 9), dpi=120, facecolor=base.BG)
    FigureCanvasAgg(fig)

    def text(x, y, label, size=13, color=base.TEXT, bold=False, align="left"):
        fig.text(x, y, label, color=color, fontsize=size, va="center", ha=align,
                 weight="bold" if bold else "normal")

    def line(x1, y1, x2, y2, color=base.GRID, width=1, style="-", marker=None):
        fig.add_artist(Line2D([x1, x2], [y1, y2], transform=fig.transFigure,
                              color=color, lw=width, ls=style, marker=marker,
                              markevery=[0], ms=6))

    days = stats["days"]
    n = len(stats["paired_ml"])
    text(.042, .934, "Glioma growth with global and regional rate matching", 25, bold=True)
    text(.043, .88, f"One simulated brain   /   {n} matched draws   /   "
                      "Each cellular automaton (CA) curve averages individually thresholded volumes.",
         13, base.MUTED)
    line(.042, .84, .958, .84)
    line(.599, .073, .599, .808)

    # Endpoint values remain legible even when the four trajectories coincide.
    text(.043, .79, "3D volume at c ≥ 0.20", 17, bold=True)
    text(.565, .79, "Day 56 (mL)", 13, base.MUTED, align="right")
    ax = _axes(fig, [.079, .515, .26, .225])
    ax.set(xlim=(-2, 58), xticks=days)
    ax.set_xlabel("Simulated day", color=base.MUTED, fontsize=12, labelpad=5)
    ax.set_ylabel("mL", color=base.MUTED, fontsize=12, labelpad=4)
    models = [
        ("FK", "fk_ml", base.TEXT, "-", "o"),
        ("Local CA", "hybrid_ml", base.MINT, "--", "s"),
        ("Global match", "randomized_ml", base.GOLD, ":", "^"),
        ("Regional match", "regional_ml", base.LILAC, "-.", "D"),
    ]
    for i, (name, key, color, style, marker) in enumerate(models):
        values = stats[key]
        y = .719 - i*.061
        line(.367, y, .388, y, color, 2.4, style, marker)
        text(.396, y, name, 12, color, True)
        text(.565, y, f"{values[-1]:.2f}", 13, color, True, "right")
        ax.plot(days, values, color=color, lw=2.4, ls=style, marker=marker,
                ms=8-i, markeredgecolor=base.BG, markeredgewidth=.8)
    ax.margins(y=.16)

    # Each column uses the same local trajectory for both signed contrasts.
    text(.043, .389, "Paired volume differences on day 56", 17, bold=True)
    ax = _axes(fig, [.087, .108, .48, .195])
    x = np.arange(1, n+1)
    ax.set_xlim(.4, n+.6)
    ax.set_xticks(x, [f"Pair {i}" for i in x] if n <= 8 else x)
    ax.axhline(0, color=base.MUTED, ls="--", lw=1.1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3g}" if v else "0"))
    g = stats["paired_ml"][:, -1]
    r = stats["paired_regional_ml"][:, -1]
    ax.plot([x-.09, x+.09], [g, r], color="#668096", lw=1.5)
    for left, values, name, color, marker, offset in (
            (.045, g, "Local − global", base.GOLD, "^", -.09),
            (.314, r, "Local − regional", base.LILAC, "D", .09)):
        line(left, .34, left, .34, color, marker=marker)
        text(left+.012, .34, f"{name}   mean {values.mean():+.3f} mL", 12, color, True)
        ax.scatter(x+offset, values, color=color, marker=marker, s=72,
                   edgecolor=base.BG, linewidth=.8, zorder=3)
    ax.margins(y=.17)

    text(.791, .794, "Local CA − regional match", 17, bold=True, align="center")
    text(.791, .758, f"Day 56   /   First draw   /   Axial slice {stats['z']}",
         12, base.MUTED, align="center")
    base._density(fig, stats)
    text(.791, .103, "Difference in normalized density", 13, align="center")
    text(.791, .056, "Blue means higher regional density. Orange means higher local density.",
         10.5, base.MUTED, align="center")
    return fig


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.out.suffix.lower() != ".png" or args.input.resolve() == args.out.resolve():
        cli.error("Choose a separate PNG output")
    fig = figure(summarize(args.input))
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            fig.savefig(stream, format="png")
            stream.close()
            tmp.replace(args.out)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
