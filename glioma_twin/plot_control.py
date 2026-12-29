"""Plot matched hybrid and randomized simulations. The output is private."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np


BG, GRID, TEXT, MUTED = "#091421", "#2b4255", "#f0f6fa", "#aac1d2"
MINT, GOLD, LILAC = "#56e0c8", "#ffc165", "#c5a5ff"


def summarize(source):
    """Reduce 3D fields sequentially, retaining only the displayed axial plane."""
    with np.load(source, allow_pickle=False) as data:
        days = data["days"]
        mm = float(data["spacing"].item())
        initial = data["c0"]
        if not np.array_equal(days, [0, 7, 14, 28, 56]) or not 0 < mm < np.inf:
            raise ValueError("Expected the five scene days and positive spacing")
        if initial.ndim != 3 or not 0 < initial.max() <= 1 or initial.min() < 0:
            raise ValueError("Invalid baseline density")
        z = int(np.argmax(initial.sum((1, 2))))  # Same baseline choice as scene.py.
        brain = data["brain"]
        if brain.shape != initial.shape or not np.isfinite(brain[z]).all():
            raise ValueError("Invalid anatomy")
        t1 = brain[z].copy()
        del brain
        h, r = (data[key].astype(float) for key in
                ("ensemble_volumes_ml", "randomized_volumes_ml"))
        if (h.ndim != 2 or h.shape != r.shape or not len(h) or h.shape[1] != len(days)
                or not all(0 <= v.min() <= v.max() < np.inf for v in (h, r))):
            raise ValueError("Expected paired finite volume curves")
        ml = mm**3 / 1000
        for key, volumes in (("fk", None), ("hybrid", h), ("randomized", r)):
            field = data[key]
            if (field.shape != (len(days), *initial.shape)
                    or not np.array_equal(field[0], initial)
                    or not 0 <= field.min() <= field.max() <= 1.00001):
                raise ValueError("Expected matched, bounded density fields")
            measured = np.array([np.count_nonzero(f >= .20) * ml for f in field])
            if volumes is None:
                fk_ml = measured
            else:
                if not (np.allclose(volumes[0], measured, atol=1e-8, rtol=1e-6)
                        and np.allclose(volumes[:, 0], measured[0])):
                    raise ValueError("Volume curves do not match the retained draw")
                if key == "hybrid":
                    delta = field[-1, z].copy()
                else:
                    delta -= field[-1, z]
            del field
    return dict(days=days, spacing=mm, z=z, t1=t1, delta=delta,
                fk_ml=fk_ml, hybrid_ml=h.mean(0), randomized_ml=r.mean(0),
                paired_ml=h-r)


def _chart(fig, y, days):
    ax = fig.add_axes([.083, y, .476, .207], facecolor=BG)
    ax.set_xticks(days)
    ax.set_xlim(-2, 58)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.tick_params(colors=MUTED, labelsize=12, length=0, pad=8)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _density(fig, s):
    delta, mm = s["delta"], s["spacing"]
    peak = float(np.abs(delta).max())
    # Crop around the visible difference, retaining the baseline-selected z.
    # Keep physical aspect ratio and use the exact signed range on this plane.
    y, x = np.nonzero(np.abs(delta) > .005 * peak) if peak else np.nonzero(s["t1"])
    h, w = delta.shape
    side = min(max(h, w), max(40/mm, np.ptp(x)+24/mm, np.ptp(y)+24/mm)) if x.size else max(h, w)
    cx, cy = ((x.min()+x.max())/2, (y.min()+y.max())/2) if x.size else (w/2, h/2)
    ax = fig.add_axes([.612, .238, .358, .505], facecolor=BG)
    ax.imshow(s["t1"], origin="lower", cmap="gray", vmin=0, vmax=1.65)
    cmap = LinearSegmentedColormap.from_list(
        "density", ["#70d6ff", "#286aa9", "#222e3d", "#bf552b", "#ffcb68"])
    limit = peak or 1e-3
    im = ax.imshow(delta, origin="lower", cmap=cmap, vmin=-limit, vmax=limit,
                   interpolation="nearest", alpha=np.clip(np.abs(delta)/(.025*limit), 0, 1))
    ax.set(xlim=(cx-side/2, cx+side/2), ylim=(cy-side/2, cy+side/2))
    ax.set_axis_off()
    for x0, label in ((.05, "L"), (.95, "R")):
        ax.text(x0, .94, label, transform=ax.transAxes, ha="center", va="center",
                color=TEXT, weight="bold", fontsize=11, bbox=dict(fc=BG, ec="none", pad=3))
    span = 10 if side*mm >= 40 else 2
    end = .95
    start = end - span/(side*mm)
    ax.plot([start, end], [.05, .05], transform=ax.transAxes, color=BG, lw=5)
    ax.plot([start, end], [.05, .05], transform=ax.transAxes, color=TEXT, lw=2)
    ax.text((start+end)/2, .08, f"{span} mm", transform=ax.transAxes, color=TEXT,
            ha="center", fontsize=10, bbox=dict(fc=BG, ec="none", pad=2))
    bar = fig.colorbar(im, cax=fig.add_axes([.65, .177, .282, .016]),
                       orientation="horizontal", ticks=[-limit, 0, limit])
    bar.ax.set_xticklabels([f"−{limit:.3g}", "0", f"+{limit:.3g}"])
    bar.ax.tick_params(colors=MUTED, labelsize=12, length=0, pad=6)
    bar.outline.set_visible(False)


def figure(s):
    fig = Figure(figsize=(16, 9), dpi=120, facecolor=BG)
    FigureCanvasAgg(fig)

    def text(x, y, label, size=13, color=TEXT, bold=False, align="left"):
        fig.text(x, y, label, color=color, fontsize=size, va="center", ha=align,
                 weight="bold" if bold else "normal")

    def rule(x, y, x2, y2, color=GRID, width=1, style="-"):
        fig.add_artist(Line2D([x, x2], [y, y2], transform=fig.transFigure,
                              color=color, lw=width, ls=style))

    days, paired = s["days"], s["paired_ml"]
    mean = paired.mean(axis=0)
    text(.042, .935, "Glioma growth under patch randomization", 25, bold=True)
    text(.043, .88, f"One simulated brain   /   {len(paired)} paired draws   /   "
                      "Hybrid and randomized curves average the volumes of individual draws.", 13, MUTED)
    rule(.042, .84, .958, .84)
    rule(.599, .105, .599, .808)
    text(.043, .794, "Volume at c ≥ 0.20", 17, bold=True)
    text(.56, .794, "Day 56 values in mL", 12, MUTED, align="right")
    ax = _chart(fig, .502, days)
    for x, name, key, color, style, marker in (
            (.044, "FK", "fk_ml", TEXT, "-", "o"),
            (.186, "Hybrid", "hybrid_ml", MINT, "--", "s"),
            (.355, "Randomized", "randomized_ml", GOLD, ":", "^")):
        v = s[key]
        rule(x, .745, x+.024, .745, color, 2.4, style)
        text(x+.032, .745, f"{name}  {v[-1]:.2f}", 12, color, True)
        ax.plot(days, v, color=color, lw=2.6, ls=style, marker=marker,
                ms=7, markeredgecolor=BG, markeredgewidth=.9)
    ax.margins(y=.16)
    ax.set_ylabel("mL", color=MUTED, fontsize=12, labelpad=5)
    text(.043, .411, "Hybrid − randomized volume", 17, bold=True)
    text(.56, .411, f"Day 56 mean   {mean[-1]:+.3f} mL", 12, LILAC, True, "right")
    text(.043, .368, "Dots show paired draws, spaced for visibility. The line shows their mean.", 12, MUTED)
    ax = _chart(fig, .124, days)
    ax.axhline(0, color=MUTED, ls="--", lw=1)
    for day, values in zip(days, paired.T):
        ax.plot([day, day], [values.min(), values.max()], color="#8f74b6", lw=1.5)
    # Offset the dots in display points only so nearly identical pairs stay visible.
    for offset, curve in zip(np.linspace(-13, 13, len(paired)), paired):
        ax.scatter(days, curve, color=LILAC, s=19, edgecolor=BG, linewidth=.4,
                   transform=ax.transData + ScaledTranslation(offset/72, 0, fig.dpi_scale_trans),
                   zorder=3)
    ax.plot(days, mean, color=LILAC, lw=2.4, marker="D", ms=6, mec=BG, mfc=TEXT, zorder=4)
    ax.margins(y=.17)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3g}" if v else "0"))
    ax.set_ylabel("mL", color=MUTED, fontsize=12, labelpad=5)
    ax.set_xlabel("Simulated day", color=MUTED, fontsize=12, labelpad=6)
    text(.791, .794, "Density difference on day 56", 17, bold=True, align="center")
    text(.791, .758, f"First paired draw   /   Axial slice {s['z']}", 12, MUTED, align="center")
    _density(fig, s)
    text(.791, .104, "Hybrid − randomized density", 13, align="center")
    text(.791, .056, "Illustrative simulation only", 11, MUTED, align="center")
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
