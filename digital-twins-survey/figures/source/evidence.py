"""Generate the evidence map and proxy sensitivity forest plot from the archived CSVs.

Run with the same Python environment as experiments/simulate.py. No network access.
"""
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
NAVY, TEAL, ORANGE = "#12304A", "#006B70", "#BC522E"
GRAY, RULE = "#476377", "#CFDEE3"
WIDTH = 164*72/25.4
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "font.size": 8.5, "text.color": NAVY,
                     "axes.unicode_minus": True, "pdf.compression": 9})


def read(source):
    with (ROOT / source).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def page(height):
    """Use typographic point coordinates at the target publication width."""
    fig = plt.figure(figsize=(WIDTH/72, height/72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, label, size=8.5, color=NAVY, bold=False, align="left"):
    return ax.text(x, y, label, color=color, fontsize=size,
                   ha=align, va="center", weight="bold" if bold else "normal")


def line(ax, x0, y0, x1, y1, color=RULE, lw=.5):
    ax.plot((x0, x1), (y0, y1), color=color, linewidth=lw,
            solid_capstyle="butt", zorder=1)


def save(fig, name):
    fig.savefig(OUT / (name+".pdf"), metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def evidence():
    data = read("literature/evidence.csv")
    essays = Counter((item["design_code"], item["role"]) for item in data)
    roles = ("core", "enabling", "contextual")
    designs = {
        "E0": "Theory",
        "E1": "Numerical simulation",
        "E2": "Preclinical evaluation",
        "E3": "Retrospective human analysis",
        "E4": "External or temporal holdout",
        "E5": "Prospective observation",
        "E6": "Intervention",
        "NA": "Design unassigned",
    }
    assert len({r["key"] for r in data}) == len(data), "Source keys must be distinct"
    assert all(k in designs and role in roles for k, role in essays)
    totals = [sum(essays[k, role] for role in roles) for k in designs]
    role_counts = [sum(essays[k, role] for k in designs) for role in roles]
    assert sum(totals) == sum(role_counts) == len(data)
    ramp = LinearSegmentedColormap.from_list("teal_counts",["#EAF6F5","#7BBDC0",TEAL])
    fig,ax = page(222)
    centres = [195,259,323]
    text(ax,3,11,"Design of the focal analysis",9,bold=True)
    for x, role in zip(centres,roles):
        text(ax,x,11,role.title(),8.6,bold=True,align="center")
    text(ax,365,11,"All sources",8.6,bold=True)
    line(ax,2,22,WIDTH-2,22,color=NAVY,lw=.75)
    for i, (k, name) in enumerate(designs.items()):
        y = 35+20.5*i
        text(ax,3,y,k,8.3,TEAL,bold=True)
        text(ax,25,y,name,8.2)
        for x,role in zip(centres, roles):
            n = essays[k, role]
            rel = n/max(essays.values())
            color = ramp(rel) if n else "#F2F5F7"
            ax.add_patch(Rectangle((x-30.8,y-9.15),61.6,18.3,facecolor=color,lw=0))
            text(ax,x,y,str(n),9.2,"white" if rel>.65 else NAVY if n else "#687E8C",
                 bold=n>0,align="center")
        text(ax,378,y,str(totals[i]),8.9,NAVY,bold=True,align="right")
        line(ax,386,y,WIDTH-3,y,"#EDF2F4",4)
        line(ax,386,y,386+(WIDTH-389)*totals[i]/max(totals),y,NAVY,4)
        if i < len(designs)-1:
            line(ax,3,y+10.25,158,y+10.25,lw=.36)
    line(ax,2,191,WIDTH-2,191,color=NAVY,lw=.75)
    text(ax,3,205,"Total sources",9,bold=True)
    for x,value in zip(centres,role_counts):
        text(ax,x,205,str(value),9.6,TEAL,bold=True,align="center")
    text(ax,379,205,str(len(data)),9.6,NAVY,bold=True,align="right")
    save(fig,"evidence")


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def effect_plot():
    rows = read("experiments/contrasts.csv")
    pairs = ("C-B", "G-F")
    experiments = [
        ("reference","Reference","Matched model"),
        ("radius_noise","Radius noise","SD of 1 mm"),
        ("future_drift","Future drift","Log-speed SD of 0.25"),
        ("proxy_bias","Proxy bias","Offset of +0.25"),
    ]
    data = {(r["config"],r["pair"]):tuple(float(r[k]) for k in ("delta","lower","upper"))
            for r in rows if r["metric"]=="volume" and r["pair"] in pairs}
    assert len(data) == 2*len(experiments)
    fig,ax = page(230)
    def x(v):
        return 116+(v+15)*220/18
    def mark(u,v,pair):
        color = NAVY if pair==pairs[0] else TEAL
        ax.plot(u,v,marker="s" if pair==pairs[0] else "o", ms=5.1,
                lw=0,markeredgewidth=1.15,markeredgecolor=color,
                markerfacecolor="white" if pair==pairs[0] else color,
                zorder=3)
    mark(6.5,10,pairs[0])
    text(ax,15,10,"One radius plus assay (C − B)",8.65,NAVY,bold=True)
    mark(189,10,pairs[1])
    text(ax,198,10,"Two radii plus assay (G − F)",8.65,TEAL,bold=True)
    text(ax,3,30,"Condition",8.5,bold=True)
    text(ax,(x(-15)+x(3))/2,30,"Change in volume error",8.5,bold=True,align="center")
    text(ax,404,30,"Estimate  [95% CI]",8.5,bold=True,align="center")
    line(ax,2,39,WIDTH-2,39,color=NAVY,lw=.75)
    ax.add_patch(Rectangle((2,150),WIDTH-4,37,fc="#FDF2EA",lw=0,zorder=0))
    for tick in range(-15,4,3):
        line(ax,x(tick),39,x(tick),187,color=MUTED_ZERO if tick==0 else RULE,
             lw=1.05 if tick==0 else .45)
        text(ax,x(tick),196.5,str(tick).replace("-","−"),8.2,GRAY,align="center")
    for i,(key,title,descriptor) in enumerate(experiments):
        mid = 57.5+37*i
        accent = ORANGE if key=="proxy_bias" else NAVY
        text(ax,3,mid-6.5,title,8.65,accent,bold=True)
        text(ax,3,mid+6.5,descriptor,7.8,GRAY)
        for j,pair in enumerate(pairs):
            y=mid+(-6.5 if j==0 else 6.5)
            v,lo,hi = data[key,pair]
            assert -15 <= lo <= v <= hi <= 3
            color = NAVY if j==0 else TEAL
            line(ax,x(lo),y,x(hi),y,color,1.3)
            for lim in (lo,hi):
                line(ax,x(lim),y-2.7,x(lim),y+2.7,color,.92)
            mark(x(v),y,pair)
            text(ax,378,y,signed(v),8.35,ORANGE if lo>0 else color,
                 bold=True,align="right")
            text(ax,460.5,y,f"[{signed(lo)}, {signed(hi)}]",8.05,GRAY,align="right")
        line(ax,2,mid+18.5,WIDTH-2,mid+18.5,lw=.45)
    text(ax,(x(-15)+x(3))/2,214,"Mean absolute percentage error difference (percentage points)",
         8.55,align="center")
    save(fig,"ablation-map")


MUTED_ZERO = "#718B98"
if __name__ == "__main__":
    evidence()
    effect_plot()
