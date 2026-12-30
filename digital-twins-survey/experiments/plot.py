"""Vector figures with rasterized simulated fields. Inputs are generated in simulate.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, GRID = "#163342", "#486272", "#D5E0E2"
BLUE, TEAL, ORANGE = "#285A88", "#087569", "#B94C2A"
COLORS = ["#EEB05F", "#37C2BA", "#CB99F6"]
CMAP = LinearSegmentedColormap.from_list(
    "concentration", ["#203C53", "#28677A", "#2B9A95", "#90CBB0", "#F8E498"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 9.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titleweight": "bold",
    "axes.titlesize": 10, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})


def export(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name+".pdf"), dpi=350, bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def show(ax, d, u, step=1, plain=False):
    """Render a full mathematical domain on a white page; no generated patient images."""
    rgb = CMAP(np.clip(u, 0, 1))[:,:,:3]
    if plain:
        rgb = np.broadcast_to(np.array(to_rgb("#233F51")), rgb.shape).copy()
    rgb[d == 0] = to_rgb("#FAFBFC")
    if plain:
        rgb[d == .055] *= .83
    ax.imshow(rgb, interpolation="nearest", origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.plot([2, 2+10/step], [1.8, 1.8], color=INK, linewidth=1.6, solid_capstyle="butt")
    ax.set(xlim=(-.5, d.shape[1]-.5), ylim=(-.5, d.shape[0]-.5))


def clocks(fields):
    d, a, b, p, q = fields
    fig, grid = plt.subplots(2, 4, figsize=(7.8, 3.78), gridspec_kw={"hspace":.04,"wspace":.035})
    fig.subplots_adjust(left=.061,right=.985,bottom=.18,top=.847)
    for row in range(2):
        def plane(array):
            return array[len(array)//2] if row == 0 else array[:,array.shape[1]//2,:]
        for col, field in enumerate((a,b,p,q)):
            ax = grid[row,col]
            show(ax, plane(d), plane(field), step=2)
            ax.contour(plane(field),levels=[.5],colors="white",linewidths=.85)
            if row == 0:
                rate = r"$D,\rho$" if col%2 == 0 else r"$2D,2\rho$"
                vol = (field>=.5).sum()*.008
                ax.set_title(f"{rate}   ·   {vol:.2f} mL", fontsize=9.1, pad=4)
            if col == 0:
                ax.set_ylabel(["Axial", "Coronal"][row],fontweight="bold",labelpad=5)
    for x, label in ((.287,"A   Matched baseline"),(.755,"B   Forty days later")):
        fig.text(x,.973,label,ha="center",va="top",size=11,weight="bold")
    extent = [.28, .10, .45, .029]
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=CMAP),
                      cax=fig.add_axes(extent), orientation="horizontal", ticks=[0,.25,.5,.75,1])
    cb.ax.tick_params(labelsize=8, pad=2)
    fig.text(.255,.112,"Cell fraction",ha="right",va="center",size=9.5)
    fig.text(.76,.112,"Scale bars 10 mm",ha="left",va="center",size=9.5)
    export(fig, "exp-clock")


def thresholds(rows, fields):
    d, a, truth, *forecasts = fields
    fig, axs = plt.subplots(1,3,figsize=(8.0,2.95),
                            gridspec_kw={"width_ratios":[1.,1.,1.05]})
    fig.subplots_adjust(left=.005,right=.98,bottom=.245,top=.865,wspace=.148)
    for k,title in enumerate(["A   Initial contours","B   Day 40 contours","C   Day 40 area error"]):
        axs[k].set_title(title,pad=8,loc="left")
    for ax in axs[:2]:
        show(ax,d,np.zeros_like(d),plain=True)
    for index,(cutoff,pred,color) in enumerate(zip((.3,.5,.7),forecasts,COLORS)):
        ls = ("solid","dashed","dotted")[index]
        axs[0].contour(a, levels=[cutoff],colors=color,linewidths=1.4,linestyles=ls)
        axs[1].contour(pred,levels=[.5],colors=color,linewidths=1.4,linestyles=ls)
        noiseless = [r["bias_pct"] for r in rows if r["cutoff"]==cutoff and not r["noise_sd"]][0]
        noisy = [r["bias_pct"] for r in rows if r["cutoff"]==cutoff and r["noise_sd"]]
        ax = axs[2]
        ax.vlines(index+.075,min(noisy),max(noisy),color=INK,linewidth=1,zorder=2)
        ax.scatter(index+.075,np.mean(noisy),s=43,facecolor=color,edgecolor=INK,lw=.8,zorder=3)
        ax.scatter(index-.075,noiseless,s=29,facecolor=INK,edgecolor="none",marker="D",zorder=4)
    axs[1].contour(truth,levels=[.5],colors="white",linewidths=1.05)
    axs[2].set(xticks=[0,1,2],xticklabels=["0.30","0.50","0.70"],xlim=(-.43,2.43),
               xlabel="Initial cutoff",yticks=[-40,-20,0,20],yticklabels=["−40%","−20%","0%","+20%"])
    axs[2].tick_params(labelsize=8.5)
    axs[2].spines[:].set_visible(False)
    axs[2].grid(axis="y",color=GRID,linewidth=.7,zorder=0)
    axs[2].axhline(0,color=MUTED,lw=.75)
    for i, name in enumerate(("0.30","0.50","0.70")):
        fig.add_artist(Line2D([.028+.128*i,.066+.128*i],[.122,.122],lw=2.2,
                       color=COLORS[i],ls=("solid","dashed","dotted")[i],transform=fig.transFigure))
        fig.text(.074+.128*i,.122,name,va="center",fontsize=9)
    fig.text(.028,.03,"White line in B = true contour    ·    Scale bars 10 mm",size=8.4)
    fig.text(.779,.027,"◆  Clean       ●  Noisy, mean and range",fontsize=8.3,ha="center")
    export(fig, "exp-threshold")


def inference(summary,effects):
    fig, (a,b) = plt.subplots(1,2,figsize=(7.85,3.54), gridspec_kw={"width_ratios":[1.28,1]})
    fig.subplots_adjust(left=.129,right=.987,bottom=.218,top=.87,wspace=.26)
    a.set_title("A   Paired change in volume error",loc="left",pad=9)
    b.set_title("B   Log-speed interval coverage",loc="left",pad=9)
    pairs = ["B-A","C-B","D-B","E-B","F-B","G-F"]
    a.axvline(0,color=MUTED,lw=1)
    for i,pair in enumerate(pairs):
        row = next(r for r in effects if r["config"]=="reference" and r["metric"]=="volume"
                   and r["pair"]==pair)
        v,lo,hi = row["delta"],row["lower"],row["upper"]
        color = ORANGE if v > 0 else TEAL
        a.plot([lo,hi],[i,i],color=color,lw=1.6)
        a.plot([lo,hi],[i,i],color=color,marker="|",ms=6,lw=0)
        a.scatter(v,i,s=29,color=color,zorder=3)
        a.text(max(hi+1.9,1.3) if -6<v<0 else hi+1.9 if v<0 else lo-1.9,i,f"{v:+.1f}".replace("-","−"),
               ha="left" if v<0 else "right",va="center",color=color,size=8.7,weight="bold")
    a.set(yticks=np.arange(len(pairs)),yticklabels=[s.replace("-"," − ") for s in pairs],
          xlabel="Difference in mean error (percentage points)", xlim=(-28,28),
          xticks=[-20,-10,0,10,20],ylim=(len(pairs)-.5,-.5))
    a.set_xlabel(a.get_xlabel(),size=8.9,labelpad=7)
    b.axvline(90,color=MUTED,lw=1.0,ls=(0,(3,3)))
    ref = [r for r in summary if r["config"]=="reference"]
    biased = [r for r in summary if r["config"]=="proxy_bias"]
    for i,(r,s) in enumerate(zip(ref,biased)):
        b.plot([r["cover"],s["cover"]],[i,i],lw=1.3,color=GRID,zorder=1)
        b.scatter(r["cover"],i,s=35,facecolor=BLUE,edgecolor=BLUE,zorder=2)
        if r["arm"] in "CDEG":
            b.scatter(s["cover"],i,s=36,marker="D",facecolor="white",edgecolor=ORANGE,
                      lw=1.2,zorder=3)
    b.set(yticks=np.arange(len(ref)),yticklabels=[r["arm"] for r in ref],
          xticks=[20,40,60,80,100],xlim=(16,104),ylim=(len(ref)-.5,-.5))
    b.set_xlabel("Coverage of nominal 90% interval (%)",size=8.9,labelpad=7)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(axis="y",color="#E9EEEF",lw=.8)
        ax.set_axisbelow(True)
    fig.text(.129,.025,"Whiskers show paired 95% bootstrap intervals",size=8.5,color=MUTED)
    for x, color, marker, name in ((.629,BLUE,"o","Reference"),(.8,ORANGE,"D","Proxy bias +0.25")):
        fig.add_artist(Line2D([x],[.036],marker=marker,color=color,markerfacecolor=(
              "white" if marker=="D" else color),ms=5.8,transform=fig.transFigure))
        fig.text(x+.016,.036,name,va="center",size=8.6)
    export(fig, "exp-ablation")
