"""Make a publication-size figure from the actual experiment outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
import numpy as np
from scipy import ndimage as ndi

OUT = Path("results")
INK, SUB, LINE = "#0D2732", "#42606A", "#D7E1DF"
TEAL, AMBER, BLUE = "#007A71", "#B24B17", "#325F96"


def shaded_surface(volume, color, width=520):
    """Orthographic view from positive z. Shade the front isosurface at 0.5."""
    # Smooth the normals and the display surface only. No effect on the loss.
    v = ndi.gaussian_filter(volume, sigma=1.0)
    inside = v >= .5
    k = (len(v)-1-inside[::-1].argmax(axis=0)).clip(0, len(v)-2)
    y, x = np.indices(k.shape)
    low, high = v[k,y,x], v[k+1,y,x]
    frac = ((low-.5)/np.maximum(1e-8, low-high)).clip(0,1)
    # Interpolate normals on the subvoxel surface. Extend into the background
    # at silhouettes before resampling to prevent a false rim.
    zyx = np.stack((k+frac, y, x))
    normals = np.stack([-ndi.map_coordinates(g,zyx,order=1) for g in np.gradient(v)],-1)
    mask = inside.any(axis=0)
    edge = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    normals = normals[tuple(edge)]
    coords = np.linspace(5.5,89.5,width)
    q = np.stack(np.meshgrid(coords,coords,indexing="ij"))
    n = np.stack([ndi.map_coordinates(normals[:,:,i],q,order=3) for i in range(3)],-1)
    n /= np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
    light = np.array([.74,-.56,-.37])
    half = light+[1,0,0]
    half /= np.linalg.norm(half)
    bright = np.maximum(0,(n@light))[:,:,None]
    spec = np.maximum(0,(n@half))[:,:,None]**24
    rim = (1-n[:,:,0:1].clip(0,1))**3
    rgb = np.array(to_rgb(color))*(.44+.59*bright) + .17*bright**2 + .20*spec + .08*rim
    val = ndi.map_coordinates(v.max(axis=0),q,order=3)
    alpha = np.clip((val-.5)*16+.5,0,1)[:,:,None]
    return np.clip(rgb*alpha + (1-alpha),0,1)


def figure():
    data = np.load(OUT/"fields.npz")
    stats = json.loads((OUT/"report.json").read_text())
    m = stats["cases"]["mirror"]
    p,g = data["mirror_p"],data["mirror_g"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                                        "text.color":INK,"axes.labelcolor":SUB,
                                        "xtick.color":SUB,"ytick.color":SUB})
    fig = plt.figure(figsize=(14,10),dpi=160,facecolor="white")
    def label(x,y,s,size=12,color=INK,weight="normal",ha="left"):
        fig.text(x,y,s,ha=ha,va="center",color=color,fontsize=size,weight=weight)
    def rule(y):
        fig.add_artist(Line2D([.052,.948],[y,y],color=LINE,lw=1,transform=fig.transFigure))
    label(.052,.95,"Mirroring preserves global box counts and moments",24,weight="bold")
    label(.052,.902,f"One synthetic 96³ tumor at 1 mm spacing     /     Dice {m['dice']:.3f}     /     Global losses < 10⁻²⁸     /     Local split loss {m['split']:.4f}",13,SUB)
    rule(.873)
    for center, title, vol, color, shade in [(.188,"Reference",g,TEAL,"#07998F"),
                                            (.477,"Mirrored prediction",p,AMBER,"#D86B32")]:
        label(center,.835,title,14,color,"bold","center")
        ax = fig.add_axes([center-.129,.467,.258,.36])
        ax.imshow(shaded_surface(vol,shade))
        ax.axis("off")
    label(.793,.835,"Where the split loss responds",14,INK,"bold","center")
    ax = fig.add_axes([.668,.502,.25,.304])
    cmap = LinearSegmentedColormap.from_list("heat",["#F3F4EE","#FEE4A4","#FFAC46","#E2571C","#7A1522"])
    h = data["mirror_4"].sum(0)
    h = 100*h/h.sum()
    im = ax.imshow(h,extent=(-48,48,48,-48),interpolation="nearest",cmap=cmap,vmin=0)
    for f, c, style in [(g,TEAL,"solid"),(p,AMBER,"dashed")]:
        ax.contour(np.arange(96)-47.5,np.arange(96)-47.5,f.max(axis=0),levels=[.5],
                   colors=[c],linewidths=1.6,linestyles=style)
    ax.set(xlim=(-42,42),ylim=(42,-42))
    ax.axis("off")
    bar = fig.colorbar(im,cax=fig.add_axes([.699,.482,.188,.009]),orientation="horizontal",
                       ticks=[0,1,2,3,4],format="%d%%")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,length=0,pad=3)
    label(.793,.436,"Share of the 6 → 3 mm loss, summed over depth",10,SUB,ha="center")
    label(.329,.436,"Same view and scale  ·  Display surfaces smoothed by 1 mm",10,SUB,ha="center")
    rule(.406)
    label(.052,.363,"Global losses vanish at both ends",15,weight="bold")
    label(.545,.363,"Where gradient descent ends",15,weight="bold")
    label(.052,.329,"Each curve is divided by its own peak along the path.",11,SUB)
    label(.545,.329,"Both fits start at 10% reference and 90% mirror.",11,SUB)
    a = fig.add_axes([.09,.128,.362,.165])
    b = fig.add_axes([.578,.128,.36,.165])
    for ax in (a,b):
        ax.set_ylim(-.045,1.065)
        ax.set_yticks([0,.5,1],["0","0.5","1"])
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.grid(axis="y",color=LINE,linewidth=.9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    path = np.genfromtxt(OUT/"path.csv",delimiter=",",names=True)
    for key,c,ls,name in [("count",AMBER,":","Count"),("moments",BLUE,"--","Moments"),
                           ("split",TEAL,"-","Local split")]:
        a.plot(path["alpha"],path[key]/path[key].max(),color=c,linestyle=ls,lw=2.6,label=name)
    a.set_xticks([0,.25,.5,.75,1],["Mirror","25%","50%","75%","Reference"])
    a.set_xlim(-.02,1.02)
    a.legend(frameon=False, loc="upper center",bbox_to_anchor=(.50,-.213),
             ncol=3,fontsize=10,columnspacing=1.6)
    with (OUT/"optimization.csv").open() as f:
        rows = list(csv.DictReader(f))
    for key,c,ls,name in [("global",BLUE,"--","Count + moments"),("split",TEAL,"-","Local split")]:
        trace = [r for r in rows if r["method"]==key]
        b.plot([int(r["step"]) for r in trace],[float(r["alpha"]) for r in trace],
               color=c,linestyle=ls,lw=2.6,label=name)
    b.set_yticks([0,.5,1],["0%","50%","100%"])
    b.set_xticks(range(0,26,5))
    b.set_xlim(-.3,25.3)
    b.text(1,.78,"Reference fraction",color=SUB,fontsize=10)
    b.text(24.8,.13,"Adam step",ha="right",color=SUB,fontsize=10)
    b.legend(frameon=False, loc="upper center",bbox_to_anchor=(.50,-.213),
             ncol=2,fontsize=10,columnspacing=1.6)
    label(.052,.027,"Controlled blend of two known probability fields. Only the mixing weight is learned. No segmentation network was trained.",10,SUB)
    fig.savefig(OUT/"mirror-study.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    figure()
