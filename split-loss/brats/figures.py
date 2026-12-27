"""Static figures. Only the aggregate cohort graphic is suitable for the tracker."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from brats.report import METHODS,NAMES

INK="#0C2633"
SUB="#49616B"
LINE="#D4DFDF"
TEAL="#00766C"
BLUE="#3469A1"
COPPER="#A54C24"
TINT="#F0F6F5"
COLORS=[BLUE,"#745394",COPPER,TEAL]


def _label(fig,x,y,s,size=11,color=INK,bold=False,align="left"):
    fig.text(x,y,s,ha=align,va="center",fontsize=size,color=color,
             weight="bold" if bold else "normal",family="DejaVu Sans")


def _line(fig,y):
    fig.add_artist(Line2D([.044,.956],[y,y],color=LINE,linewidth=1,transform=fig.transFigure))


def cohort(s,out):
    fig=plt.figure(figsize=(14.5,8.75),facecolor="white",dpi=150)
    def label(*args):
        _label(fig,*args)
    label(.045,.941,"The same global scores can hide a misplaced boundary",23,INK,True)
    label(.045,.883,"BraTS 2023  /  20 whole-tumor masks  /  24 comparisons per mask  /  2 grid positions",13,SUB)
    _line(fig,.836)
    label(.045,.783,"A   Reflect the eroded mask",15,INK,True)
    label(.045,.735,"Cases scoring higher after reflection, out of 20",11.5,SUB)
    label(.551,.783,"B   Match the Dice score and volume",15,INK,True)
    label(.551,.735,"How often does a focal edit score above a rigid shift?",11.5,SUB)
    for x,title in [(.218,"Centered"),(.378,"Offset")]:
        label(x,.670,title,11,INK,True,"center")
    label(.551,.670,"Focal edit scores higher",11,INK,True)
    label(.954,.670,"95% interval",11,INK,True,"right")
    ys=[.595,.49,.385,.28]
    lx,rx=.552,.822
    for v in [0,.25,.5,.75,1]:
        a=lx+v*(rx-lx)
        fig.add_artist(Line2D([a,a],[.237,.636],color="#97ACAD" if v==.5 else LINE,
                              lw=1,ls="--" if v==.5 else "-",transform=fig.transFigure))
        label(a,.207,f"{v:.0%}",10,SUB,False,"center")
    for name,key,color,y in zip(NAMES,METHODS,COLORS,ys):
        m=s["methods"][key]
        label(.045,y,name,12,color,True)
        for cx,metric in [(.218,"erosion_reflection_higher"),(.378,"erosion_reflection_offset_higher")]:
            num=m[metric]
            x0=cx-.05
            for i in range(20):
                fig.add_artist(Rectangle((x0+(i%10)*.0087,y+.002-(i//10)*.017),.0068,.0128,
                                         transform=fig.transFigure,facecolor=color if i<num else "#E1E9E9",lw=0))
            label(cx+.045,y,f"{num}",13,color,True)
        f=m["matched_focal_higher"]
        def pos(k):
            return lx+f[k]*(rx-lx)
        fig.add_artist(Line2D([pos("low"),pos("high")],[y,y],color=color,lw=3,
                              solid_capstyle="round",transform=fig.transFigure))
        fig.add_artist(Line2D([pos("mean")],[y],marker="o",mec="white",mew=1,
                              color=color,ms=10,transform=fig.transFigure))
        label(.953,y,f"{100*f['mean']:.1f}  [{100*f['low']:.1f}, {100*f['high']:.1f}]%",10.7,color,True,"right")
    label(.045,.204,"Each filled square represents one case with an increase.",10.2,SUB)
    _line(fig,.157)
    label(.045,.108,"The centered grid makes reflection a permutation of box areas. Offsetting the grid breaks that symmetry.",12.2,INK,True)
    label(.045,.058,"Matched edits use 3 axes × 3 shift distances × 2 grids per subject. Intervals resample 20 subjects. Higher sensitivity need not mean better segmentation.",10.3,SUB)
    fig.savefig(out/"cohort.png",dpi=170)
    plt.close(fig)


def example(data,idx,out,representative=False):
    """One private example, fixed slab per matched pair. No subject IDs in graphics."""
    z=np.load(out/f"example_{idx:02d}.npz")
    def field(name):
        return np.unpackbits(z[name]).reshape(192,192,192).astype(bool)
    g=field("ref")
    names=["erode","erode_mirror","shift_LR_2","focal_LR_2"]
    titles=["Erode 2 mm","Erode, then reflect","Shift 2 mm","Focal bump and dent"]
    fig=plt.figure(figsize=(15,10.5),dpi=140,facecolor="white")
    def label(*args):
        _label(fig,*args)
    label(.043,.948,"Where the surface changed",24,INK,True)
    label(.043,.894,f"BraTS whole tumor  /  Example {idx:02d} of 20  /  Centered grid",12.5,SUB)
    for x,c,lbl in [(.600,"#A6BCBE","Both"),(.688,"#CE572B","Removed"),(.81,"#4A54A3","Added")]:
        fig.add_artist(Rectangle((x,.888),.011,.016,transform=fig.transFigure,facecolor=c,lw=0))
        label(x+.016,.895,lbl,10.8,SUB)
    _line(fig,.859)
    cmap=LinearSegmentedColormap.from_list("heat",["#F3F6F3","#FCE4A7","#F5A040","#D14823","#740F30"])
    centers=[.194,.407,.653,.866]
    label(.3005,.826,"A    Identical global losses",14,INK,True,"center")
    label(.7595,.826,"B    Identical Dice and volume",14,INK,True,"center")
    label(.040,.662,"Mask",11,INK,True)
    label(.040,.637,"slice",11,INK,True)
    label(.040,.440,"Local",11,INK,True)
    label(.040,.415,"loss",11,INK,True)
    for pair in range(2):
        fields=[field(name) for name in names[pair*2:pair*2+2]]
        # Within each pair, the same plane shows the most changed voxels combined.
        plane=int(np.argmax(sum((p^g).sum((1,2)) for p in fields)))
        heat=[z[name+"_heat"][plane//6] for name in names[pair*2:pair*2+2]]
        peak=max(h.max() for h in heat)
        union=np.argwhere(g[plane]|fields[0][plane]|fields[1][plane])
        mid=(union.min(0)+union.max(0))/2
        half=max(30,np.ceil(np.ptp(union,axis=0).max()/2)+8)
        for j,(p,h) in enumerate(zip(fields,heat)):
            i=2*pair+j
            x=centers[i]
            label(x,.782,titles[i],11.5,SUB,True,"center")
            a=g[plane]; b=p[plane]
            rgb=np.zeros(a.shape+(3,))
            rgb[:]=to_rgb("#F3F6F3")
            rgb[a&b]=to_rgb("#A6BCBE")
            rgb[a&~b]=to_rgb("#CE572B")
            rgb[b&~a]=to_rgb("#4A54A3")
            for y,mode in [(.554,"mask"),(.344,"heat")]:
                ax=fig.add_axes([x-.098,y,.196,.20])
                if mode=="mask":
                    ax.imshow(rgb,interpolation="nearest")
                else:
                    ax.imshow(h,interpolation="nearest",extent=(-.5,191.5,191.5,-.5),
                              cmap=cmap,vmin=0,vmax=peak)
                    ax.contour(a.astype(float),levels=[.5],colors=[INK],linewidths=.85)
                    ax.contour(b.astype(float),levels=[.5],colors=[INK],linewidths=.8,linestyles="--")
                ax.set(xlim=(mid[1]-half,mid[1]+half),ylim=(mid[0]+half,mid[0]-half))
                ax.axis("off")
            r=data[idx,0,names[i]]
            for y,k in zip([.300,.258,.216,.174],["dice","count","moments","split"]):
                num=r[k]
                label(x,y,f"{num:.4f}" if k=="dice" else f"{num:.4g}",12,
                      TEAL if k=="split" else INK,k=="split","center")
        ax=fig.add_axes([centers[2*pair]-.036,.331,.285,.005])
        ax.imshow(np.linspace(0,1,256)[None,:],aspect="auto",cmap=cmap)
        ax.axis("off")
        label(centers[2*pair]-.047,.334,"0",8.5,SUB,False,"right")
        label(centers[2*pair]+.259,.334,f"{peak:.3g}",8.5,SUB)
    for y,k in zip([.300,.258,.216,.174],["Dice","Count","Moments","Local split"]):
        label(.040,y,k,11,TEAL if k=="Local split" else INK,True)
    _line(fig,.139)
    label(.043,.098,"Heat shows the 6 → 3 mm contribution in the slab containing each slice. The two maps in a pair share one color scale.",11.3,INK,True)
    label(.043,.056,"Solid outline = reference. Dashed outline = perturbed mask. Values use all six levels across the full 3D volume. The slice and zoom are fixed within each pair.",10.2,SUB)
    target=out/"panels"/f"panel_{idx:02d}.png"
    fig.savefig(target,dpi=175)
    if representative:
        (out/"example.png").write_bytes(target.read_bytes())
    plt.close(fig)
