"""Make a private, offline surface atlas and a paired cohort figure."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D

from cv.data import folds
from cv.report import _describe
from boundary.evaluate import ARMS, ROOT, read_mask, summarize
from boundary.roughness import roughness, roughness_error

NAMES=("Dice + boundary","+ Counts & moments","+ Unified split")
COLORS=("#405472","#B45118","#00756C")
INK,SUB,RULE="#0F2835","#495F6B","#CFDBDF"
BG="#0D1D2B"
BG_RGB=np.array([13,29,43])/255


def largest(mask):
    """26-connected, first component in scan order on a tie."""
    if not mask.any():
        return mask
    roi=ndi.find_objects(mask,max_label=1)[0]
    labels,n=ndi.label(mask[roi],structure=np.ones((3,3,3),bool))
    out=np.zeros_like(mask)
    out[roi]=labels==(1+np.bincount(labels.ravel())[1:].argmax())
    return out


def summarize_core(rows):
    by_key={(r["fold"],r["arm"],r["index"]):r["core_error"] for r in rows}
    x={arm:np.array([[by_key[k,arm,i] for i in hold]
                     for k,(_,hold) in enumerate(folds(),1)],float) for arm in ARMS}
    return {**{a:_describe(x[a]) for a in ARMS},
            **{"split_minus_"+a:_describe(x["split"]-x[a],-1) for a in ARMS[:2]}}


def render(mask, bounds, width=320):
    """Orthographic view of the positive-z surface with a local fullness tint.

    The near crossing of the 0.5 isosurface after 0.8 mm Gaussian display
    smoothing determines depth. At that location, show the 4 mm Gaussian
    average of the binary mask. This is a local cue, not the global score.
    """
    y0,y1,x0,x1=bounds
    bg=np.broadcast_to(BG_RGB,(width,width,3)).copy()
    if not mask.any():
        return bg
    # Crop with enough context for the 4 mm Gaussian and a background halo.
    zz,yy,xx=ndi.find_objects(mask,max_label=1)[0]
    ys=max(0,int(y0)-18)
    xs=max(0,int(x0)-18)
    v=mask[zz,ys:int(y1)+19,xs:int(x1)+19]
    if not v.any():
        return bg
    v=np.pad(v,3).astype(np.float32)
    sm=ndi.gaussian_filter(v,.8,mode="constant")
    # Interpolate just the two depth samples around the front crossing.
    k=(sm.shape[0]-1-(sm[::-1]>=.5).argmax(0)).clip(0,sm.shape[0]-2)
    y,x=np.indices(k.shape)
    low,high=sm[k,y,x],sm[k+1,y,x]
    frac=((low-.5)/np.maximum(1e-8,low-high)).clip(0,1)
    zyx=np.stack((k+frac,y,x))
    normals=np.stack([-ndi.map_coordinates(np.gradient(sm,axis=i),zyx,order=1)
                      for i in range(3)],-1)
    fullness=ndi.map_coordinates(ndi.gaussian_filter(v,4.,mode="constant"),zyx,order=1)
    visible=(sm.max(0)>=.5)
    if not visible.any():
        return bg
    nearest=tuple(ndi.distance_transform_edt(~visible,return_distances=False,return_indices=True))
    q=np.stack(np.meshgrid(np.linspace(y0-ys+3,y1-ys+3,width),
                           np.linspace(x0-xs+3,x1-xs+3,width),indexing="ij"))
    def expand(a):
        return ndi.map_coordinates(a[nearest],q,order=1,mode="nearest")
    n=np.stack([expand(normals[:,:,j]) for j in range(3)],-1)
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
    d=np.clip((expand(fullness)-.5)/.28,-1,1)[:,:,None]
    neutral=np.array([.76,.86,.88])
    tone=np.where(d<0,np.array([1.,.53,.17]),np.array([.10,.71,.83]))
    rgb=neutral*(1-abs(d))+tone*abs(d)
    light=np.array([.74,-.56,-.37])
    half=light+[1,0,0]
    half/=np.linalg.norm(half)
    diffuse=np.maximum(0,n@light)[:,:,None]
    spec=np.maximum(0,n@half)[:,:,None]**24
    rgb=rgb*(.37+.66*diffuse)+.14*spec
    alpha=np.clip((ndi.map_coordinates(sm.max(0),q,order=1)-.5)*12+.5,0,1)[:,:,None]
    return np.clip(rgb*alpha+bg*(1-alpha),0,1)


def panels(sample):
    fold,i,entries=sample
    g=np.load(ROOT/f"target_{i:02d}.npy")
    _,y,x=ndi.find_objects(g,max_label=1)[0]
    cy,cx=(y.start+y.stop-1)/2,(x.start+x.stop-1)/2
    radius=max(y.stop-y.start,x.stop-x.start)/2+13
    bounds=(cy-radius,cy+radius,cx-radius,cx+radius)
    ref=roughness(largest(g))
    imgs=[render(g,bounds)]
    for arm in ARMS:
        p=read_mask(ROOT,fold,arm,i)
        entries[arm]["core_error"]=roughness_error(roughness(largest(p)),ref)
        imgs.append(render(p,bounds))
    return dict(fold=fold,index=i,images=imgs,entries=entries,side=2*radius)


def label(fig,x,y,s,size=12,color=INK,bold=False,ha="left"):
    fig.text(x,y,s,ha=ha,va="center",color=color,fontsize=size,
             weight="bold" if bold else "normal")


def canvas(w,h,background="white"):
    fig=Figure(figsize=(w,h),dpi=140,facecolor=background)
    FigureCanvasAgg(fig)
    return fig


def plate(cases,selected,path):
    fig=canvas(14,10.8,BG)
    white,mute="#F0F6FA","#B6C7D6"
    label(fig,.036,.955,"How much surface detail survives segmentation?",22,white,True)
    label(fig,.036,.91,"Three reference roughness ranks among 20 gliomas   /   Matched view and scale within each row",12,mute)
    for j,title in enumerate(["Reference",*NAMES]):
        label(fig,.174+j*.23,.857,title,13,white,True,"center")
    for n,idx in enumerate(selected):
        c=cases[idx]
        y=.606-.254*n
        label(fig,.022,y+.119,f"{idx+1:02d}",12,mute,True)
        for j,img in enumerate(c["images"]):
            center=.174+.23*j
            ax=fig.add_axes((center-.108,y+.019,.216,.213))
            ax.imshow(img)
            ax.axis("off")
            v=c["entries"][ARMS[j-1 if j else 0]]
            r=v["roughness"] if j else v["ref_roughness"]
            text=f"R  {r:.1f}%" if r is not None else "Empty mask"
            if j and r is not None:
                text+=f"    Error  {v['rough_error']:.1f} pp"
            label(fig,center,y+.005,text,11,white,False,"center")
    label(fig,.038,.057,"Protrusion",11,"#FFAF65",True)
    label(fig,.147,.057,"Recess",11,"#50D5EB",True)
    label(fig,.235,.057,"Color indicates local 4 mm fullness. The roughness error compares both smoothing scales.",11,mute)
    label(fig,.038,.027,"Native 1 mm masks viewed from +z. Reference-centered views can hide distant components. All components enter the scores.",10,mute)
    fig.savefig(path,dpi=150)


def chart(rows,stats,cores,path):
    fig=canvas(14,9.3)
    label(fig,.05,.947,"How closely do the predictions match surface roughness?",22,INK,True)
    label(fig,.05,.898,"BraTS 2023 gliomas   /   20 development patients   /   Five paired folds   /   Whole tumor at 1 mm",12,SUB)
    extent=max([r[k] or 0 for r in rows for k in ("ref_roughness","roughness")])
    top=int(np.ceil((extent+1)/5)*5)
    for j,(a,name,col) in enumerate(zip(ARMS,NAMES,COLORS)):
        data=[r for r in rows if r["arm"]==a and not r["empty"]]
        st=stats["arms"][a]
        x=.072+.317*j
        label(fig,x+.122,.832,name,15,col,True,"center")
        ax=fig.add_axes([x,.445,.246,.351])
        ax.set_aspect("equal",adjustable="box")
        ax.set_xlim(0,top)
        ax.set_ylim(0,top)
        ticks=np.arange(0,top+1,10 if top<=60 else 20)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(length=0,pad=6,colors=SUB,labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(color="#E3E9EB",linewidth=.75)
        ax.plot([0,top],[0,top],ls="--",lw=1.4,color="#84979F")
        ax.scatter([r["ref_roughness"] for r in data],[r["roughness"] for r in data],
                   color=col,alpha=.83,edgecolor="white",linewidth=.75,s=53,zorder=3)
        ax.text(.05,.935,"Rougher",color=SUB,transform=ax.transAxes,fontsize=10)
        ax.text(.95,.055,"Smoother",color=SUB,ha="right",transform=ax.transAxes,fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Reference roughness (%)",labelpad=7,color=SUB,fontsize=11)
        if not j:
            ax.set_ylabel("Predicted roughness (%)",labelpad=8,color=SUB,fontsize=11)
        label(fig,x+.122,.343,f"Mean error   {st['rough_error']['mean']:.2f} pp",14,col,True,"center")
        label(fig,x+.122,.306,f"Bias  {st['rough_bias']['mean']:+.2f} pp     Dice  {st['dice']['mean']:.3f}",11,SUB,ha="center")
    fig.add_artist(Line2D([.05,.95],[.268,.268],lw=1,color=RULE,transform=fig.transFigure))
    label(fig,.05,.227,"Mean absolute error by scale",15,INK,True)
    label(fig,.05,.186,"Percentage points · lower is better",11,SUB)
    for j,(a,col) in enumerate(zip(ARMS,COLORS)):
        x=.524+j*.165
        label(fig,x,.226,["Baseline","Global","Unified"][j],12,col,True,"center")
        for y,key in [(.181,"error_2mm"),(.14,"error_4mm"),(.099,"core")]:
            val=cores[a]["mean"] if key=="core" else stats["arms"][a][key]["mean"]
            label(fig,x,y,f"{val:.2f}",12,INK,ha="center")
    for y,caption in [(.181,"2 mm"),(.14,"4 mm"),(.099,"Largest component only, both scales")]:
        label(fig,.486,y,caption,10.5,SUB,ha="right")
    label(fig,.05,.042,"Roughness is the mean percentage of interface area lost at 2 and 4 mm smoothing versus 1 mm. Error averages the two absolute gaps.",10.5,SUB)
    fig.savefig(path,dpi=160)


def gallery(cases,out):
    template=Path("boundary/gallery.template.html").read_text()
    content=[]
    for n,c in enumerate(cases,1):
        block=[]
        for j,(img,title) in enumerate(zip(c["images"],["Reference",*NAMES])):
            buf=BytesIO()
            Image.fromarray((img*255).round().astype(np.uint8)).save(buf,format="PNG")
            uri="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
            row=c["entries"][ARMS[j-1 if j else 0]]
            r=row["roughness"] if j else row["ref_roughness"]
            score=f"R {r:.2f}%" if r is not None else "Empty prediction"
            detail=(f"Error {row['rough_error']:.2f} pp · Dice {row['dice']:.3f}" if j and r is not None
                    else (f"R₂ {row['ref_2mm']:.2f}% · R₄ {row['ref_4mm']:.2f}%" if not j else "Dice 0"))
            block.append(f'<section><h3>{title}</h3><img loading="lazy" src="{uri}" alt="{title} surface at rank {n}">'
                         f'<strong>{score}</strong><p>{detail}</p></section>')
        content.append(f'<article id="r{n}"><h2>Reference rank {n:02d} <span>·  {c["side"]:.0f} mm field of view</span></h2>'
                       f'<div class="views">{"".join(block)}</div></article>')
    nav="".join(f'<a href="#r{n}">{n:02d}</a>' for n in range(1,len(cases)+1))
    (out/"surfaces.html").write_text(template.replace("RANK_LINKS",nav).replace("CASE_PANELS","\n".join(content)))


def main():
    out=ROOT/"report"
    out.mkdir(exist_ok=True)
    rows=json.loads((ROOT/"paired.json").read_text())
    stats=summarize(rows)
    if stats!=json.loads((ROOT/"summary.json").read_text()):
        raise ValueError("Inconsistent paired summary")
    items=[(k,i,{r["arm"]:r for r in rows if r["index"]==i})
           for k,(_,hold) in enumerate(folds(),1) for i in hold]
    with ThreadPoolExecutor(4) as pool:
        cases=list(pool.map(panels,items))
    cores=summarize_core(rows)
    cases.sort(key=lambda c:c["entries"]["base"]["ref_roughness"])
    chart(rows,stats,cores,out/"roughness.png")
    plate(cases,[4,9,14],out/"surfaces.png")
    gallery(cases,out)
    (out/"core.json").write_text(json.dumps(cores,indent=2,allow_nan=False))
    (out/"cases.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("Rendered 20 matched comparisons, 80 surfaces and two figures")


if __name__=="__main__":
    main()
