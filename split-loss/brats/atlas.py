"""Build a private, indexed PDF. Run only on a trusted machine."""
from pathlib import Path
import csv
import json
import sys
from reportlab.pdfgen import canvas

W,H=1080,786
INK="#0C2633"
SUB="#49616B"
LINE="#D4DFDF"
TEAL="#00766C"


def atlas(out):
    stats=json.loads((out/"summary.json").read_text())
    rows={r["variant"]:r for r in csv.DictReader((out/"summary.csv").open()) if r["origin"]=="0"}
    panels=sorted((out/"panels").glob("panel_*.png"))
    assert len(panels)==20
    pdf=canvas.Canvas(str(out/"BraTS-2023-surface-atlas.pdf"),pagesize=(W,H),pageCompression=1)
    pdf.setAuthor("BrainTumorGeometry research study")
    pdf.setTitle("BraTS 2023 | Local tumor surface changes across 20 masks")
    def txt(x,y,t,size=12,color=INK,bold=False,end=False):
        font="Helvetica-Bold" if bold else "Helvetica"
        pdf.setFont(font,size)
        pdf.setFillColor(color)
        width=pdf.stringWidth(t,font,size)
        assert (x-width if end else x)>0 and (x if end else x+width)<W,(t,width)
        (pdf.drawRightString if end else pdf.drawString)(x,H-y,t)
    def rule(y):
        pdf.setStrokeColor(LINE);pdf.setLineWidth(.9);pdf.line(48,H-y,W-48,H-y)
    def foot(n,title):
        k="section"+str(n)
        pdf.bookmarkPage(k);pdf.addOutlineEntry(title,k)
        rule(751)
        txt(48,772,"BraTS   /   2023 GLI     ·     Private research copy     ·     Whole-tumor masks     ·     No model training",10,SUB)
        txt(W-48,772,f"{n:02d}    /    22",10,TEAL,True,True)
        pdf.showPage()
    pdf.drawImage(str(out/"cohort.png"),0,H-655,width=W,height=652,preserveAspectRatio=True)
    rule(656)
    txt(48,687,"What to look for in the examples",16,TEAL,True)
    txt(48,710,"The left pair shows why global measurements can tie despite very different overlap. The right pair holds Dice and volume fixed.",13)
    txt(48,731,"Each heatmap shows the contribution of individual boxes, not the gradient or a voxelwise probability. Examples begin on page 3.",12,SUB)
    foot(1,"Cohort comparison")
    txt(48,51,"How to interpret the experiment",26,INK,True)
    txt(48,80,"Medians over 20 subjects on the centered grid. Each column has its own scale. Compare changes within a column.",13,SUB)
    labels=["Perturbation","Dice","Soft count","Moments","Area L1","Local split"]
    xs=[48,456,594,734,876,1032]
    for j,(x,l) in enumerate(zip(xs,labels)):
        txt(x,119,l,12,TEAL,True,j>0)
    rule(130)
    controls=[("identity","Unchanged"),("mirror","Left-right reflection"),("erode","Erosion, 2 mm"),
              ("erode_mirror","Erosion, then reflection"),("dilate","Dilation, 2 mm"),
              ("smooth","Gaussian smoothing, 2 mm SD"),("shift_LR_2","Left-right shift, 2 mm"),
              ("focal_LR_2","Matched focal edit")]
    for i,(v,l) in enumerate(controls):
        y=150+24*i
        txt(48,y,l,12,INK,v=="erode_mirror")
        for j,k in enumerate(["dice","count","moments","aligned","split"],1):
            val=float(rows[v][k+"_median"])
            txt(xs[j],y,format(val,".4g") if val>=1e-12 else "< 1e-12",12,TEAL if j==5 else INK,j==5,True)
    rule(332)
    txt(48,362,"Study design",16,INK,True)
    txt(48,385,"We combined all foreground labels and centered the reference bounding box in a 192 mm cube. Each 1 mm voxel kept its original value.",12)
    txt(48,404,"We divided the cube six times, ending at 3 mm. We repeated the comparisons after translating both masks by (3, -5, 7) mm in z, y, x order.",12)
    txt(48,423,"Each 1, 2 or 4 mm shift along each axis had a focal counterpart with the same added and removed voxel counts. The two grids reuse each pair.",12)
    txt(48,442,"We averaged the 18 paired outcomes per subject and resampled subjects 10,000 times for the 95% percentile intervals on page 1.",12)
    txt(48,475,"What the maps measure",16,INK,True)
    energy=stats["focal_finest_energy_in_changed_boxes"]
    txt(48,497,f"Boxes containing changed voxels accounted for {energy['mean']:.1%} of the finest split penalty on average for focal edits. Each map covers a 6 mm slab.",12)
    txt(48,516,"Within each pair, the displayed axial slice maximizes the combined number of changed voxels. All scores use the entire 3D mask.",12)
    txt(48,535,"The focal preference is descriptive. These tests cannot establish better segmentation accuracy or clinical performance.",12)
    rule(558)
    txt(48,584,"Data and attribution",14,INK,True)
    txt(48,605,"Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: syn51156910.",11)
    txt(48,624,"Training archive syn51514132  /  Non-commercial research  /  BraTS 2023 access and citation terms on Synapse",11,TEAL,True)
    pdf.linkURL("https://www.synapse.org/Synapse:syn51156910/wiki/627000",(48,H-628,680,H-611),relative=0)
    for i,line in enumerate(["Karargyris et al. (2023), MedPerf, doi:10.1038/s42256-023-00652-2.  Baid et al. (2021), BraTS benchmark, arXiv:2107.02314.",
                             "Menze et al. (2015), BRATS benchmark, doi:10.1109/TMI.2014.2377694.  Bakas et al. (2017), glioma labels, doi:10.1038/sdata.2017.117.",
                             "Bakas et al. (2017), TCGA-GBM and TCGA-LGG, doi:10.7937/K9/TCIA.2017.KLXWJJ1Q and doi:10.7937/K9/TCIA.2017.GJQ7R0EF."]):
        txt(48,651+i*19,line,10.5,SUB)
    foot(2,"Methods, medians and attribution")
    for pos,panel in enumerate(panels,1):
        pdf.drawImage(str(panel),6,H-748,width=1068,height=747.6,preserveAspectRatio=True)
        foot(pos+2,f"Example {pos:02d}")
    pdf.save()


if __name__=="__main__":
    atlas(Path(sys.argv[1]))
