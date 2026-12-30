"""Explanatory vector illustrations. Uses ReportLab and its included Bitstream Vera."""
from pathlib import Path
import math as m
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFont,stringWidth
from reportlab.lib.colors import HexColor

O=Path(__file__).resolve().parents[1]
I,T,R,G,F,L,P,W='#12304A','#006B70','#B84A27','#486274','#EDF4F5','#C7D9DF','#D6EEEA','#FFFFFF'
for name,file in [('v','Vera.ttf'),('b','VeraBd.ttf')]:
    registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/file)))
def start(name,h=200,w=580):
    global c,H,B
    H,B=h,w
    c=Canvas(str(O/(name+'.pdf')),pagesize=(B,H),invariant=True)
    c.setTitle(name.replace('-',' ').title())
    c.setAuthor('Brain tumor digital twins | Schematic')
    c.setLineCap(1)
def paint(f=None,s=None,n=1):
    if f:c.setFillColor(HexColor(f))
    if s:c.setStrokeColor(HexColor(s))
    c.setLineWidth(n)
def txt(x,y,t,z=11,col=I,b=False,mid=False,limit=None):
    font='b' if b else 'v'
    w=stringWidth(t,font,z)
    if limit and w>limit:z*=limit/w;w=limit
    if mid:x-=w/2
    assert x>-.1 and x+w<B+.1 and y-z>=-1 and y<=H-1,(x,y,t,w,B,H)
    paint(col);c.setFont(font,z);c.drawString(x,H-y,t)
def seg(x,y,u,v,s=G,n=1,dash=False):
    paint(None,s,n)
    if dash:c.setDash(4,3)
    c.line(x,H-y,u,H-v);c.setDash()
def path(pts,f=None,s=None,n=1,closed=True):
    paint(f,s,n)
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    if closed:p.close()
    c.drawPath(p,stroke=bool(s),fill=bool(f))
def rect(x,y,w,h,f,s=None,n=1):
    paint(f,s,n);c.rect(x,H-y-h,w,h,stroke=bool(s),fill=bool(f))
def oval(x,y,a,b,f,s=None,n=1):
    paint(f,s,n);c.ellipse(x-a,H-y-b,x+a,H-y+b,stroke=bool(s),fill=bool(f))
def arrow(x,y,u,v,col=T,n=1.6,dash=False):
    seg(x,y,u,v,col,n,dash)
    a=m.atan2(v-y,u-x)
    path([(u,v)]+[(u-7*m.cos(a+i),v-7*m.sin(a+i)) for i in [-.48,.48]],col)
def line(pts,col=T,n=1.7):path(pts,None,col,n,False)
def blob(x,y,r,f,s=None,n=1,q=1):
    pts=[]
    for i in range(120):
        a=i*m.pi/60
        h=r*(1+.1*m.cos(a*3+q)+.15*m.sin(a*2-.5)+.055*m.cos(5*a))
        pts.append((x+h*m.cos(a),y+.85*h*m.sin(a)))
    path(pts,f,s,n)
def head(i,x,y,label,width):
    txt(x,y,str(i),11,T,True);txt(x+19,y,label,12,I,True,limit=width-21)
def brain(x,y,r):
    for sign in [-1,1]:
        pts=[]
        for i in range(160):
            a=m.pi*i/80
            dy=r*m.sin(a)*(1+.018*m.cos(9*a))
            dx=r*(.44+.43*m.cos(a)+.025*m.cos(11*a)+.035*m.sin(6*a))
            pts.append((x+sign*dx,y+dy))
        path(pts,F,G,1.15)
        for t in [-.62,-.3,.15,.55]:
            line([(x+sign*r*(.77-.16*abs(t)-.22*j/20),y+r*(t+.08*m.sin(j*.19+t*7))) for j in range(21)],L,1.25)
        path([(x+sign*r*a,y+r*b) for a,b in [(.12,-.36),(.24,-.24),(.15,.06),(.29,.34),(.13,.21),(.075,.04)]],G)
def end():c.showPage();c.save()

start('capabilities',187)
rect(0,0,580,26,I)
for x,t in [(9,'Level'),(67,'Model output'),(270,'Test to report')]:txt(x,17,t,11,W,True)
for j,(a,b) in enumerate([('Individual anatomy','Is the anatomy correct in physical coordinates?'),('Personalized simulation','What is fitted, fixed or sampled from a prior?'),('Sequential update','Does a new visit revise the patient state?'),('Held-out forecast','What was unknown when the forecast was saved?'),('Treatment comparison','Does acting on the comparison help patients?')]):
    y=26+32*j
    if j%2==0:rect(0,y,580,32,F)
    txt(11,y+20,'L'+str(j+1),12,T,True)
    txt(67,y+20,a,11.8,I,True);txt(270,y+20,b,11.2,I,limit=302)
seg(0,186,580,186,T,1.3);end()

start('loop',173)
for i,(title,sub) in enumerate([('Visit 1','Fit the baseline'),('Visit 2','Update and save'),('Visit 3','Score, then update')]):
    x=80+i*205
    txt(x,16,title,12.5,T,True,True)
    txt(x,34,sub,11,I,False,True)
    if i<2:arrow(x+14,63,x+191,63,G,1.3)
    oval(x,63,8,8,T)
    seg(x,74,x,97,L,2)
    if not i:txt(x,115,'Observed state',10.8,G,True,True)
    if i==1:
        txt(x,115,'Locked forecast',10.8,G,True,True)
        txt(x,157,'Alternative plan',10.8,R,True,True)
    if i==2:
        txt(x,115,'Observed outcome',10.8,G,True,True)
        txt(x,157,'Unobserved course',10.8,R,True,True)
for x,t in [(182,'Treatment history'),(387,'Delivered course')]:
    txt(x,54,t,10.2,G,False,True)
arrow(343,111,426,111,T,1.6)
seg(285,123,285,140,R,1.2,True)
arrow(343,153,426,153,R,1.6,True)
txt(79,152,'Time advances',10.8,T,False,True)
arrow(142,148,193,148)
end()

start('geometry',177)
for i,t in enumerate(['Visibility','Barrier','Resection']):
    x=95+i*195
    head('ABC'[i],x-83,16,t,170)
    if i:seg(x-96,0,x-96,173,L)
for r,col in zip([54,45,36,26,16],['#E6F3F0','#BDE3DA','#83C4B8','#429A95',T]):blob(93,77,r,col)
blob(93,77,43,None,R,1.8);blob(93,77,23,None,I,1.6)
brain(290,77,53);blob(261,67,20,'#A9DACE',T,1.3);blob(263,67,10,T)
line([(282,37),(279,54),(281,68),(279,83),(280,99)],R,2.4)
brain(484,77,53);blob(458,74,22,'#BDE3DA',T,1.5);blob(451,69,14,W,R,1.5)
for i,lines in enumerate([('One density field','Two cutoffs'),('Propagation changes','near a ventricular wall'),('Lost tissue requires','a new domain')]):
    for j,t in enumerate(lines):txt(95+195*i,148+16*j,t,11.2,I,j==0,True)
end()

start('molecules',184)
for i,(a,b,d,e) in enumerate([('Tissue assay','Measured at baseline','Conditions a rate','Test the next scan'),('MRI surrogate','Derived from baseline','Reuses image data','Test added value'),('Later biopsy','Unavailable at baseline','Tests a spatial map','Keep it held out')]):
    y=5+60*i
    rect(2,y,165,51,[P,F,'#F9ECE5'][i])
    txt(12,y+20,a,12,I,True);txt(12,y+38,b,10.3,G)
    arrow(175,y+25,202,y+25)
    txt(213,y+29,d,11.5,I,True,limit=151)
    arrow(371,y+25,403,y+25)
    txt(416,y+29,e,11.5,T if i!=2 else R,True,limit=157)
    if i<2:seg(209,y+55,575,y+55,L)
end()

start('mechanisms',180)
for i,(t,b,d) in enumerate([('Continuum','Flux and net growth','Test the moving front'),('Cell populations','Switching and contact','Test cell-state fractions'),('Hybrid model','Local cells and fields','Test both scales')]):
    x=96+i*194
    if i:seg(x-97,1,x-97,174,L)
    txt(x,15,t,12.2,I,True,True)
    txt(x,144,b,11.2,I,False,True);txt(x,165,d,10.8,T,True,True)
    if i!=1:
        for j in range(15):
            col=['#EFF6F7','#DDECEB','#D1E8E3','#BEE1D9','#93CFC4','#65B5AD','#469B98','#2C8986','#137474'][min(8,j*9//15)]
            rect(x-71+9.4*j,33,9.5,85,col)
        if i==0:
            line([(x-70+u,109-60/(1+m.exp(-(u-69)/13))) for u in range(141)],I,2.4)
            for k in range(3):arrow(x+45,61+k*16,x+12,61+k*16,W,1.5)
    if i>0:
        for j in range(23):
            a=2.4*j; r=8*m.sqrt(j)
            xx=x+1.35*r*m.cos(a); yy=75+r*m.sin(a)
            oval(xx,yy,5,4.6,R if j%4==0 else (T if i==1 else W),I,.75)
        arrow(x+43,52,x+66,39,R);arrow(x-38,99,x-63,109,R)
end()

start('architecture',210)
for x,w,t,sub in [(0,167,'Observations','Timing, tissue, anatomy'),(206,168,'Patient state','Posterior and residuals'),(413,167,'Candidate policies','Dose, surgery, drugs')]:
    rect(x,0,w,64,F);rect(x,0,w,3,T)
    txt(x+w/2,26,t,12.2,I,True,True,limit=w-10)
    txt(x+w/2,46,sub,10.6,G,False,True,limit=w-9)
for x in [173,380]:arrow(x,31,x+26,31)
arrow(497,69,497,97)
rect(413,102,167,59,I);txt(496,126,'Clinical decision',12,W,True,True)
txt(496,145,'Action or abstention',10.7,W,False,True)
rect(206,102,168,59,P);txt(290,126,'Delivered treatment',11.9,I,True,True)
txt(290,145,'Exposure and outcome',10.7,I,False,True)
rect(0,102,167,59,F);txt(83,126,'New observation',11.9,I,True,True)
txt(83,145,'Score archived forecast',10.7,I,False,True)
arrow(407,131,380,131);arrow(200,131,173,131);arrow(83,97,83,70)
seg(290,69,290,83,R,1.4);seg(290,83,191,83,R,1.4);arrow(191,83,191,181,R,1.4,True)
rect(0,183,580,26,'#F9ECE5');txt(290,200,'Audit record    /    frozen forecasts, alternative actions and reasons for overrides',10.9,R,True,True,limit=562)
end()

start('graphical-abstract',260,695)
rect(0,0,695,42,I);txt(347,27,'Brain tumor digital twins     /     What changes the forecast?',17,W,True,True)
for j,t in enumerate(['Observe','Infer','Forecast','Compare plans']):
    x=86+174*j
    txt(x,66,t,14.4,I,True,True)
    if j<3:arrow(x+65,125,x+106,125,T,2)
brain(86,126,45);blob(62,115,13,'#7DBEB7',T,1.3);blob(62,115,6,R)
for x in [260]:
    for j in range(4):blob(x,124,47-10*j,['#EDF4F5','#C6E5DE','#76C1B2',T][j])
    for xx,yy in [(240,104),(271,124),(249,143)]:
        oval(xx,yy,3.8,3.8,W,R,1.6)
x=434
seg(x-54,164,x+54,164,G);seg(x-54,164,x-54,85,G)
for a,col in [(1.0,T),(.47,R)]:
    path([(x-49+t,154-a*(.005*t*t+.28*t)-.09*t) for t in range(99)]+[(x-49+t,154-a*(.005*t*t+.28*t)+.09*t) for t in range(98,-1,-1)],P if a==1 else '#F6DCCF')
    line([(x-49+t,154-a*(.005*t*t+.28*t)) for t in range(99)],col,2)
brain(608,126,45);blob(585,119,15,'#9AD6CE',T,1.2);oval(592,119,22,25,None,R,1.7)
for i,(a,b) in enumerate([('Serial MRI','and tissue'),('Biological state','and uncertainty'),('Unseen scan at','a fixed horizon'),('Expected benefit','and toxicity')]):
    x=86+i*174
    txt(x,189,a,12.6,I,False,True);txt(x,205,b,12.6,I,False,True)
seg(608,215,608,238,T,1.6);seg(608,238,86,238,T,1.6);arrow(86,238,86,215)
rect(165,222,365,31,W);txt(347,242,'Score the forecast before the next update',13.5,T,True,True)
end()


# These are two related evaluation sets from the same paper. The reference
# within each set is held at zero. No between-set effect is estimated.
import csv
with (O/'source/coverage.csv').open() as f:
    coverage=list(csv.DictReader(f))
start('coverage',204)
txt(4,14,'Test set and reference',11.7,I,True)
txt(212,14,'Change in enhancing recurrence coverage (pp)',11.7,I,True)
x0=257
for j in range(6):
    x=x0+(j-1)*60
    seg(x,29,x,166,G if j==1 else L,1.3 if j==1 else .8)
    txt(x,184,['−0.5','0','+0.5','+1','+1.5','+2'][j],10.7,G,False,True)
seg(0,96,577,96,L)
for i,r in enumerate(coverage):
    y=51+i*72
    txt(3,y-3,r['setting'],11.6,I,True)
    txt(3,y+14,'n = '+r['n']+'   /   '+r['expansion']+'%',10.7,G)
    for j,(k,col) in enumerate([('unet',T),('gliodil',R)]):
        a=float(r[k])-float(r['expansion']);x=x0+120*a;v=y-7+j*27
        seg(x0,v,x,v,col,2.4)
        if j:rect(x-3.5,v-3.5,7,7,col)
        else:oval(x,v,4,4,col)
        txt(x+9,v+3.5,('GliODIL ' if j else 'U-Net ')+f'{a:+.2f}'.replace('-','−'),10.3,col,True,limit=575-x-9)
txt(357,201,'Difference from a 15-mm expansion at matched volume',10.2,G,False,True)
end()
