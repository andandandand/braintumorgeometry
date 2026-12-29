"""Reproduce the compact SVG directly from a complete, unrounded Spark log."""
import argparse
from html import escape
import json
import math
from pathlib import Path


OUTPUT = Path(__file__).parent/'results/evolution'
ARMS = {
    'M1': ('Deterministic', '#465468', '3 5'),
    'M2': ('Local automaton', '#0064a5', ''),
    'M3': ('Global matching', '#007554', '11 4 2 4'),
    'M4': ('Regional matching', '#b14713', '7 6'),
}
INK, MUTED, GRID, DELTA = '#14253a', '#495e73', '#dce3eb', '#713b93'


def render(rows):
    if [r['day'] for r in rows] != list(range(57)):
        raise ValueError('Expected exactly one observation per day from 0 to 56')
    for r in rows:
        a = r['arms']
        if not math.isclose(r['delta_external_ml'],
                            a['M2']['external_change_ml']-a['M4']['external_change_ml'],
                            abs_tol=1.e-12):
            raise ValueError('Inconsistent signed external contrast')
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="812" '
        'viewBox="0 0 1280 812" role="img" aria-labelledby="title description">',
        '<title id="title">Six-field glioma simulation over 56 days</title>',
        '<desc id="description">All four models share one synthetic starting lesion. '
        'Three panels show the full-domain viable burden, edema index integral and '
        'necrotic occupancy. The fourth compares change in viable burden outside '
        'the initial lesion between the local and regionally matched models. '
        'Straight segments connect daily measurements.</desc>',
        '<rect width="1280" height="812" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x,y,value,size=17,color=INK,anchor='start',weight=400):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
                   f'font-size="{size}" fill="{color}" font-weight="{weight}">{escape(value)}</text>')

    def line(x1,y1,x2,y2,color=GRID,width=1,dash=''):
        pattern = f' stroke-dasharray="{dash}"' if dash else ''
        svg.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" '
                   f'stroke="{color}" stroke-width="{width}"{pattern}/>')

    text(32,39,'Six-field glioma simulation',29,weight=700)
    text(1248,38,'Synthetic phantom   ·   One paired draw   ·   57 daily states',18,MUTED,'end')
    for left,(arm,(label,color,dash)) in zip((34,329,640,949),ARMS.items()):
        line(left,76,left+42,76,color,3.8,dash)
        text(left+53,82,arm,18,color,weight=700)
        text(left+90,82,label,18)
    line(32,103,1248,103,'#b1bfce',1.25)

    def panel(letter,x0,top,name,metric,factor,lo,hi,ticks,precision):
        contrast = metric == 'delta_external_ml'
        x1 = x0+433
        bottom = top+211

        def y(v):
            if not (math.isfinite(v) and lo<=v<=hi):
                raise ValueError(f'Update axis range for {name} before drawing {v}')
            return bottom-(v-lo)/(hi-lo)*(bottom-top)

        text(x0-56,top-24,letter,20,MUTED,weight=700)
        text(x0-24,top-24,name,21,weight=700)
        text(x1+72,top-25,'Day 56',15,MUTED,'middle',700)
        for t in ticks:
            yi = y(t)
            line(x0,yi,x1,yi,'#7c8798' if contrast and t==0 else GRID,
                 1.65 if contrast and t==0 else 1)
            label = (f'{t:g}' if contrast or metric=='N_ml' else f'{t:.1f}').replace('-','−')
            text(x0-11,yi+5.5,label,16,MUTED,'end')
        for d in (0,14,28,42,56):
            x = x0+d*(x1-x0)/56
            if d in (14,28,42):
                line(x,top,x,bottom,'#edf1f5')
            line(x,bottom,x,bottom+5,'#8a99aa')
            text(x,bottom+24,str(d),16,MUTED,'middle')
        line(x0,top,x0,bottom,'#8a99aa')
        line(x0,bottom,x1,bottom,'#8a99aa')
        text((x0+x1)/2,bottom+46,'Simulation day',16,MUTED,'middle')
        endpoints = []
        # Draw the dashed regional control over the solid local trajectory
        # so both remain visible where the model outputs nearly coincide.
        for key in (('delta',) if contrast else ('M1','M3','M2','M4')):
            values = [factor*(r[metric] if contrast else r['arms'][key][metric]) for r in rows]
            color,dash = (DELTA,'') if contrast else ARMS[key][1:]
            coords = ' '.join(f'{x0+d*(x1-x0)/56:.2f},{y(v):.2f}' for d,v in enumerate(values))
            if contrast:
                svg.append(f'<polygon points="{coords} {x1},{y(0):.2f}" fill="{DELTA}" fill-opacity=".09"/>')
            pattern = f' stroke-dasharray="{dash}"' if dash else ''
            width = 3.8 if key=='M2' else 3.1
            svg.append(f'<polyline data-panel="{letter}" data-series="{key}" points="{coords}" '
                       f'fill="none" stroke="{color}" stroke-width="{width}" '
                       f'stroke-linejoin="round"{pattern}/>')
            if contrast:
                svg.append(f'<rect x="{x0+4}" y="{top+3}" width="238" height="70" fill="white"/>')
                text(x0+10,top+24,'M2 minus M4',17,DELTA,weight=700)
                text(x0+10,top+47,'Change from day 0 outside the',16,MUTED)
                text(x0+10,top+67,'fixed initial lesion boundary',16,MUTED)
            endpoints.append((y(values[-1]),key,color,values[-1]))

        # Keep labels in endpoint order and fan out tightly overlapping curves.
        endpoints.sort()
        spread = 23
        levels = []
        for point,_,_,_ in endpoints:
            levels.append(max(point,levels[-1]+spread if levels else top+3))
        for j in range(len(levels)-1,-1,-1):
            levels[j] = min(levels[j],levels[j+1]-spread if j+1<len(levels) else bottom-2)
        for yi,(point,key,color,value) in zip(levels,endpoints):
            line(x1+1,point,x1+24,yi,color,1.3)
            if contrast:
                svg.append(f'<circle cx="{x1}" cy="{point:.2f}" r="4" fill="{color}"/>')
                text(x1+74,yi+6,f'{value:+.{precision}f}',20,color,'middle',700)
            else:
                text(x1+31,yi+5.5,key,16,color,weight=700)
                text(x1+115,yi+5.5,f'{value:.{precision}f}',17,color,'end',700)

    panel('A',85,163,'Viable burden (mL)','viable_ml',1,1.42,3.06,[1.5,2,2.5,3],3)
    panel('B',703,163,'Edema index integral (index · mL)','E_integral',1,.91,3.67,[1,1.5,2,2.5,3,3.5],3)
    panel('C',85,490,'Necrotic occupancy (µL)','N_ml',1000,68,122,[70,80,90,100,110,120],1)
    panel('D',703,490,'External viable burden contrast (µL)','delta_external_ml',1000,-1.2,4.55,[-1,0,1,2,3,4],3)
    line(32,768,1248,768,'#b1bfce',1.25)
    text(32,795,'A–C integrate over the full 64 mm cube. Edema is a relative index. Positive values in D indicate greater external accumulation in M2.',17,MUTED)
    return '\n'.join(svg+['</g>','</svg>',''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=OUTPUT/'daily.jsonl')
    parser.add_argument('--out',type=Path,default=OUTPUT/'trajectories.svg')
    args = parser.parse_args()
    figure = render([json.loads(s) for s in args.input.read_text().splitlines()])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(figure,encoding='utf-8')
