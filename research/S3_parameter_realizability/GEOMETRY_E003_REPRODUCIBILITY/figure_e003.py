"""Plot the primary comparisons only. Write SVG and TikZ from identical coordinates."""
import json
import math
from pathlib import Path
import sys

INK,SOFT,GRID,DARK,SHEET = "152E48","4A6276","D4E2EA","006D6D","F1F7F7"
WIDTH,HEIGHT = 1080,540


def axis(values):
    size=max(abs(n) for triplet in values for n in triplet)
    step=10**math.floor(math.log10(max(size/2,1e-6)))
    unit=next(i*step for i in (1,1.25,1.5,2,2.5,3,4,5,6,7,8,9,10) if i*step>=size/2)
    return unit


def coord(values,center,unit):
    return [center+86*x/unit for x in values]


def signed(x):
    return f"{x:+.2f}" if abs(x)>=.005 else ("0" if x==0 else f"{x:+.3f}")


def draw(values):
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
         f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
         '<title id="title">E003 | Fresh-generation effects with paired intervals</title>',
         '<desc id="desc">Positive values favor reweighting. Estimates, intervals and '
         'interpretation are available in REPORT.md.</desc>',
         '<rect width="100%" height="100%" fill="white"/>']
    tex=[r"\begin{tikzpicture}[x=.148mm,y=-.148mm,inner sep=0pt,outer sep=0pt]",
         rf"\path[use as bounding box] (0,0) rectangle ({WIDTH},{HEIGHT});"]
    for c in (INK,SOFT,GRID,DARK,SHEET):
        tex.append(rf"\definecolor{{col{c}}}{{HTML}}{{{c}}}")

    def label(x,y,txt,px=21,col=INK,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, sans-serif" '
                   f'font-size="{px}" font-weight="{700 if bold else 400}" fill="#{col}">{txt}</text>')
        aln={"middle":"base","start":"base west","end":"base east"}[anchor]
        font=r"\sffamily"+(r"\bfseries" if bold else "")
        tex.append(rf"\node[anchor={aln},text=col{col}] at ({x},{y})"
                   rf" {{{font}\fontsize{{{px*.42}}}{{{px*.55}}}\selectfont {txt}}};")

    def line(x1,y1,x2,y2,w,c):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#{c}" stroke-width="{w}" fill="none"/>')
        tex.append(rf"\draw[col{c},line width={w*.42}pt] ({x1},{y1})--({x2},{y2});")

    def points(x,y,diameter,c):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{diameter/2}" fill="#{c}"/>')
        tex.append(rf"\fill[col{c}] ({x},{y}) circle[radius={diameter*.21}pt];")

    def highlight(y):
        svg.append(f'<rect x="8" y="{y-26}" width="1062" height="52" fill="#{SHEET}"/>')
        tex.append(rf"\fill[col{SHEET}] (8,{y-26}) rectangle (1070,{y+26});")

    for y in (235,430):
        highlight(y)
    label(18,33,"Qwen2.5",23,INK,True)
    label(132,33,"Panel",23,INK,True)
    label(419,33,"Tokens saved per answer",23,INK,True,"middle")
    label(848,33,"V0 success change (pp)",23,INK,True,"middle")
    ys=[119,177,235,314,372,430]
    line(10,274,1069,274,1,GRID)
    for i,y in enumerate(ys):
        if i%3==0:
            label(18,y+7,("1.5B","0.5B")[i//3],22,INK,True)
        label(132,y+7,("AB","CD","Both")[i%3],21,DARK if i%3==2 else SOFT,i%3==2)
    for j,ctr in enumerate((399,831)):
        unit=axis(values[j])
        for k in range(-2,3):
            x=ctr+86*k
            label(x,76,f"{k*unit:g}",18,SOFT,False,"middle")
            line(x,90,x,456,1 if k else 2,GRID if k else SOFT)
        for i,(z,y) in enumerate(zip(values[j],ys)):
            x,l,r=coord(z,ctr,unit)
            col=DARK if i%3==2 else INK
            line(l,y,r,y,4,col)
            for end in (l,r):
                line(end,y-7,end,y+7,2,col)
            points(x,y,16 if i%3==2 else 13,col)
            label(ctr+232,y+7,signed(z[0]),19,col,True,"end")
    label(18,501,"Positive values favor reweighting. Lines show paired 95 percent question bootstrap intervals.",20,SOFT)
    svg.append("</svg>")
    tex.append(r"\end{tikzpicture}")
    return "\n".join(svg)+"\n","\n".join(tex)+"\n"


def extract(results):
    values=[]
    for j,factor in ((2,1),(0,100)):
        rows=[]
        for model in ("main","small"):
            panels=results["models"][model]["strengths"]["64"]["panels"]
            for phase in ("AB","CD","both"):
                s=panels[phase]["cross"]
                rows.append([v*factor for v in (s["mean"][j],*s["ci95"][j])])
        values.append(rows)
    return values


if __name__=="__main__":
    src,output,texdir=map(Path,sys.argv[1:])
    svg,tex=draw(extract(json.loads((src/"results.json").read_bytes())))
    for path,data in ((output/"intervals.svg",svg),(texdir/"intervals.tex",tex)):
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(data)
