"""Make a fixed SVG and twelve interactive offline views from the archived CSVs."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
import csv
import gzip
import sys


def load(folder,name,keys):
    groups = defaultdict(dict)
    with gzip.open(folder/(name+".csv.gz"),"rt",encoding="utf8") as f:
        for r in csv.DictReader(f):
            groups[r["label"],r["d"],r["metric"]][tuple(r[k] for k in keys.split())] = r
    return groups


def svg(key,table,pairs):
    label,d,metric = key
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1270 804" role="img" '
         'aria-label="训练题到留出题的投影余弦和各折条件成本下降导数">',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif">']

    def box(x,y,w,h,color,r=4,stroke="none"):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
                 f'fill="{color}" stroke="{stroke}"/>')

    def txt(x,y,t,size=15,color="#1c334c",weight=400,anchor="start"):
        s.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                 f'text-anchor="{anchor}">{t}</text>')

    def shade(v,m):
        rgb = (9,112,100) if v>=0 else (169,63,28)
        f = min(1,abs(v)/m)
        return "rgb("+",".join(str(round(248*(1-f)+i*f)) for i in rgb)+")"

    def cell(x,y,w,h,v,cap,info,diagonal=False):
        s.append(f"<g><title>{info}</title>")
        color = shade(v,cap) if v is not None else "#e5ebf1"
        box(x,y,w,h,color,3,"#364b64" if diagonal else "none")
        val = "—" if v is None else f"{v:+.2f}"
        ink = "#78879a" if v is None else "white" if abs(v)>.61*cap else "#122c43"
        txt(x+w/2,y+h/2+4,val,12 if w<50 else 15,ink,600,"middle")
        s.append("</g>")

    box(0,0,1270,804,"#f2f5f8",18)
    txt(34,38,"VPR     /     GENERALIZATION01",16,"#087064",700)
    txt(34,81,"留出整道题后，方向还能迁移吗？",31,weight=700)
    txt(1234,42,f"{label}    ·    {d} 维    ·    {metric}",19,"#0b6a61",700,"end")
    txt(1234,79,"历史 G32    /    四折共享路径    /    CPU 事后诊断",16,"#3d5065",400,"end")
    box(24,108,620,614,"#fff",12)
    box(660,108,585,389,"#fff",12)
    box(660,511,585,211,"#fff",12)
    txt(46,147,"题对的方向一致性",21,weight=700)
    txt(46,176,"列为来源题，行为目标题。格内为四折交叉余弦均值。",15)
    names = [f"X{i:02}" for i in range(12)]
    for i,x in enumerate(names):
        txt(104+i*45,214,x,12,weight=600,anchor="middle")
        txt(74,246+i*36,x,13,weight=600,anchor="end")
        for j,y in enumerate(names):
            cells = [pairs[str(f),x,y]["cosine"] for f in range(4)]
            v = mean(map(float,cells)) if all(cells) else None
            label4 = ", ".join(f"{float(a):+.4f}" if a else "—" for a in cells)
            cell(83+j*45,225+i*36,42,33,v,.32,f"{y} → {x} · {label4}",x==y)
    box(350,222,2,435,"#667e96",0)
    box(80,439,542,2,"#667e96",0)
    txt(46,684,"X00–05 为 GSM8K，X06–11 为 MATH。描边处为同题对照。",14)
    txt(46,707,"数值保留两位，颜色在绝对值 0.32 处饱和。",14)
    txt(683,145,"留一题 · 条件成本下降 T",21,weight=700)
    txt(683,172,"目标为固定 10 题，正值表示局部下降。",15)
    for i in range(4):
        txt(871+99*i,199,f"折 {i}",14,weight=600,anchor="middle")
    for i,method in enumerate(["A_ONLY","B_ONLY","MEAN","UNIT","REPEAT","SHARED"]):
        txt(686,231+i*41,method,15,weight=600)
        for f in range(4):
            item = table[str(f),"TEN","ALL","LOO",method]
            raw = item["complete_T"]
            cell(823+99*f,208+i*41,95,36,float(raw) if raw else None,1.,
                 f"{method} · {item['valid']}/10 · {raw or '—'}")
    txt(683,478,"横线表示支持不全或没有可用方向。",14)
    txt(683,546,"只按跨批重现加权 · REPEAT",20,weight=700)
    txt(683,573,"跨数据集的 T，仍按折 0–3 排列。",15)
    for row,(ds,lab) in enumerate([("math","GSM → MATH"),("gsm8k","MATH → GSM")]):
        txt(682,609+row*42,lab,15,weight=600)
        for f in range(4):
            item = table[str(f),"TEN",ds,"OTHER","REPEAT"]
            raw = item["complete_T"]
            cell(823+99*f,585+row*42,95,36,float(raw) if raw else None,4.,
                 f"{lab} · {raw or '—'}")
    txt(683,699,"MATH 可估 4/6 题，GSM8K 可估 6/6 题。",14)
    txt(36,756,"绿色为正，橙色为负。右侧两表色阶分别在绝对值 1 和 4 处饱和。X09、X11 无法估计条件梯度。",15,weight=600)
    txt(36,783,"T 是基于完整续写 Score 的局部导数。需结合逐题自动通过率、全路径成本和留出集尺度解读。未实际更新模型。",15)
    result = "".join(s)+"</g></svg>"
    ET.fromstring(result)
    return result


def render(root,out):
    data = load(root,"summary","fold scope subset mode method")
    pairs = load(root,"question_pairs","fold target source")
    options = list(product(("V0","V1"),("64","32","16"),("EQ","RIDGE")))
    views = [svg(k,data[k],pairs[k]) for k in options]
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>VPR · 跨题方向</title>',
            '<meta name="viewport" content="width=device-width,initial-scale=1"><style>',
            'body{margin:18px auto;max-width:1370px;padding:0 12px;font:15px system-ui;color:#142b42}',
            'label{display:inline-block;padding:9px 12px;margin:3px;border-radius:7px;background:#edf2f7;cursor:pointer}',
            'input{position:absolute;opacity:0}input:checked+label{background:#0a655b;color:white}',
            'input:focus+label{outline:2px solid #325}section{display:none;overflow-x:auto;margin-top:10px}',
            'svg{min-width:1080px;width:100%;display:block}']
    for i in range(12):
        html.append(f'#v{i}:checked~#chart{i}{{display:block}}')
    html.append('</style><body><b>自动验证器、维度与训练度量</b>　')
    for i,k in enumerate(options):
        checked = " checked" if not i else ""
        html.append(f'<input type="radio" name="m" id="v{i}"{checked}><label for="v{i}">{" · ".join(k)}</label>')
        if i==5:
            html.append("<br>")
    for i,panel in enumerate(views):
        html.append(f'<section id="chart{i}">{panel}</section>')
    html.append('<p>悬停查看单元格数据。主比较为 V0、64 维、EQ 下的 SHARED 与 MEAN。'
                '下表展示 REPEAT 敏感性，详见 REPORT.md 中的证据限制。</p></body></html>')
    for name,text in [("generalization.svg",views[0]),("explore.html","".join(html))]:
        (out/name).write_text(text+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    render(Path(sys.argv[1]),Path(sys.argv[2]))
