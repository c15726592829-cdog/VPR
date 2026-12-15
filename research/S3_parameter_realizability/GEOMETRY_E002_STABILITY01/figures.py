"""Offline, script-free comparison plots from the frozen observed table and exact ties."""
import csv
from pathlib import Path
import sys
from xml.etree import ElementTree as ET


def show(data, ties, label, d):
    names = ["EQ", "RIDGE", "CUT", "DIAG"]
    labels = ["原始 Fisher", "岭正则化", "特征值截断", "对角收缩"]
    colors = ["#4a576d", "#0c7069", "#ad491f", "#4e55a5"]
    rows = [r.copy() for r in data if r["scope"]=="TEN" and r["label"]==label and
            int(r["d"])==d and r["block"]=="C"]
    if len(rows) != 16 or any(r["status"]!="OK" for r in rows):
        raise ValueError("Unexpected figure support")
    for r in rows:
        r["H2"] = ties.get((label,d,int(r["fold"]),r["arm"]),r["H2"])
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 620" role="img" '
         'aria-label="B 批局部尺度、同题成本和风险，四折逐一对照">',
         '<rect width="1120" height="620" rx="16" fill="#f6f8fa"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#193046">']

    def text(x,y,t,size=15,weight=400,fill="#193046",align="start"):
        s.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{fill}">{t}</text>')

    def line(x,y,u,v,c="#dae2e8",w=1,dash="none"):
        s.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

    text(35,39,"VPR   /   S3    ·    STABILITY01",16,700,"#0c7069")
    text(35,83,"同一批路径，四种度量",30,700)
    text(1082,43,f"{label}    /    {d} 维    /    C 组 192 条",18,600,"#0c7069","end")
    text(1082,82,"固定 10 题目标   ·   12 题风险   ·   原始分配",16,400,"#435569","end")
    cols = [(211,"multiplier","B / 目标二次量","越接近 1 越好",1.,2),
            (505,"T","同题成本下降 T","正数为改进",0.,2),
            (799,"L","逐题下行 L","越低越好",0.,4)]
    for i,name in enumerate(names):
        y=204+i*86
        s.append(f'<rect x="22" y="{y-36}" width="1076" height="79" rx="8" fill="white"/>')
        text(37,y-2,name,18,700,colors[i])
        text(37,y+21,labels[i],15,400,colors[i])
        if i:
            n=sum(int(r["H2"]) for r in rows if r["arm"]==name)
            text(183,y+7,f"{n}/4",16,600,colors[i],"end")
    text(183,145,"联合",14,500,"#435569","end")
    for x,k,title,sub,target,p in cols:
        text(x,122,title,18,700)
        text(x,145,sub,14,400,"#435569")
        vals = [float(r[k]) for r in rows]
        lo,hi = min(vals+[0.]),max(vals+[target,0.])
        if hi==0:
            hi=.12*abs(lo)
        trans = lambda a:x+8+244*(a-lo)/(hi-lo)
        line(trans(target),164,trans(target),505,"#617483",1.4,"4 4")
        for i,name in enumerate(names):
            points = sorted([r for r in rows if r["arm"]==name],key=lambda r:int(r["fold"]))
            positions = [float(r[k]) for r in points]
            y=204+i*86
            line(trans(min(positions)),y,trans(max(positions)),y,colors[i],2.3)
            for j,v in enumerate(positions):
                s.append(f'<circle cx="{trans(v)}" cy="{y-12+8*j}" r="5.3" '
                         f'fill="{colors[i]}" stroke="#fff"><title>折 {j} · {v:.7f}</title></circle>')
            text(x+130,y+33,"   /   ".join(f"{v:.{p}f}" for v in positions),
                 13,500,colors[i],"middle")
        text(x,530,f"{lo:.{p}f}",13,500,"#435569")
        text(x+260,530,f"{hi:.{p}f}",13,500,"#435569","end")
    text(35,568,"每组数字从左至右为折 0–3，圆点上下错开。联合计数要求尺度更准、同题下降为正且优于基线、下行不增。",15,500)
    text(35,596,"各折共享历史路径。二次量和导数仅描述局部几何，未实际更新参数。12 题等权目标不可估。",15,400,"#435569")
    svg = "".join(s)+"</g></svg>"
    ET.fromstring(svg)
    return svg


def render(root, out):
    def rows(name):
        with (root/name).open(encoding="utf8") as fp:
            return list(csv.DictReader(fp))
    data = rows("observed.csv")
    ties = {(r["label"],int(r["d"]),int(r["fold"]),r["arm"]):r["exact_H2"]
            for r in rows("algebraic_ties.csv") if r["rep"]=="-1"}
    plots = {lab+" · "+str(d):show(data,ties,lab,d) for lab in ("V0","V1") for d in (64,32,16)}
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>VPR · 稳定性分析</title><style>body{margin:2em auto;padding:0 16px;max-width:1180px;'
             'font:16px system-ui;color:#193046;background:#fff}label{display:inline-block;padding:.55em .9em;'
             'cursor:pointer;border-radius:8px;margin:.3em}input{position:absolute;opacity:0}input:focus+label{'
             'outline:2px solid #457}input:checked+label{background:#0c7069;color:white}section{display:none;'
             'overflow-x:auto;margin-top:15px}svg{display:block;min-width:885px;width:100%}']
    for i in range(6):
        parts.append(f"#p{i}:checked~#c{i}{{display:block}}")
    parts.append('</style><body><b>标签与方向数</b>　')
    for i,name in enumerate(plots):
        checked = " checked" if not i else ""
        parts.append(f'<input type="radio" name="view" id="p{i}"{checked}><label for="p{i}">{name}</label>')
    for i,fig in enumerate(plots.values()):
        parts.append(f'<section id="c{i}">{fig}</section>')
    parts.append('<p>每个视图单独标定横轴。比较不同标签和维度时请读取数字。悬停圆点可查看未取整的近似值。</p></body></html>')
    for name,content in (("stability.svg",next(iter(plots.values()))),("explore.html","".join(parts))):
        (out/name).write_text(content+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    render(Path(sys.argv[1]),Path(sys.argv[2]))
