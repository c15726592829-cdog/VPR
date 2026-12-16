"""Offline views from the immutable tables. No fitting or live requests."""
import csv
import gzip
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET


def read(folder,name):
    f = folder/name
    with (gzip.open(f,"rt",encoding="utf8") if name.endswith(".gz") else f.open(encoding="utf8")) as fp:
        yield from csv.DictReader(fp)


def aggregate(folder):
    cases = {tuple(x[k] for k in ("case","i","rho","cap")):{
        "states":x["states"],"oracle":x["oracle"],"cost":float(x["min_cost"]),
        "chance":float(x["p1000"])/10,"blind":x["blind_mix_cost"],"cells":{}}
        for x in read(folder,"oracle.csv")}
    for x in read(folder,"decisions.csv.gz"):
        key = tuple(x[k] for k in ("case","i","rho","cap"))
        by_model = cases[key]["cells"].setdefault(x["m"],{})
        cell = by_model.setdefault(x["method"],[0,0,0,0,{}])
        cell[0] += int(x["hit"])
        cell[1] += int(x["feasible"])
        cell[2] += float(x["cost"])
        cell[3] += int(x["fallback"])
        routes = cell[4]
        routes[x["route"]] = routes.get(x["route"],0)+1
    for key,part in cases.items():
        for per in part["cells"].values():
            if any(sum(t[4].values())!=64 for t in per.values()):
                raise ValueError(key)
    return {"_".join(k):v for k,v in cases.items()}


def figure(folder):
    rows = {(x["case"],x["method"],int(x["m"])):x for x in read(folder,"summary.csv")}
    dark,muted,teal,blue,red = "#112f42","#506474","#00695f","#325aa6","#a74326"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="747" viewBox="0 0 1110 747" '
             'role="img" aria-labelledby="title desc">',
             '<title id="title">可行最优命中率与状态敏感性</title>',
             '<desc id="desc">合成留出题。完整模型各设置的命中率随样本量上升。中途状态错配会使策略失效。</desc>',
             '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    def rect(x,y,w,h,c,r=4):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def label(x,y,s,size=17,c=dark,b=500,anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" '
                     f'text-anchor="{anchor}">{s}</text>')
    rect(0,0,1110,747,"#f2f6f6")
    label(45,43,"VPR   /   S3   /   CONDITIONAL01      ·      合成系统",16,teal,700)
    label(45,92,"同一套决策规则，能否选对不同的推理路线？",32,dark,700)
    rect(36,120,1038,268,"white",12)
    label(59,159,"满足成功率要求且成本最低的比例",22,dark,700)
    label(1040,158,"FULL    ·    每个来源题 × 状态 × 动作的尝试次数 m",16,muted,500,"end")
    for j,m in enumerate([4,32,256]):
        x = 315+249*j
        label(x,201,f"m = {m}",16,muted,600)
        for r,(c,name) in enumerate(zip(["C1","C2","C3","C4"],["同一最优路线","相反需求","改变资源约束","中途观察状态"])):
            y = 238+41*r
            if not j:
                label(60,y,c+"   "+name,18,dark,600)
            value = float(rows[c,"FULL",m]["hit"])
            rect(x,y-15,150,16,"#e6edee")
            rect(x,y-15,150*value,16,[muted,blue,teal][j])
            label(x+160,y,f"{value:.1%}",18,dark,600)
    rect(36,405,1038,254,"white",12)
    label(59,445,"C4    /    相同的题目，改变状态信息或预留余量",22,dark,700)
    label(1040,445,"m = 256    ·    640 次评价",16,muted,500,"end")
    for x,t in [(60,"策略"),(336,"可行且最优"),(635,"达到成功率下限"),(945,"平均成本")]:
        label(x,488,t,17,muted,600)
    for j,(m,name) in enumerate([("FULL","观察真实状态"),("FLIP","颠倒状态"),("PAD","额外留出 2 个百分点")]):
        y = 531+47*j
        record = rows["C4",m,256]
        label(60,y,name,18,dark,600)
        for k,x,color in [("hit",336,teal),("feasible",635,blue)]:
            p = float(record[k])
            rect(x,y-15,163,16,"#e6edee")
            if p:
                rect(x,y-15,163*p,16,color)
            label(x+175,y,f"{p:.1%}",18,red if not p else dark,600)
        label(945,y,f'{float(record["cost"]):.3f}',18,dark,600)
    label(45,698,"留出 10 个问题特征，每种条件重复 64 次。学习器估计成功概率，约束求解器由研究者提供。",17)
    label(45,726,"图中是有限系统的策略命中率。真实大模型的答题准确率、训练收益和泛化尚未验证。",16,muted)
    parts.append("</g></svg>")
    svg = "\n".join(parts)
    ET.fromstring(svg)
    return svg


if __name__=="__main__":
    folder,output = map(Path,sys.argv[1:])
    output.mkdir(parents=True,exist_ok=True)
    html = Path(__file__).with_name("explore.template.html").read_text(encoding="utf8")
    data = json.dumps(aggregate(folder),separators=(",",":"),allow_nan=False)
    for name,doc in [("overview.svg",figure(folder)),("explore.html",html.replace("{{DATA}}",data))]:
        with (output/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(doc.rstrip()+"\n")
