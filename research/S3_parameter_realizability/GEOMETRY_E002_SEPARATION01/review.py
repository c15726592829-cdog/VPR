"""Derived displays for reviewers. Descriptive only. No refitting, new splits or tuning."""
import csv
import gzip
from html import escape
from itertools import product
import json
from pathlib import Path
import sys
from statistics import mean
import xml.etree.ElementTree as ET

METHODS = dict(GLOBAL="跨题均值", DOMAIN="同集均值", HALF="各半混合", SELF="本题跨批")
DIMS = (16,32,64)


def table(rows, keys):
    cols = keys.split()
    out = "<div><table><thead><tr>"+"".join(f"<th>{k}</th>" for k in cols)+"</tr></thead><tbody>"
    for r in rows:
        out += "<tr>"
        for k in cols:
            v = str(r[k])
            try:
                v = f"{float(v):.5g}"
            except ValueError:
                pass
            out += f"<td>{escape(v or '—')}</td>"
        out += "</tr>"
    return out+"</tbody></table></div>"


def statistics(p):
    return dict(cells=len(p),**{k:sum(float(r[k])>0 for r in p)
                  for k in "J T Tstar inner s U L delta_J delta_T".split()},
                T_positive_s_nonnegative=sum(float(r["T"])>0 and float(r["s"])>=0 for r in p))


def figure(counts, main):
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 750" width="1110" height="750" '
         'role="img" aria-labelledby="title desc">',
         '<title id="title">同一题的方向比留出整题的方向更常指向降本，但幅度预测仍不可靠</title>',
         '<desc id="desc">固定十题的局部读数。异题内积随分批改变符号。四种方法的未缩放向量均未优于零预测。</desc>',
         '<rect width="1110" height="750" fill="#f4f6f5"/>',
         '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    dark,muted,teal,red = "#142e3d","#4c6572","#006e68","#ae4831"
    def text(x,y,value,size=18,color=dark,weight=400,align="start"):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{align}" font-weight="{weight}">{escape(str(value))}</text>')
    def box(x,y,w,h,color,r=4):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')
    text(42,41,"VPR    /    E002   ·   SEPARATION01                                    G32    /    10 题可估子集",16,teal,650)
    text(42,91,"本题信息常能提示降本方向，跨题共享仍缺乏稳定证据",32,dark,700)
    box(36,119,1038,244,"#ffffff",12)
    text(59,157,"异题平均内积 P",22,dark,700)
    text(59,186,"V0 · 64 维 · EQ",17,muted)
    text(59,226,"每折左侧为负，右侧为正",16,muted)
    text(59,257,"01    原批次      ●",17,red)
    text(59,284,"02    重分均值   ◆",17,teal)
    text(59,326,"2 / 4 折改变符号",20,dark,650)
    # Each point label reports its actual value. Colors distinguish allocation only.
    for tick in (-800,-600,-400,-200,0,200):
        x = 811+tick*.53
        box(x,155,1.4,177,"#7f979f" if tick==0 else "#dce4e6",0)
        text(x,349,tick,14,muted,400,"middle")
    for f in range(4):
        vals = [float(next(r for r in main if r["fold"]==str(f) and r["allocation"]==k)["P"])
                for k in ("OBS","EXACT")]
        y = 172+44*f
        text(322,y+6,"折 "+str(f),16,muted,600)
        a,b = (811+.53*v for v in vals)
        box(min(a,b),y-1,abs(a-b),2,"#b3c3cc",0)
        s.append(f'<circle cx="{a}" cy="{y}" r="6" fill="{red}"/>')
        s.append(f'<path d="M {b} {y-7} l 7 7 -7 7 -7 -7 Z" fill="{teal}"/>')
        for x,v,color,left in ((a,vals[0],red,a<b),(b,vals[1],teal,b<a)):
            text(x+(-12 if left else 12),y+6,f"{v:+.1f}",16,color,600,"end" if left else "start")
    box(36,379,1038,281,"#ffffff",12)
    text(59,415,"平均条件降本导数 T 为正的设置数",22,dark,700)
    text(1039,414,"每维 16 组   ·   4 折 × 2 标签 × 2 度量",16,muted,400,"end")
    for x,k in zip([60,285,482,679,957],["预测来源","16 维","32 维","64 维","J > 0"]):
        text(x,455,k,17,muted,600)
    for j,(m,label) in enumerate(METHODS.items()):
        y = 494+j*43
        color = "#3b5e96" if j<2 else teal
        text(60,y,label+"  "+m,17,color,600)
        for i,d in enumerate(DIMS):
            x = 285+197*i
            n = counts[m][str(d)]["T"]
            box(x,y-14,108,14,"#e6ecf0")
            if n:
                box(x,y-14,n*6.75,14,color)
            text(x+120,y,n,19,color,650)
        text(957,y,f'{counts[m]["all"]["J"]} / 48',18,red,650)
    text(43,697,"J 衡量原幅度向量相对零预测的误差下降。后两种方法使用本题路径。",17,dark,500)
    text(43,726,"设置间重复使用历史路径。自动标签，局部导数。全 12 题的条件成本不可估。",16,muted)
    s.append("</g></svg>")
    svg = "\n".join(s)
    ET.fromstring(svg)
    return svg


def build(folder,dest):
    def read(name):
        f = folder/name
        with (gzip.open(f,"rt",encoding="utf8") if name.endswith(".gz") else f.open(encoding="utf8")) as h:
            return list(csv.DictReader(h))
    def ten(name):
        return [x for x in read(name) if x["scope"]=="TEN"]
    comp = ten("components.csv")
    preds = ten("prediction_summary.csv")
    questions = read("by_question.csv")
    paths = read("predictions.csv.gz")
    def check(ok):
        if not ok:
            raise ValueError("incomplete review panel")
    check(len(comp)==108 and len(preds)==192 and all(r["complete"]=="1" for r in preds))
    counts = {}
    for m in METHODS:
        p = [x for x in preds if x["method"]==m]
        counts[m] = {"all":statistics(p)}
        for d in DIMS:
            s = [r for r in p if int(r["d"])==d]
            check(len(s)==16)
            counts[m][str(d)] = statistics(s)
    def sel(rows,d=64,lab="V0",metric="EQ"):
        return [r for r in rows if (int(r["d"]),r["label"],r["metric"])==(d,lab,metric)]
    noise = []
    for r in sel(comp):
        part = [x for x in sel(questions) if (r["fold"],r["allocation"])==(x["fold"],x["allocation"])]
        rank = max(part,key=lambda x:float(x["N"]))
        noise.append(dict(fold=r["fold"],allocation=r["allocation"],max_contributor=rank["question"],
                          fraction_N=float(rank["N"])/sum(float(x["N"]) for x in part)))
    result = dict(scope="post_hoc_readout_TEN_only",positive=counts,main_noise=noise,
                  N_gt_abs_D=sum(float(x["N"])>abs(float(x["D"])) for x in comp),
                  positive_P=sum(float(x["P"])>0 for x in comp),panel_size=len(comp))
    svg = figure(counts,sel(comp))
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>VPR · 分离方向、题间差异和采样误差</title><style>
body{font:16px/1.65 system-ui,sans-serif;color:#142e3d;margin:auto;max-width:1110px;background:#f4f6f5;padding:2%}
summary{cursor:pointer;font-size:1.22em;font-weight:650;color:#006e68;padding:10px}
details{border:1px solid #d8e1e3;border-radius:9px;background:white;padding:6px 12px;margin:10px 0}
div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
td,th{text-align:right;padding:5px 9px;border-bottom:1px solid #e1e8e9}th{background:#eef4f4}
tr:hover{background:#fff6dc}svg{width:100%;height:auto}h2{margin:1.4em 0 .3em}p{max-width:66em}
</style><main>"""+svg+"""
<h2>逐项查阅 · 固定 10 题</h2>
<p>点开任意设置。每题 A、B 两批互换。12 题目标中 X09 与 X11 的通过数不足，本页仅显示 10 题诊断。
V0 和 V1 是自动标签。EQ 用原度量，RIDGE 在求解时加阻尼。不同维度与度量间请勿直接比较能量大小。</p>
<p>S 为题集均值能量，G 和 Q 分别为集间、集内差异。D 为同题跨批内积，N 为单批噪声估计，P 为异题内积。
OBS 使用原始两批。EXACT 对通过路径的全部等计数重分求均值。负估计原样保留。</p>
<p>J 为未缩放误差下降。T 和 U 分别为通过路径与全部路径的降本导数，s 为自动通过率导数，L 为负部均值，
k 为留出集局部二次量。delta_J 相对 GLOBAL。最后一表按题平均两种预测方向及四折的数值，每行仍只有一道题。</p>"""
    for d,lab,metric in product((64,32,16),("V0","V1"),("EQ","RIDGE")):
        title = f"{d} 维 · {lab} · {metric}"
        opened = " open" if (d,lab,metric)==(64,"V0","EQ") else ""
        page += f"<details{opened}><summary>{title}</summary>"
        page += table(sel(comp,d,lab,metric),"fold allocation S G Q D N P")
        page += "<h3>留题与同题对照 · 每行 10 题各两向</h3>"
        page += table(sel(preds,d,lab,metric),"fold method J delta_J T U s L k")
        both = [x for x in sel(paths,d,lab,metric) if x["J"]]
        per = []
        for x in sorted({r["target"] for r in both}):
            row = dict(question=x)
            for method in METHODS:
                items = [r for r in both if r["target"]==x and r["method"]==method]
                check(len(items)==8)
                for k in ["T","s"]:
                    row[method+"_"+k] = mean(float(r[k]) for r in items)
            per.append(row)
        check(len(per)==10)
        page += "<h3>每题的条件降本和通过率导数</h3>"+table(per," ".join(per[0]))+"</details>"
    page += "</main></html>"
    dest.mkdir(parents=True,exist_ok=True)
    for name,content in [("readout.json",json.dumps(result,indent=2)),("overview.svg",svg),("review.html",page)]:
        with (dest/name).open("x",encoding="utf8",newline="\n") as file:
            file.write(content+"\n")


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
