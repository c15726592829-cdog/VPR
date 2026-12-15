"""Offline review figures from the two archived tables. No fitting."""
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def draw(syn, rows, label):
    ink="#183345"
    teal="#027967"
    red="#ac3826"
    gray="#526875"
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="774" viewBox="0 0 1240 774">',
       f'<title>SIGNAL01 · {label} · 样本内能量与跨批一致性</title>',
       '<rect width="1240" height="774" fill="#fbfbf8"/>',
       '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    def text(x,y,t,n=17,color=ink,anchor="start",weight=400):
        a.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
    def line(x,y,x1,y1,c="#d6dfdf",w=1):
        a.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
    text(40,44,"VPR    /    S3    +    SIGNAL01",16,gray,weight=600)
    text(1198,44,"CPU     ·     "+label+"     ·     2026-12-15",16,gray,"end")
    text(40,94,"拟合能量有多大，跨批信号能否重现？",33,weight=700)
    line(40,120,1200,120)
    line(569,147,569,668)
    text(40,167,"同向合成控制",23,weight=650)
    text(40,201,"每题每批 G32。新增维度的真实信号为零。",16,gray)
    text(40,244,"● 噪声能量 N 的精确期望",16,red,weight=600)
    text(301,244,"● 信号 S 的精确期望",16,teal,weight=600)
    for k in (0,10,20,30,40,50):
        line(90,576-5.9*k,515,576-5.9*k)
        text(77,582-5.9*k,k,15,gray,"end")
    for i,d in enumerate((8,16,32,64)):
        x=140+110*i
        r=next(t for t in syn if t["case"]=="aligned" and t["G"]==32 and t["d"]==d)
        y=576-5.9*r["N_truth"]
        if i:
            line(x-110,last,x,y,red,3)
            line(x-110,552.4,x,552.4,teal,3)
        last=y
        for pos,color in ((y,red),(552.4,teal)):
            a.append(f'<circle cx="{x}" cy="{pos}" r="5" fill="{color}"/>')
        text(x,y-15,f'{r["N_truth"]:.2f}',17,red,"middle",600)
        text(x,612,f"{d} 维",16,gray,"middle")
    text(40,656,"信号固定为 4，噪声期望由 5.43 增至 44.26。",17,ink)
    text(603,167,"G32 历史数据的分折诊断",23,weight=650)
    text(603,201,f"{label} · 固定 10 题 · 每批 G24 · 另取 192 条估计度量",16,gray)
    text(603,244,"S / E     负值代表两批方向呈负内积",16,gray,weight=600)
    for j in range(4):
        text(754+j*124,290,f"折 {j}",16,gray,"middle")
    for i,d in enumerate((16,32,64)):
        y=305+78*i
        text(603,y+41,f"{d} 维",18,ink,weight=600)
        for j in range(4):
            r=next(t for t in rows if t["metric"]=="EQ" and t["scope"]=="TEN"
                   and t["label"]==label and int(t["d"])==d and int(t["fold"])==j and t["G"]=="24")
            v=float(r["ratio"])
            x=696+124*j
            color=teal if v>0 else red
            a.append(f'<rect x="{x}" y="{y}" width="116" height="69" fill="{color}" fill-opacity="{.07+abs(v)*.65:.3f}" rx="5"/>')
            text(x+58,y+41,f"{v:+.3f}",20,ink,"middle",600)
    text(603,576,"64 维 · B 批局部 KL 二次量（参考折目标 0.01）",16,gray)
    for j in range(4):
        v=next(float(t["B_kl"]) for t in rows if t["metric"]=="EQ" and t["scope"]=="TEN"
               and t["label"]==label and t["d"]=="64" and int(t["fold"])==j and t["G"]=="24")
        text(754+j*124,612,f"{v:.4f}",18,ink,"middle",600)
    text(603,656,"四折共享样本。12 题整体因两题支持不足而不可估。",17,ink)
    line(40,695,1200,695)
    text(40,740,"左图为合成分布的解析期望。右图为真实路径事后分析，未进行模型更新。",17,gray)
    a.append("</g></svg>")
    svg="\n".join(a)
    ET.fromstring(svg)
    return svg


def run(p):
    syn=json.loads((p/"synthetic_summary.json").read_bytes())
    with (p/"observed.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    a,b=[draw(syn,rows,l) for l in ("V0","V1")]
    html=('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
          '<title>VPR SIGNAL01</title><style>body{font:18px system-ui;color:#183345;max-width:1240px;margin:20px auto;background:#edf2f1;padding:12px}'
          'svg{width:100%;min-width:850px;height:auto}section{display:none;overflow:auto;margin-top:16px}label{padding:6px 14px;cursor:pointer}'
          'input:checked+label{background:#183345;color:white;border-radius:4px}#v0:checked~#a,#v1:checked~#b{display:block}</style><body>'
          '<input type="radio" name="lab" id="v0" checked><label for="v0">V0 主分析</label> '
          '<input type="radio" name="lab" id="v1"><label for="v1">CAL01-V1.0 敏感性</label>'
          f'<section id="a">{a}</section><section id="b">{b}</section>'
          '<p>切换自动判分口径，仅右图随之变化。S / E 是有符号的一致性指标，不能读作成功概率。</p></body></html>')
    for name,body in (("signal.svg",a),("explore.html",html)):
        path=p/name
        data=(body+"\n").encode("utf8")
        if path.exists():
            if path.read_bytes()!=data:
                raise ValueError(name)
        else:
            with path.open("xb") as stream:
                stream.write(data)


if __name__=="__main__":
    run(Path(sys.argv[1]))
