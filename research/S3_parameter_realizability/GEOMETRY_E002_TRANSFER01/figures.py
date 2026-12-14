"""Render anonymous transfer matrices and split summaries as offline SVG / HTML."""
import csv
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def svg(folder, label, method):
    with (folder/"pairs.csv").open(encoding="utf8",newline="") as handle:
        pairs=[r for r in csv.DictReader(handle) if r["label"]==label and r["method"]==method]
    stats=json.loads((folder/"summary.json").read_text(encoding="utf8"))
    M=[[0.]*12 for _ in range(12)]
    low=set()
    for r in pairs:
        i,j=int(r["A_source"][1:]),int(r["B_target"][1:])
        M[i][j]+=float(r["value"])/3
        if min(int(r["n_A"]),int(r["n_B"]))<2:
            low.add((i,j))
    head=f"{label}/{method}/"
    stat=stats[head+"mean"]
    if len(pairs)!=432 or abs(sum(map(sum,M))-stat["B_W"]["original"])>1e-10:
        raise ValueError("allocation")
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 816" width="1280" height="816" role="img">',
           f'<title>{label} · {method} · 题间分解与 512 次交换</title>',
           '<rect width="1280" height="816" rx="18" fill="#fbfaf6"/>',
           '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#172c3c">']
    def txt(x,y,t,size=17,color="#172c3c",anchor="start",weight=400):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
    def line(x,y,X,Y,color="#d2d9db",width=1):
        parts.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke-width="{width}" stroke="{color}"/>')
    def ink(v):
        return "#b84020" if v<0 else "#00746b"
    txt(40,44,"VPR   /   S3     +     E002  TRANSFER01",16,"#526976",weight=600)
    txt(1236,44,f"{label}     ·     {method}     ·     G32",18,"#526976","end",600)
    txt(40,92,"哪些题的拟合信号影响了另一批的同题成本？",31,weight=700)
    line(40,117,1236,117)
    txt(40,154,"A 批来源 ↓      B 批评价对象 →",19,weight=600)
    txt(644,155,"行和",15,"#526976","middle")
    for i in range(12):
        k=f"X{i:02}"
        txt(103+43*i,188,k,14,"#526976","middle")
        txt(39,220+43*i,k,15,"#526976")
        r=sum(M[i])
        txt(644,220+43*i,f"{r:+.3f}",15,ink(r),"middle",650)
        for j in range(12):
            v=M[i][j]
            x,y=83+43*j,194+43*i
            title=f"A X{i:02} → B X{j:02}   {v:+.6f}"
            if (i,j) in low:
                title+=" （支持不足）"
                color="#e6e8e6"
                opacity=1
            else:
                color=ink(v)
                opacity=min(1,math.sqrt(abs(v)/.21))
            outline='#344754' if i==j else 'none'
            parts.append(f'<g><title>{title}</title><rect x="{x}" y="{y}" width="40" height="40" rx="3" fill="{color}" fill-opacity="{opacity:.4f}" stroke="{outline}" stroke-width="1.6"/>')
            if (i,j) in low:
                line(x+15,y+20,x+25,y+20,"#889698",1.4)
            elif abs(v)>=.05:
                txt(x+20,y+25,f"{v:.2f}".replace("0.",".",1),14,"white" if opacity>.65 else "#172c3c","middle",600)
            parts.append("</g>")
    txt(40,735,"16 / 32 / 64 维等权平均，行和保留原有缩放。",16,"#526976")
    txt(40,772,"■ 负贡献",16,ink(-1),weight=600)
    txt(154,772,"■ 正贡献",16,ink(1),weight=600)
    txt(272,772,"□ 同一题",16)
    txt(390,772,"─ 成功不足两条",16,"#526976")
    line(698,141,698,779)
    txt(732,155,"原分批的同题成本下降率",20,weight=600)
    for x,field,desc in [(732,"diagonal","同题来源"),(905,"off_diagonal","跨题来源"),(1085,"B_W","合计")]:
        v=stat[field]["original"]
        txt(x,213,f"{v:+.3f}",31,ink(v),weight=650)
        txt(x,245,desc,16,"#526976")
    line(732,277,1236,277)
    txt(732,318,"同一批路径，512 次重新分配",20,weight=600)
    txt(732,350,"线段为 2.5% 至 97.5% 分位，圆点为原读数。",16,"#526976")
    X=lambda v:1030+101*v
    for n in (-2,-1,0,1):
        line(X(n),380,X(n),637,"#879298" if n==0 else "#d5dddc",1.5)
        txt(X(n),663,n,16,"#526976","middle")
    for i,d in enumerate(("16","32","64","mean")):
        r=stats[head+d]["B_W"]
        lo,med,hi=r["q"]
        if not (800<=X(lo)<X(hi)<=1238):
            raise ValueError("axis")
        p=r["original"]
        y=407+67*i
        txt(733,y+5,d+" 维" if i<3 else "等权",16,weight=600)
        line(X(lo),y,X(hi),y,"#b7c6ce",8)
        line(X(med),y-12,X(med),y+12,"#22384b",3)
        parts.append(f'<circle r="8" cx="{X(p)}" cy="{y}" fill="{ink(p)}" stroke="white" stroke-width="2"><title>原值 {p:+.4f}，中位数 {med:+.4f}，分位 [{lo:+.4f}, {hi:+.4f}]</title></circle>')
    txt(732,705,f"等权读数为正 {stat['B_W']['positive']} 次，为负 {stat['B_W']['negative']} 次。",18,weight=600)
    txt(732,741,"短竖线为中位数。交换共用 768 条路径。",16,"#526976")
    txt(732,773,"事后探索 · 局部导数 · 未更新模型",16,"#526976")
    parts.append("</g></svg>")
    data="\n".join(parts)
    ET.fromstring(data)
    return data


def render(folder):
    charts=[svg(folder,lab,m) for lab in ("V0","V1") for m in ("D3","D1")]
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
          '<title>VPR · 跨批方向诊断</title><style>body{max-width:1280px;margin:24px auto;padding:0 14px;font:16px/1.7 system-ui;color:#193349;background:#eaf0ef}section{display:none;margin:16px 0;overflow:auto}svg{display:block;width:100%;min-width:890px;height:auto}label{display:inline-block;padding:6px 12px;border-radius:6px;cursor:pointer}input:checked+label{background:#193349;color:white}</style><body>']
    for i,lab in enumerate(("V0 总体等值","V0 自由","V1 总体等值","V1 自由")):
        checked=' checked' if i==0 else ''
        html.append(f'<input id="i{i}" type="radio" name="panel"{checked}><label for="i{i}">{lab}</label>')
    html.append('<style>'+''.join(f'#i{i}:checked~#s{i}{{display:block}}' for i in range(4))+'</style>')
    html.extend(f'<section id="s{i}">{img}</section>' for i,img in enumerate(charts))
    html.append('<p>选择标签与方向，悬停查看矩阵单元或原分批读数。色深按贡献绝对值的平方根变化，四张图使用相同标尺。灰格在聚合时按经验零贡献处理。换分范围只描述固定数据池的敏感性。</p></body></html>')
    for name,text in (("transfer.svg",charts[0]),("explore.html","\n".join(html))):
        data=(text+"\n").encode("utf8")
        dest=folder/name
        if dest.exists():
            if data!=dest.read_bytes():
                raise ValueError("Figure mismatch")
        else:
            with dest.open("xb") as f:
                f.write(data)


if __name__=="__main__":
    render(Path(sys.argv[1]))
