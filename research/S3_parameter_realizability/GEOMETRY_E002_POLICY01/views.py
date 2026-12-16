"""Render offline review views and post-hoc diagnostics using the sealed tables."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys
from xml.etree import ElementTree


def read(folder,file):
    f = folder/file
    with (gzip.open(f,"rt",encoding="utf8") if file.endswith(".gz") else f.open(encoding="utf8")) as h:
        return list(csv.DictReader(h))


def panels(folder,loss):
    data = defaultdict(list)
    tag = lambda r:(r["step"],r["rep"],r["i"],r["l"],r["b"])
    outcomes = {tag(r):r for r in read(folder,"evaluations.csv.gz")
                if r["arm"]=="FULL" and r["mode"]=="sample"}
    for r in loss:
        k,rep,i,l,b = tag(r)
        other = outcomes.pop(tag(r))
        data["_".join((k,i,l,b))].append([int(rep),*[round(float(r[s]),10) for s in
                       ["first","current_first_gain","optimal_first_gain","net"]],
                       *[round(float(other[s]),10) for s in ["second","success","cost"]]])
    if outcomes or len(data)!=300 or not all(len(r)==16 for r in data.values()):
        raise ValueError("incomplete panel")
    return data


def report(folder,loss):
    results = {}
    for step in ("0","128","512"):
        rows = [r for r in loss if r["step"]==step and r["l"] in ("20","60","120")]
        avg = lambda field:mean(float(r[field]) for r in rows)
        best = .7+mean(max(0.,float(r["current_first_gain"])) for r in rows)
        opt = .7+mean(max(0.,float(r["optimal_first_gain"])) for r in rows)
        if best<avg("net")-1e-12 or best>opt+1e-12:
            raise ValueError("first-step envelope")
        results[step] = dict(n=len(rows),actual=avg("net"),perfect_first_current_suffix=best,
                              optimal=opt,early_fraction=avg("stop_early")/avg("regret"),
                              fraction_recoverable_by_first_only=(best-avg("net"))/avg("regret"))
    rows = [r for r in read(folder,"evaluations.csv.gz") if r["step"]=="512" and r["mode"]=="sample"
            and r["arm"]=="FULL" and r["l"] in ("20","60","120")]
    results["shortfall"] = {str(t):sum(float(r["shortfall"])>t for r in rows) for t in [1e-12,.001,.01]}
    results["max_shortfall"] = max(float(r["shortfall"]) for r in rows)
    results["scope"] = "POST_HOC_SEEN_PRICES_DESCRIPTIVE"
    return results


def chart(folder,doc):
    raw = read(folder,"seed_summary.csv.gz")
    seeds = [r for r in raw if (r["arm"],r["mode"],r["step"],r["subset"])==("FULL","sample","512","seen")]
    if len(seeds)!=16:
        raise ValueError("seeds")
    navy,muted,teal,orange,blue = "#122e44","#466477","#006d66","#ae492a","#335f9e"
    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="728" viewBox="0 0 1090 728" role="img" aria-labelledby="title desc">',
             '<title id="title">学习者何时主动获取信息</title>',
             '<desc id="desc">16 次训练中一半的首次探查概率低于千分之一。保留当前后续策略时，单独修正第一步的收益有限。</desc>',
             '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    def box(x,y,w,h,c,r=5):
        items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def txt(x,y,v,size=17,c=navy,weight=500,align="start"):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" '
                     f'text-anchor="{align}">{v}</text>')
    box(0,0,1090,728,"#f2f5f6",0)
    txt(46,39,"VPR    /    POLICY01      ·      合成策略实验",16,teal,700)
    txt(46,88,"学会了看价格，但还没有稳定学会何时取证",32,navy,700)
    box(37,116,1016,275,"white",14)
    txt(61,154,"每次训练后，模型有多大概率主动查看第一条线索？",21,navy,700)
    txt(1024,154,"16 次独立训练   ·   各 60 个留题条件",15,muted,500,"end")
    for n in (0,10,20,30):
        y = 334-4*n
        box(90,y,938,1,"#dae4e8",0)
        txt(82,y+5,f"{n}%",14,muted,400,"end")
    for row in seeds:
        i = int(row["rep"])
        p = float(row["first"])
        x = 118+58*i
        c = orange if p<.001 else teal
        if p>=.001:
            box(x-18,334-400*p,36,400*p,c,3)
        else:
            items.append(f'<circle cx="{x}" cy="334" r="4" fill="{c}"/>')
        txt(x,322-400*p,"极低" if p<.001 else f"{p:.1%}",14,c,650,"middle")
        txt(x,361,str(i),15,muted,500,"middle")
    box(37,407,1016,242,"white",14)
    txt(61,449,"只改善第一次决策，最多能挽回多少净回报？",21,navy,700)
    txt(1024,449,"事后诊断   ·   横轴起点为立即作答 0.7000",15,muted,500,"end")
    for n,(k,label,col) in enumerate([("actual","训练所得策略",teal),
             ("perfect_first_current_suffix","仅第一步改为最优",blue),("optimal","所有步骤都最优",navy)]):
        y = 489+53*n
        val = doc["512"][k]
        txt(61,y+18,label,18)
        box(294,y,621,22,"#e7edef",3)
        box(294,y,621*(val-.7)/.035,22,col,3)
        txt(1018,y+18,f"{val:.5f}",19,col,650,"end")
    txt(46,682,"“极低”指首次探查概率低于 0.1%。净回报为终局成功率减去预期探查费用。",16,muted)
    txt(46,709,"使用训练中见过的价格和未参加训练的题目特征。结果只适用于本轮小型合成系统。",16,muted)
    items.append("</g></svg>")
    svg = "\n".join(items)
    ElementTree.fromstring(svg)
    return svg


if __name__=="__main__":
    source,output = map(Path,sys.argv[1:])
    output.mkdir(parents=True,exist_ok=True)
    loss = read(source,"loss_accounting.csv")
    doc = report(source,loss)
    raw = json.dumps(panels(source,loss),separators=(",",":"),allow_nan=False)
    html = Path(__file__).with_name("explore.template.html").read_text(encoding="utf8")
    for name,text in (("overview.svg",chart(source,doc)),("explore.html",html.replace("{{DATA}}",raw)),
                      ("root_only.json",json.dumps(doc,indent=2,allow_nan=False))):
        with (output/name).open("x",encoding="utf8",newline="\n") as h:
            h.write(text.rstrip()+"\n")
