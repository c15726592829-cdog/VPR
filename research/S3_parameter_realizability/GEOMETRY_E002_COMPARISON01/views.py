"""Render comparison graphics from archived files, with no external scripts or data."""
import csv
import json
from pathlib import Path
import sys


def load(folder):
    def read(name):
        with (folder/name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    rows = read("paired.csv")
    groups = {}
    for r in read("contrasts.csv"):
        tag = r["split"]+r["pair"]
        sample = [x for x in rows if x["split"]+x["pair"]==tag]
        pts = [[int(x["rep"]),100*float(x["ds"]),-1000*float(x["dc"]),
                round(float(x["harm"])*40),int(float(x["joint"]))] for x in sample]
        if [v[0] for v in pts]!=list(range(64)) or sum(x[4] for x in pts)!=int(r["joint_n"]):
            raise ValueError(tag)
        groups[tag] = dict(points=pts,success=100*float(r["ds"]),saving=-1000*float(r["dc"]),
                           joint=int(r["joint_n"]),harms=int(r["harms"]),status=r["status"])
    return groups


def svg(groups):
    marks = []
    ink, gray, teal, orange = "#0d2d45","#4f6273","#087b6a","#c55c30"
    def label(x,y,text,size=15,color=gray,bold=False,anchor="start"):
        marks.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{700 if bold else 400}" '
                     f'font-size="{size}" text-anchor="{anchor}">{text}</text>')

    def line(x,y,u,v,c):
        marks.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}" fill="none"/>')

    label(35,34,"VPR    /    COMPARISON01     ·     合成留出题    /    64 次配对训练",14,teal,True)
    label(35,78,"加入变分重加权后，节省的查询费伴随成功率下降",30,ink,True)
    label(35,111,"每个圆点代表一次训练，菱形为均值。右上方浅绿区代表成功率不降且费用严格降低。")
    for col,(key,title) in enumerate([("CA","自主策略　C − A"),("GF","元推理　G − F")]):
        data = groups["main"+key]
        x0 = 33+col*550
        x = lambda v:x0+77+v*17
        y = lambda v:244-v*72
        label(x0,163,title,21,ink,True)
        label(x0+505,163,str(data["joint"])+" / 64 同时达标",17,teal,True,"end")
        marks.append(f'<rect x="{x(0)}" y="{y(.5)}" width="408" height="36" fill="#dff3ea"/>')
        for j in (0,-1,-2,-3):
            line(x(-1),y(j),x(24),y(j),"#9daebb" if j==0 else "#dce3e9")
            label(x(-1)-9,y(j)+5,str(j),14,gray,False,"end")
        for j in (0,6,12,18,24):
            line(x(j),y(-3.25),x(j),y(.5),"#9daebb" if j==0 else "#e1e9ef")
            label(x(j),501,str(j),14,gray,False,"middle")
        label(x0,194,"成功率变化（百分点）",14)
        label(x0+280,528,"每千次求解节省的模拟费用",14,gray,False,"middle")
        for rep,ds,dc,_,joint in sorted(data["points"],key=lambda p:p[4]):
            if not (-3.25<=ds<=.5 and -1<=dc<=24):
                raise ValueError("range")
            color = teal if joint else orange
            marks.append(f'<circle cx="{x(dc):.4f}" cy="{y(ds):.4f}" r="4.6" fill="{color}" '
                         f'opacity="0.74"><title>r={rep}  ΔS={ds:.9g} pp  saving={dc:.9g}</title></circle>')
        marks.append(f'<path d="M0 -10 L10 0 L0 10 L-10 0 Z" fill="{ink}" stroke="white" stroke-width="2" '
                     f'transform="translate({x(data["saving"]):.4f} {y(data["success"]):.4f})"/>')
        label(x0+27,568,f'均值　{data["success"]:+.3f} 个百分点　 /　 节省 {data["saving"]:.3f}',18,ink,True)
    label(35,609,"靠近原点的重复会重叠。按未舍入数值判定。计费包括失败路径，不含构造配对反馈的训练开销。",14)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="634" viewBox="0 0 1120 634" '
            'font-family="Segoe UI, Microsoft YaHei, sans-serif" role="img" aria-label="变分重加权对照">'
            '<rect width="1120" height="634" fill="white"/>\n'+"\n".join(marks)+"\n</svg>\n")


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VPR · 训练重复与逐题损失</title>
<style>
body{background:#f3f6f8;color:#10314b;margin:0;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1050px;margin:auto;padding:30px 22px}small,b{color:#00685e;font-weight:700}
h1{font-size:clamp(23px,4vw,34px);margin:7px 0}p{color:#40596c}nav,.cards{display:flex;gap:14px;flex-wrap:wrap}
select{padding:8px;border:1px solid #b8c7d1;border-radius:6px;background:white;font:inherit;color:inherit}
.cards{margin:18px 0}.cards div{background:white;border-radius:12px;padding:13px 18px;flex:1;min-width:156px}
strong{display:block;color:#006b60;font-size:23px}strong.down{color:#ab461c}
.wrap{overflow:auto;max-height:55vh}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums;background:white}
th,td{text-align:right;border-bottom:1px solid #dce5eb;padding:9px 14px}th{background:#e6edf2;position:sticky;top:0}
tr:hover{background:#fff7eb}a{color:#00685e}.miss{color:#ab461c}
</style><main><small>VPR　 /　 COMPARISON01　 ·　 CPU 合成实验</small>
<h1>加入指数倾斜，模型少花了多少，答对了多少？</h1>
<p>选择同一个决策机制，对比加入、移除变分项，或替换成它的一阶近似。成功率差以百分点计。节省费用为正代表更省，包含未成功路径。</p>
<nav><select id="arm" aria-label="策略对照"><option value="CA">C − A　自主策略加变分</option>
<option value="GF">G − F　元推理加变分</option><option value="CH">C − H　自主策略，指数对线性</option>
<option value="GI">G − I　元推理，指数对线性</option></select>
<select id="split" aria-label="评估场景"><option value="main">主测试</option><option value="price">新价格</option><option value="weak">线索可靠性下降</option></select>
<select id="filter" aria-label="筛选重复"><option value="all">全部训练</option><option value="drop">成功率下降</option>
<option value="hit">同时达标</option><option value="cost">未能降费</option></select></nav>
<div id="cards" class="cards"></div><p id="note" aria-live="polite"></p>
<div class="wrap"><table><thead><tr><th>训练编号</th><th>成功差（百分点）</th><th>每千次节费</th><th>受损题数 / 40</th><th>同时达标</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>仅主测试参与预登记判定。表中每行按 40 道新题等权汇总，极小差异以科学计数法显示。<a href="REPORT.md">查看完整报告</a></p></main>
<script>
const data=__DATA__, el=k=>document.getElementById(k);
const fmt=x=>x===0?'0':Math.abs(x)<.0001?x.toExponential(5):x.toFixed(6);
function render(){
 const g=data[el('split').value+el('arm').value],f=el('filter').value;
 const rows=g.points.filter(([r,s,c,n,j])=>f==='all'||(f==='drop'&&s<0)||(f==='hit'&&j)||(f==='cost'&&c<=0));
 el('cards').innerHTML=[['平均成功差',g.success.toFixed(4),g.success<0],['每千次节费',g.saving.toFixed(4),g.saving<=0],['同时达标',g.joint+' / 64'],['受损题次',g.harms+' / 2,560']].map(([k,v,d])=>'<div>'+k+'<strong class="'+(d?'down':'')+'">'+v+'</strong></div>').join('');
 el('note').textContent='汇总包含全部重复。按当前条件显示 '+rows.length+' / 64 次训练。';
 el('rows').innerHTML=rows.map(([r,s,c,n,j])=>'<tr><td>'+r+'</td><td class="'+(s<0?'miss':'')+'">'+fmt(s)+'</td><td>'+fmt(c)+'</td><td>'+n+'</td><td>'+(j?'<b>达标</b>':'未达标')+'</td></tr>').join('')||'<tr><td colspan="5">没有符合条件的训练重复</td></tr>';
}
for(const k of ['split','arm','filter'])el(k).onchange=render;render();
</script></html>
"""


if __name__=="__main__":
    root,dest = map(Path,sys.argv[1:])
    groups = load(root)
    subset = {k:v for k,v in groups.items() if k[-2:] in ("CA","GF","CH","GI")}
    html = PAGE.replace("__DATA__",json.dumps(subset,allow_nan=False,separators=(",",":")))
    dest.mkdir(parents=True,exist_ok=True)
    for name,text in [("overview.svg",svg(groups)),("explore.html",html)]:
        with (dest/name).open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
