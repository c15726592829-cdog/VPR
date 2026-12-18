"""Build the GitHub overview and a self-contained, offline audit of all 64 pairs."""
from pathlib import Path
import csv
import json
import sys


def table(root, name):
    with (root / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def assemble(root):
    evidence = json.loads((root / "numerical_results.json").read_bytes())
    reps = table(root, "replicates")
    gates = table(root, "diagnostics")
    items = table(root, "item_repeats")
    panels = {}
    for split in ("seen", "unseen"):
        records = []
        for k in range(64):
            r = str(k)
            metrics = [x for x in reps if x["rep"] == r and x["split"] == split]
            pair = {}
            for mode in ("SAFE", "ROBUST"):
                row, = [x for x in metrics if x["mode"] == mode]
                pair[mode] = [int(float(row["joint"])), int(float(row["fallback"])),
                              round(float(row["harm"]) * 40)]
            base, = [x for x in metrics if x["mode"] == "AUTO"]
            after, = [x for x in metrics if x["mode"] == "ROBUST"]
            cal, = [x for x in gates if x["rep"] == r and x["split"] == "cal"]
            grid, = [x for x in gates if x["rep"] == r and x["split"] == split]
            losses = [[float(v["i"]), float(v["success_delta"])*100] for v in items
                      if v["rep"] == r and v["split"] == split and float(v["success_delta"]) < 0]
            if len(losses) != pair["ROBUST"][2] or (cal["gate"] == "accepted") == bool(pair["ROBUST"][1]):
                raise ValueError((split, k))
            records.append(dict(r=k, old=pair["SAFE"], now=pair["ROBUST"], gate=cal["gate"],
                                losses=losses, changed=int(grid["changed"]), room=int(cal["room"]),
                                success=100*float(after["success_delta"]),
                                fee=-100*float(after["fee_delta"])/float(base["cost"])))
        data = evidence["results"][split]
        for name, label in (("SAFE", "old"), ("ROBUST", "now")):
            for idx, metric in enumerate(("joint_count", "fallback_count", "harm_count")):
                if sum(r[label][idx] for r in records) != data["policies"][name][metric]:
                    raise ValueError(metric)
        panels[split] = dict(rows=records, cells=data["cells"])
    return panels


def overview(rows):
    marks = []
    def label(x, y, s, size=16, color="#334967", weight=400):
        marks.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}">{s}</text>')

    def box(x, y, color, w=20, h=20):
        marks.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>')

    ink, green, amber, gray = "#102c43", "#007e74", "#cb7128", "#d8e1e8"
    label(38, 38, "VPR    /    S3    +    E002    /    ROBUST01      •      合成留出题", 15, green, 700)
    label(38, 85, "同一批训练，哪些策略能保住成功率并降费？", 31, ink, 700)
    for j, (color, title) in enumerate([(green, "同时达标"), (amber, "已采用但未同时达标"), (gray, "整套回退")]):
        x = [38, 176, 410][j]
        box(x, 114, color, 15, 15)
        label(x+24, 128, title, 15)
    label(613, 128, "同一位置代表同一次训练，按行从 0 到 63", 15)
    for j, (key, title) in enumerate([("old", "SAFE"), ("now", "ROBUST")]):
        x = [38, 565][j]
        box(x-10, 158, "#f2f6f9", 505, 277)
        label(x+12, 194, title, 22, ink, 700)
        for i, trial in enumerate(rows):
            win, back, _ = trial[key]
            box(x+12+(i%8)*26, 212+(i//8)*26, green if win else gray if back else amber, 22, 22)
        for i, (title, total) in enumerate([("同时达标", 64), ("整套回退", 64), ("受损题次", 2560)]):
            n = sum(trial[key][i] for trial in rows)
            label(x+255, 233+73*i, title, 16)
            label(x+255, 266+73*i, f"{n} / {total:,}", 29, green if i == 0 else ink, 700)
    label(38, 476, "稳定性仍待验证", 20, ink, 700)
    label(215, 476, "ROBUST 达标率的单侧 99% 下界恰为 50%，预登记要求严格超过 50%。", 17)
    label(38, 512, "每次训练评估 40 道合成题。各题先对 3 档单价与 2 档额度取平均，再与同次原网络 AUTO 比较。", 15)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="540" viewBox="0 0 1090 540" '
            'font-family="Segoe UI, Microsoft YaHei, sans-serif" role="img" aria-label="64 次训练的配对结果">'
            '<rect width="1090" height="540" fill="#ffffff"/>\n' + "\n".join(marks) + "\n</svg>\n")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ROBUST01 · 逐次对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#142f45;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1100px;margin:auto;padding:30px 22px}h1{margin:6px 0 10px;font-size:clamp(24px,4vw,34px)}
p{color:#4c6075;margin:8px 0 16px}small{color:#006a61;font-weight:bold;letter-spacing:.1em}
nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
select{padding:8px 10px;border:1px solid #b7cad5;border-radius:6px;background:white;color:inherit;font:inherit}
article{background:white;border-radius:14px;padding:16px 20px;margin:18px 0;box-shadow:0 3px 12px #0f284708}
.wrap{overflow-x:auto;max-height:62vh}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}
td,th{text-align:right;font-size:14px;padding:10px 12px;border-bottom:1px solid #dde5ee}
th{position:sticky;top:0;background:#ecf2f6}td:last-child,th:last-child{text-align:left}td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#f6fafb}.win{color:#006f62;font-weight:650}.loss{color:#a5381e}.keep{color:#526a82}
#stats{display:flex;flex-wrap:wrap;gap:12px 40px}strong{font-size:23px;color:#007267;display:block}
#count{margin-left:auto;font-weight:bold}footer{font-size:14px;color:#52687a}a{color:#006e64}
</style><main><small>VPR　 /　 S3　 /　 ROBUST01　 ·　 e002-robust01-001</small>
<h1>64 次训练，逐次检查省下了什么</h1>
<p>成功率和费用均与同次原策略 AUTO 相比。成功率不降、全路径费用严格下降才算同时达标。主测试的达标率下界为 50%，未超过预登记门槛。</p>
<nav><label>题集 <select id="split"><option value="seen">主测试 · 原价格</option><option value="unseen">插值检查 · 新价格</option></select></label>
<label>查看 <select id="filter"><option value="all">全部训练</option><option value="harm">ROBUST 有受损题</option>
<option value="fallback">ROBUST 整套回退</option><option value="recovered">SAFE 回退后恢复达标</option>
<option value="material">成功不降且节费至少 1%</option></select></label><span id="count" aria-live="polite"></span></nav>
<article id="stats"></article><p>上方总计始终保留 64 次训练。表格最后一列列出受损题的特征值及成功率变化，单位为百分点。</p>
<div class="wrap"><table><thead><tr><th>编号</th><th>SAFE</th><th>ROBUST</th><th>成功差 / 百分点</th><th>节费</th><th>改变格数</th><th>受损题数<br>旧 → 新</th><th>退步明细或回退原因</th></tr></thead><tbody id="body"></tbody></table></div>
<p id="note"></p>
<footer>同一题对所有价格和额度等权平均。回退原因属事后分析。节费百分比按每次训练自身的 AUTO 计算，汇总报告按两组总体均值之比计算。模拟费用不代表实际模型开销。<a href="REPORT.md">阅读报告</a></footer>
</main><script>
const data=__JSON__, el=id=>document.getElementById(id);
const reason={accepted:'—',no_local_proposal:'无合格局部提案',margin:'校准余量不足',negative_gain:'校准成功差为负',fee:'校准未省费'};
const status=v=>v[0]?'<td class="win">达标</td>':v[1]?'<td class="keep">回退</td>':'<td class="loss">未达标</td>';
const sign=x=>(x>0?'+':'')+x.toFixed(6);
function render(){
 const p=data[el('split').value], all=p.rows, sum=(k,i)=>all.reduce((n,r)=>n+r[k][i],0);
 const list=all.filter(r=>({all:true,harm:r.now[2]>0,fallback:r.now[1],recovered:r.old[1]&&r.now[0],material:r.now[0]&&r.fee>=1})[el('filter').value]);
 el('count').textContent='显示 '+list.length+' / 64 次';
 el('stats').innerHTML=['同时达标 / 64','整套回退 / 64','受损题次 / 2,560'].map((s,i)=>'<div>'+s+'<strong>'+sum('old',i)+' → '+sum('now',i)+'</strong></div>').join('')+'<div>比较顺序<strong>SAFE → ROBUST</strong></div>';
 el('body').innerHTML=list.map(r=>'<tr><td>'+r.r+'</td>'+status(r.old)+status(r.now)+'<td>'+sign(r.success)+'</td><td>'+r.fee.toFixed(3)+'%</td><td>'+r.changed+'/'+p.cells+'</td><td>'+r.old[2]+' → '+r.now[2]+'</td><td>'+(r.losses.length?'<span class="loss">'+r.losses.map(v=>v[0]+'（'+sign(v[1])+'）').join('<br>')+'</span>':reason[r.gate])+'</td></tr>').join('');
 el('note').textContent='筛选范围内 ROBUST 有 '+list.reduce((n,r)=>n+r.now[2],0)+' 个受损题次。每次训练含 40 题，编号从 0 开始。';
}
el('split').onchange=el('filter').onchange=render;render();
</script></html>
"""


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    panels = assemble(source)
    chart = overview(panels["seen"]["rows"])
    html = PAGE.replace("__JSON__", json.dumps(panels, allow_nan=False, separators=(",", ":")))
    for name, content in (("overview.svg", chart), ("explore.html", html)):
        with (dest / name).open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
