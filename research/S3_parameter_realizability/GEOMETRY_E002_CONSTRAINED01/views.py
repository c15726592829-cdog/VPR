"""Render two linked audit views from sanitized, locked tables only."""
import csv
from html import escape
import json
from pathlib import Path
import sys

NAVY = "#172f49"
GREEN = "#007766"
RED = "#b8472b"
BLUE = "#3d65b2"
GRAY = "#617485"


def page(root):
    info = json.loads((root/"numerical_results.json").read_bytes())
    def get(name):
        with (root/(name+".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))
    risk, account = get("risk"), get("account")
    data = {}
    for split, block in info.items():
        group = {}
        for kind in ("rep", "item", "cell"):
            points = []
            for r in account if kind == "rep" else risk:
                if r["split"] != split or r.get("level", "rep") != kind:
                    continue
                if kind == "rep":
                    name = "训练 "+str(int(r["rep"])+1).zfill(2)
                    tag = "回退" if r["choice"] == "-1" else "β = "+str(int(r["choice"])/8)
                else:
                    name = "i = "+r["i"]
                    tag = "全部价格与额度" if kind == "item" else f"单价 {float(r['l'])/1000:.2f} · 上限 {r['b']}"
                points.append([name, tag, float(r["fee_delta"])*1000, float(r["delta"])*100])
            group[kind] = points
        group.update(success=block["success_pp"], cost=block["relative_fee_change"]*100,
                     delta=block["paired"]["cost"]*1000, queries=block["relative_query_change"]*100)
        data[split] = group
    return data


def static(d):
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="550" viewBox="0 0 1100 550">',
              '<rect width="1100" height="550" fill="#f6f8fa" rx="18"/>',
              '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    add = pieces.append
    def text(x, y, t, size=15, color=NAVY, weight=400, align="start"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(t)}</text>')
    text(32, 33, "VPR   /   S3   ·   CONSTRAINED01   /   合成主测试   ·   120 个条件", 14, GRAY, 600)
    text(32, 79, f"平均费用下降 {-d['cost']:.2f}%，平均成功率提高 {d['success']:.4f} 个百分点", 29, NAVY, 700)
    for u, kind in enumerate(("rep", "item")):
        x = 32+u*533
        data = d[kind]
        win = sum(c < 0 and s >= 0 for _, _, c, s in data)
        lost = sum(s < 0 for _, _, c, s in data)
        back = sum(tag == "回退" for _, tag, _, _ in data)
        title = (f"训练重复   /   {win} 次两项达标，{back} 次回退" if u == 0 else
                 f"逐题结果   /   {win} 题两项达标，{lost} 题成功率下降")
        add(f'<rect x="{x}" y="106" width="503" height="376" rx="12" fill="white"/>')
        text(x+20, 140, title, 18, NAVY, 600)
        text(x+20, 170, "成功率差（百分点）", 13, GRAY)
        xl, xr, top, bottom = x+62, x+475, 192, 420
        xt, yt = ([-5, -4, -3, -2, -1, 0, 1, 2], [-.3, -.15, 0, .15, .3, .45]) if not u else (
            [-1.2, -.6, 0, .6, 1.2, 1.8], [-.1, 0, .1, .2, .3])
        def scale(v, ticks, a, b):
            return a+(b-a)*(v-ticks[0])/(ticks[-1]-ticks[0])
        X = lambda v: scale(v, xt, xl, xr)
        Y = lambda v: scale(v, yt, bottom, top)
        add(f'<rect x="{xl}" y="{top}" width="{X(0)-xl}" height="{Y(0)-top}" fill="#e0f4ee"/>')
        for v in xt:
            color = "#8196a7" if v == 0 else "#dbe4e9"
            add(f'<path d="M {X(v)} {top} V {bottom}" stroke="{color}"/>')
            text(X(v), bottom+19, str(v), 12, GRAY, align="middle")
        for v in yt:
            color = "#8196a7" if v == 0 else "#dbe4e9"
            add(f'<path d="M {xl} {Y(v)} H {xr}" stroke="{color}"/>')
            text(xl-9, Y(v)+4, str(v), 12, GRAY, align="end")
        for name, tag, c, s in data:
            if tag == "回退":
                continue
            color = RED if s < 0 else GREEN if c < 0 else BLUE
            add(f'<circle cx="{X(c):.3f}" cy="{Y(s):.3f}" r="5.6" fill="{color}" stroke="white" fill-opacity=".85"><title>{name} · {tag}</title></circle>')
        if back:
            add(f'<circle cx="{X(0)}" cy="{Y(0)}" r="6" fill="{GRAY}" stroke="white"/>')
        text(x+252, 468, "每千条路径费用差    ·    越靠左越省", 14, GRAY, align="middle")
    text(32, 517, "SAFE 减 AUTO", 15, NAVY, 600)
    for x, label, color in ((200, "两项达标", GREEN), (370, "成功率下降", RED), (550, "成功率不降，费用未降", BLUE), (840, "回退重叠在原点", GRAY)):
        add(f'<circle cx="{x}" cy="511" r="5.8" fill="{color}"/>')
        text(x+15, 517, label, 15)
    add("</g></svg>")
    return "\n".join(pieces)+"\n"


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:])
    dataset = page(root)
    template = Path(__file__).with_name("view.html").read_text(encoding="utf8")
    dest.mkdir(exist_ok=True, parents=True)
    html = template.replace("__DATA__", json.dumps(dataset, ensure_ascii=False, allow_nan=False))
    for name, content in [("explore.html", html), ("overview.svg", static(dataset["seen"]))]:
        with (dest/name).open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
