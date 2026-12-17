"""Offline, deterministic views of the archived tables. No fitting or policy evaluation."""
import csv
import gzip
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as XML


def rows(folder, name):
    path = folder / name
    with (gzip.open(path, "rt", encoding="utf8") if name.endswith(".gz")
          else path.open(encoding="utf8")) as handle:
        yield from csv.DictReader(handle)


def overview(folder):
    lookup = {(r["arm"], r["mode"]): r for r in rows(folder, "summary.csv") if r["subset"] == "seen"}
    main, = [r for r in rows(folder, "contrasts.csv") if r["primary"] == "1"]
    text = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="604" viewBox="0 0 1080 604">',
            '<title>同一策略切换停步规则后的成功率与取证费用</title>',
            '<rect width="1080" height="604" fill="#f2f6f8"/>',
            '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#122b44">']
    muted, blue, green, orange = "#46647b", "#214669", "#006b60", "#a64514"

    def label(x, y, s, size=16, col=blue, weight=500, anchor="start"):
        text.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" '
                    f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    label(40, 41, "VPR    /    EXPLORATION01     ·     32 次配对训练     ×     60 个留出条件", 16, green, 650)
    label(40, 91, "价值函数让模型答对更多题，也让它更常付费取证", 32, "#122b44", 700)
    text.append('<rect x="32" y="121" width="1016" height="347" rx="15" fill="white"/>')
    text.append('<rect x="42" y="259" width="996" height="91" rx="9" fill="#edf5f4"/>')
    label(62, 161, "探索安排", 18, muted, 650)
    label(246, 161, "终局成功率", 18, green, 650)
    label(676, 161, "每条路径平均费用", 18, orange, 650)
    for y, arm, name in ((218, "BASE", "常规"), (305, "EARLY", "早期集中"), (392, "SPREAD", "全程分散")):
        label(62, y+5, name, 20, blue, 650)
        if arm == "EARLY":
            label(62, y+29, "主比较", 14, green, 600)
        for x, k, base, width, col in [(246, "success", .71, .02, green),
                                       (676, "cost", .005, .010, orange)]:
            a, b = [float(lookup[arm, mode][k]) for mode in ("AUTO", "VALUE")]
            start, end = (x+316*(v-base)/width for v in (a, b))
            text.append(f'<path d="M{x} {y}h316" stroke="#d2dde4" stroke-width="3"/>')
            text.append(f'<path d="M{start} {y}H{end}" stroke="{col}" stroke-width="4"/>')
            for pos, val, ty, color, fill in ((start, a, y+27, blue, "white"), (end, b, y-13, col, col)):
                text.append(f'<circle cx="{pos}" cy="{y}" r="6" stroke="{color}" stroke-width="3" fill="{fill}"/>')
                label(pos, ty, f"{val:.3%}" if k == "success" else f"{val:.6f}", 16, color, 650, "middle")
    label(62, 450, "空心为自主策略，实心为价值控制。每条横线在同一训练安排下比较两种停步方式。", 15, muted)
    pct = float(main["cost"]) / float(lookup["EARLY","AUTO"]["cost"])
    label(42, 516, f'主比较     成功率 {float(main["success"])*100:+.3f} 个百分点      费用 {pct:+.1%}', 21, blue, 700)
    label(1016, 516, "未达到降本标准", 20, orange, 700, "end")
    label(42, 556, "合成条件下的精确期望。费用为每次单价乘以探查次数，含失败路径，不含价值函数计算开销。", 16, muted)
    label(42, 581, "横线连接两个均值，区间与逐题差异见报告。", 14, muted)
    text.append("</g></svg>")
    svg = "\n".join(text)
    XML.fromstring(svg)
    return svg


def panel(folder):
    data = {}
    def key(row):
        return "_".join(row[k] for k in ("arm", "l", "b", "i"))
    def numbers(row, fields):
        return [round(float(row[s]), 10) for s in fields.split()]
    for r in rows(folder, "deployments.csv.gz"):
        records = data.setdefault(key(r), [[] for _ in range(32)])
        rec = records[int(r["rep"])]
        if len(rec) != (0 if r["mode"] == "AUTO" else 6):
            raise ValueError("deployment mismatch")
        rec.extend(numbers(r, "success cost first second net timing"))
    for r in rows(folder, "decisions.csv.gz"):
        rec = data[key(r)][int(r["rep"])]
        if len(rec) != (12 if r["t"] == "0" else 16 + 4*(1 + int(r["h"]))):
            raise ValueError("history order")
        rec.extend(numbers(r, "predicted gain auto value"))
    if len(data) != 300 or not all(len(x) == (16 if k.split("_")[2]=="1" else 28)
                                   for k, group in data.items() for x in group):
        raise ValueError("coverage")
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    folder, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("explore.template.html").read_text(encoding="utf8")
    for name, content in (("overview.svg", overview(folder)),
                          ("explore.html", template.replace("{{TABLE}}", panel(folder)))):
        with (dest / name).open("x", encoding="utf8", newline="\n") as f:
            f.write(content.rstrip() + "\n")
