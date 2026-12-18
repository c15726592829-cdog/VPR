"""Render paired effects with pointwise intervals. Stdlib only."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
data = json.loads((root / "results.json").read_bytes())["expected"]
panels = [("success_delta", "success_ci", -18, 18, 375, 220, "Success change (pp)"),
          ("saving", "saving_ci", -3, 13, 735, 185, "Token savings (%)")]
rows = [("KL","Constrained KL"), ("fixed","Fixed compact + cool"), ("cool","Cool only"),
        ("compact","Compact only"), ("prior","Uniform mix"), ("unconstrained","No success floor"),
        ("LP","No regularizer"), ("quadratic","Quadratic"), ("projected","CFVO marginal")]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 635" width="1100" height="635">',
       '<title>Paired Qwen effects on 384 questions, relative to the standard arm</title>',
       '<rect width="1100" height="635" fill="#f8fafc"/>',
       '<g font-family="Arial, sans-serif" font-size="16" fill="#132d43">']


def text(x, y, label, fix="start", size=16, color="#132d43", weight=400):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{fix}" font-size="{size}" '
               f'font-weight="{weight}" fill="{color}">{label}</text>')


text(24, 40, "Can a routing policy save tokens without losing accuracy?", size=26, weight=700)
text(24, 72, "Qwen2.5-1.5B-Instruct   /   384 held-out questions   /   Pairwise vs standard", color="#43566a")
text(772, 72, "● V0 primary", color="#00676d", weight=700)
text(912, 72, "◆ V1 sensitivity", color="#b4461e", weight=700)
out.append('<rect x="12" y="148" width="1076" height="48" rx="6" fill="#deeff1"/>')
for i, (name, label) in enumerate(rows):
    y = 172 + 49*i
    text(24, y+5, label, weight=700 if i == 0 else 400)
    out.append(f'<path d="M17 {y+24}H1082" stroke="#cbd6e1"/>')
for idx, (metric, interval, low, high, xmid, width, title) in enumerate(panels):
    xmid += 70 if idx else 35

    def xp(a):
        return round(xmid + width*(a-(low+high)/2)/(high-low), 2)

    text(xmid, 113, title, "middle", 18, weight=700)
    for u in ((-18,-9,0,9,18) if not idx else (-3,0,5,10,13)):
        x = xp(u)
        text(x, 138, str(u), "middle", 14)
        color = "#526e83" if u == 0 else "#d3dce6"
        out.append(f'<path d="M{x} 147V588" stroke="{color}" stroke-width="{1.5 if not u else 1}"/>')
    for i, (name, _) in enumerate(rows):
        for v, lab in enumerate(["v0","v1"] if not idx else ["v0"]):
            row = data[lab]["versus_standard"][name]
            mid = 100*row[metric]
            x = xp(mid)
            a, b = [xp(t*100) for t in row[interval]]
            y = 172 + 49*i + (0 if idx else (9 if v else -9))
            color = "#35567c" if idx else ("#b4461e" if v else "#00676d")
            out.append(f'<path d="M{a} {y}H{b}M{a} {y-4}v8M{b} {y-4}v8" stroke-width="2" stroke="{color}"/>')
            shape = (f'<path d="M{x} {y-5}l5 5-5 5-5-5z"' if v else f'<circle cx="{x}" cy="{y}" r="4.5"')
            out.append(shape+f' fill="{color}"/>')
            text(xp(high)+24,y+5,f"{mid:+.2f}",size=15,color=color,weight=700 if not i else 400)
text(24, 617, "Positive favors candidate. Intervals are 95% question bootstrap ranges. Both verifiers use the same token counts.",
     size=15, color="#43566a")
out.append("</g></svg>")
(root / "paired_effects.svg").write_bytes(("\n".join(out)+"\n").encode())
