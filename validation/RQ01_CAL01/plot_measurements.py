"""Render the PRE01 truncation and fixed-tilt B diagnostics from archived JSON."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def render(folder):
    truncation = json.loads((folder / "truncation_summary.json").read_text(encoding="utf-8"))
    kl = json.loads((folder / "kl_drift_diagnostics.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                        "svg.hashsalt": "cal01-pre01", "axes.spines.top": False,
                        "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.2),
                                     gridspec_kw={"width_ratios": [0.95, 1.35]}, layout="constrained")
    v0 = truncation["V0"]
    slices = [v0[k] for k in ("dataset/gsm8k", "dataset/math", "root", "non_root")]
    names = ["GSM8K", "MATH", "P0", "P1 + P2"]
    bars = left.barh(names, [s["length_fraction"] for s in slices],
                     color=["#2b6984", "#2b6984", "#64735b", "#64735b"])
    left.invert_yaxis()
    left.bar_label(bars, labels=[f"{s['length_count']}/{s['observed']['n']}" for s in slices],
                   padding=5, color="#263440")
    left.xaxis.set_major_formatter(ticker.PercentFormatter(1.0, 0))
    left.set(xlim=(0, .34), xlabel="Share reaching 512 tokens", title="Truncation by dataset and prefix")
    left.grid(axis="x", alpha=.22)
    left.set_axisbelow(True)

    labels = []
    for i, budget in enumerate(kl["overall"]):
        delta = float(budget)
        labels.append(budget)
        right.scatter(i, delta, marker="_", color="#333333", s=190, zorder=4,
                      label="A target" if i == 0 else None)
        values = []
        for group in kl["per_prefix"]:
            point = group["points"][i]
            if point["B_fixed"] and group["question_id"] + "/" + group["prefix_id"] != "gsm8k:train:main:2791/P2":
                values.append(point["B_fixed"]["kl"])
        # Spread exact graphical overlaps by a deterministic horizontal offset.
        frequencies = Counter(round(value, 2) for value in values)
        seen = Counter()
        for j, value in enumerate(sorted(values)):
            band = round(value, 2)
            offset = .06 * (seen[band] - (frequencies[band] - 1) / 2)
            seen[band] += 1
            right.scatter(i + offset, value, color="#2b6984", s=25, alpha=.75,
                          label="Other estimable prefixes" if i == j == 0 else None)
        focus = kl["focus_case"]["points"][i]["B_fixed"]["kl"]
        right.scatter(i, focus, color="#a14327", marker="D", s=38,
                      label="GSM8K 2791 / P2" if i == 0 else None)
    right.set(xticks=range(len(labels)), xticklabels=labels, xlim=(-.35, 3.35), ylim=(-.025, .82),
              xlabel="Target conditional KL in A (nat)", ylabel="Actual conditional KL in B (nat)",
              title="Actual KL after applying A's tilt to B")
    right.grid(axis="y", alpha=.22)
    right.set_axisbelow(True)
    right.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    fig.suptitle("PRE01 · 288 continuations and 15 dual-batch estimable prefixes", fontsize=12)
    target = folder / "pre01_measurement.svg"
    fig.savefig(target, metadata={"Date": None})
    plt.close(fig)
    svg = target.read_text(encoding="utf-8")
    target.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
