"""Prespecified contrasts. Unit of resampling is a complete paired fit."""
from itertools import product
import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require
from .system import MODES

KEYS = ("success", "fee", "queries", "won_fee", "first", "second")
PAIRS = ("BA", "CA", "DA", "EA", "FA", "GA", "HA", "IA", "GF", "CH", "GI")


def risks(a, b):
    diff = a-b
    ds, dc = diff[..., :2].mean(1).T
    items = diff[..., 0].reshape(len(a), 40, -1).mean(2)
    require(np.min(a[..., 0]) > 0 and np.min(b[..., 0]) > 0, "empty success cells")
    def components(z):
        return z[..., 0]/z[..., 0].sum(1, keepdims=True), z[..., 3]/z[..., 0]
    w, c = components(a)
    v, d = components(b)
    within, mix = (v*(c-d)).sum(1), ((w-v)*c).sum(1)
    require(np.max(abs(within+mix-((w*c).sum(1)-(v*d).sum(1)))) < 1e-12, "mix")
    return dict(ds=ds, dc=dc, joint=(ds >= 0) & (dc < 0), harm=(items < 0).mean(1),
                loss=np.maximum(-items, 0).mean(1), worst=items.min(1), within=within, mix=mix,
                delta_queries=diff[..., 2].mean(1), cell_harm=(diff[..., 0] < 0).mean(1)), items


def classify(ds, dc, low, high):
    if ds < 0 or dc >= 0:
        return "NOT_MET"
    return "SUPPORTED" if low >= 0 and high < 0 else "INSUFFICIENT_EVIDENCE"


def bootstrap(cfg):
    spec = cfg["bootstrap"]
    draw = np.random.default_rng(spec["seed"]).integers(0, cfg["reps"],
                      (spec["n"], cfg["reps"]), dtype=np.int64)
    freq = np.zeros(draw.shape)
    np.add.at(freq, (np.arange(len(draw))[:, None], draw), 1./cfg["reps"])
    return freq


def analyse(cfg, blocks, grids, gates):
    freq = bootstrap(cfg)
    tail = cfg["bootstrap"]["tail"]
    summary, contrasts, reps, risk, strata = [], [], [], [], []
    for split, data in blocks.items():
        x = grids[split]
        require(data.shape == (64, 9, len(x), 6) and np.isfinite(data).all(), "incomplete test")
        for j, arm in enumerate(MODES):
            avg = data[:, j].mean((0, 1))
            summary.append(dict(split=split, arm=arm, **dict(zip(KEYS, avg, strict=True))))
        for pair in PAIRS:
            j, k = map(MODES.index, pair)
            a, b = data[:, j], data[:, k]
            d, item = risks(a, b)
            for r in range(64):
                reps.append(dict(split=split, pair=pair, rep=r, **{n: float(v[r]) for n,v in d.items()}))
                for i, dp in zip(cfg["target"], item[r], strict=True):
                    risk.append(dict(split=split, pair=pair, rep=r, i=i, ds=dp))
            avg = {n: float(v.mean()) for n, v in d.items()}
            for label, col in [("price", 1), ("cap", 2)]:
                for value in sorted(set(x[:, col])):
                    mask = x[:, col] == value
                    gain = (a[:, mask]-b[:, mask]).mean((0, 1))
                    strata.append(dict(split=split, pair=pair, by=label, value=value,
                                       cells=int(mask.sum()), ds=gain[0], dc=gain[1]))
            boot = freq @ np.stack([d["ds"], d["dc"]], axis=1)
            low, high = np.quantile(boot, [tail, 1-tail], axis=0, method="linear")
            primary = split == "main" and pair in cfg["contrasts"]
            guard = {}
            if pair in cfg["contrasts"]:
                ok = np.array([gates[r][pair]["accept"] for r in range(64)])
                guard.update(fallback=int(64-ok.sum()), deployed_ds=(ok*d["ds"]).mean(),
                             deployed_dc=(ok*d["dc"]).mean(), deployed_joint=int((ok*d["joint"]).sum()))
            else:
                guard.update(fallback="", deployed_ds="", deployed_dc="", deployed_joint="")
            contrasts.append(dict(split=split, pair=pair, **avg, rel_saving=-avg["dc"]/b[..., 1].mean(),
                joint_n=int(d["joint"].sum()), harms=int((item < 0).sum()),
                pooled_harms=int((item.mean(0) < 0).sum()), min_item=item.min(),
                lo_s=low[0], hi_s=high[0], lo_c=low[1], hi_c=high[1], **guard,
                status=classify(avg["ds"], avg["dc"], low[0], high[1]) if primary else "DESCRIPTIVE"))
    tests = {e["pair"]: e["status"] for e in contrasts if e["status"] != "DESCRIPTIVE"}
    require(set(tests) == set(cfg["contrasts"]), "primary count")
    def joint(keys):
        st = {tests[k] for k in keys}
        return "NOT_MET" if "NOT_MET" in st else ("SUPPORTED" if st == {"SUPPORTED"} else "INSUFFICIENT_EVIDENCE")
    verdict = dict(contrasts=tests, incremental=joint(("CA", "GF")), exponential=joint(tests))
    return verdict, {"summary.csv": summary, "contrasts.csv": contrasts, "paired.csv": reps,
                     "item_risk.csv.gz": risk, "strata.csv": strata}
