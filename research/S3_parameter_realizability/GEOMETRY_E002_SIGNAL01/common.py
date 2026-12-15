"""Shared numerical and archive checks for SIGNAL01."""
import csv
import gzip
import io
import json
import subprocess

import numpy as np


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def check(a, b, name):
    x, y = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(x-y)/(1+np.abs(y)), initial=0.)
    require(err <= 1e-8, f"{name}: {err}")
    return float(err)


def git(*args):
    return subprocess.check_output(["git", *args])


def dump(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, indent=2, default=lambda x: x.tolist())
        f.write("\n")


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("xb") as raw:
        out = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5) \
            if path.suffix==".gz" else raw
        with io.TextIOWrapper(out, encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def stats(x):
    x = np.asarray(x, float)
    require(np.isfinite(x).all(), "nonfinite series")
    return dict(valid=len(x), mean=np.mean(x) if len(x) else None,
                q=np.quantile(x, [.025,.5,.975]) if len(x) else None,
                positive=int(np.sum(x>0)), negative=int(np.sum(x<0)), zero=int(np.sum(x==0)))
