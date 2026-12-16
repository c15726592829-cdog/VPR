"""Secondary descriptive tables. Read existing measurements only. No change to a fitted direction."""
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import gzip
import sys


def read(root, name, keys):
    table = {}
    with gzip.open(root/(name+".csv.gz"), "rt", encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = tuple(r[x] for x in keys.split())
            if key in table:
                raise ValueError(key)
            table[key] = r
    return table


def write(out, name, rows):
    with (out/name).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tables(root,out):
    keys = "label d metric method fold mode "
    plans = read(root,"summary",keys+"scope subset")
    points = read(root,"holdouts",keys+"target")
    ledger,tests,influence = [],[],[]
    methods = ["A_ONLY","B_ONLY","MEAN","UNIT","REPEAT","SHARED"]
    for experiment in product(("V0","V1"),("16","32","64"),("EQ","RIDGE"),methods):
        meta = dict(zip(("label","d","metric","method"),experiment))
        arms = {}
        for ds,idx in (("gsm8k",range(6)),("math",(6,7,8,10))):
            results = []
            for f in "0123":
                key = experiment + (f,"OTHER")
                t = plans[key+("TEN",ds)]
                all6 = plans[key+("FULL12",ds)]
                names = [f"X{i:02}" for i in idx]
                vals = [points[key+(k,)] for k in names]
                ok = all(row["T"] for row in vals)
                if ok != bool(t["complete_T"]):
                    raise ValueError("coverage")
                scores = [float(r["T"]) for r in vals] if ok else []
                results.append(mean(scores) if ok else None)
                other_means = []
                for i,name in enumerate(names):
                    rest = None
                    if ok:
                        rest = mean(scores[:i]+scores[i+1:])
                        if abs((len(idx)*float(t["complete_T"])-scores[i])/(len(idx)-1)-rest)>1e-8:
                            raise ValueError("influence")
                        other_means.append(rest)
                    influence.append(dict(**meta,target_set=ds,fold=f,question=name,
                                          n=len(idx),T=vals[i]["T"],mean=t["complete_T"],
                                          other_targets_mean=rest))
                ledger.append(dict(**meta,source="math" if ds=="gsm8k" else "gsm8k",target=ds,fold=f,
                    n=t["planned"],valid=t["valid"],T=t["complete_T"],Tstar=t["Tstar"],
                    TA=t["T_A"],TB=t["T_B"],both=t["both_pos"],all6_directions=all6["directions"],
                    k6=all6["k"],L6=all6["L"],s6=all6["s"],U6=all6["U"],
                    min_without_one=min(other_means,default=None),max_without_one=max(other_means,default=None)))
            arms[ds] = results
        def counts(x):
            v = [k for k in arms[x] if k is not None]
            return len(v),sum(k>0 for k in v)
        g,gpos = counts("gsm8k")
        m,mpos = counts("math")
        verdict = "INCOMPLETE" if g+m<8 else "ALL_POSITIVE" if gpos+mpos==8 else "NOT_ALL_POSITIVE"
        tests.append(dict(**meta,math_to_gsm_valid=g,math_to_gsm_positive=gpos,
                          gsm_to_math_valid=m,gsm_to_math_positive=mpos,TEN=verdict,
                          FULL12="INCOMPLETE" if any(not plans[experiment+(f,"OTHER","FULL12",ds)]
                            ["complete_T"] for f in "0123" for ds in arms) else "COMPLETE"))
    if [len(tests),len(ledger),len(influence)] != [72,576,2880]:
        raise ValueError("review coverage")
    write(out,"bidirectional.csv",tests)
    write(out,"domain_detail.csv",ledger)
    write(out,"target_influence.csv",influence)
    print("bidirectional",len(tests),"complete",sum(x["TEN"]!="INCOMPLETE" for x in tests),
          "all positive",sum(x["TEN"]=="ALL_POSITIVE" for x in tests))
    print("descriptive target influence",len(influence))


if __name__=="__main__":
    tables(Path(sys.argv[1]),Path(sys.argv[2]))
