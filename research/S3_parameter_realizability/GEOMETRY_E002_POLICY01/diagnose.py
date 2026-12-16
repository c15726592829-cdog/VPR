"""Post-hoc accounting of lost value on the original FULL probabilities. No new trials."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

WEIGHTS = {-1:.25,0:.5,1:.25}
PARTS = ["stop_early","ask_unneeded","second_timing","route_after_one","route_after_two"]


def read(folder,name):
    f = folder/name
    with (gzip.open(f,"rt",encoding="utf8") if name.endswith(".gz") else f.open(encoding="utf8")) as handle:
        yield from csv.DictReader(handle)


def account(i,l,b,p):
    delta = .027*i
    g = abs(delta)
    fee = l/1000
    ask = p[0,0,0][2]
    optimal_gain = -fee
    continuation_loss = [0.,0.,0.]
    for h,mass in WEIGHTS.items():
        effect = .8*h*delta
        stop = abs(effect)
        best = max(stop,g-fee) if b==2 else stop
        optimal_gain += mass*best
        left,right,q = p[1,h,0]
        # Disentangle timing at this history from the choice of final route.
        continuation_loss[0] += mass*((left+right)*(best-stop)+q*(best-g+fee))
        continuation_loss[1] += mass*(left*(stop-effect)+right*(stop+effect))
        if b==2:
            for z in (-1,1):
                posterior = (1+.8*h*z)/2
                a,d,_ = p[2,h,z]
                continuation_loss[2] += mass*q*posterior*(a*(g-delta*z)+d*(g+delta*z))
    forced = optimal_gain-sum(continuation_loss)
    terms = [(1-ask)*max(optimal_gain,0.),ask*max(-optimal_gain,0.)]
    terms.extend(ask*y for y in continuation_loss)
    return dict(zip(PARTS,terms),first=ask,optimal_first_gain=optimal_gain,
                current_first_gain=forced,regret=sum(terms),net=.7+ask*forced)


def describe(folder):
    keys = "rep step i l b".split()
    cells = defaultdict(dict)
    for r in read(folder,"policies.csv.gz"):
        if r["arm"]=="FULL":
            key = tuple(int(r[s]) for s in keys)
            obs = tuple(int(r[s]) for s in ("t","h1","h2"))
            cells[key][obs] = [float(r[k]) for k in ["L","R","ASK"]]
    rows,errors = [],[]
    for r in read(folder,"evaluations.csv.gz"):
        if r["arm"]!="FULL" or r["mode"]!="sample":
            continue
        key = tuple(int(r[s]) for s in keys)
        d = account(*key[2:],cells.pop(key))
        errors.extend(abs(d[k]-float(r[k])) for k in ("regret","net","first"))
        rows.append(dict(zip(keys,key),**d))
    if cells or len(rows)!=4800 or max(errors)>1e-12:
        raise ValueError("loss decomposition")
    summaries = []
    for step in (0,128,512):
        for tag,prices in (("seen",[20,60,120]),("unseen",[40,90])):
            for b in (0,1,2):
                subset = [r for r in rows if r["step"]==step and r["l"] in prices and b in (0,r["b"])]
                valuable = [r for r in subset if r["optimal_first_gain"]>1e-12]
                seeds = [mean(r["first"] for r in subset if r["rep"]==s) for s in range(16)]
                summaries.append(dict(step=step,prices=tag,budget=b or "all",n=len(subset),
                    **{k:mean(x[k] for x in subset) for k in [*PARTS,"regret","first","net"]},
                    valuable=len(valuable),first_when_valuable=mean(r["first"] for r in valuable),
                    positive_current_gain=sum(x["current_first_gain"]>1e-12 for x in valuable),
                    seeds_below_one_per_thousand=sum(v<.001 for v in seeds)))
    return rows,dict(status="POST_HOC_DESCRIPTIVE",maximum_identity_error=max(errors),groups=summaries)


if __name__=="__main__":
    folder,output = map(Path,sys.argv[1:])
    rows,doc = describe(folder)
    output.mkdir(parents=True,exist_ok=True)
    with (output/"loss_accounting.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output/"loss_summary.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write("\n")
