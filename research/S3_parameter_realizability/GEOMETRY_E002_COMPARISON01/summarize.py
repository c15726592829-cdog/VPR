"""Report fields derived from the immutable export. Never invoked by training."""
import json
from pathlib import Path
import sys
import numpy as np
from .verify import MODES, PAIRS, read, must


def accounting(n, prices, caps):
    # Equal numbers of worlds per price and cap. Distinguish charging conventions.
    cases = len(prices)*len(caps)
    must(n%cases==0, "balanced grid")
    w = n//cases
    steps = [(price,b,d) for price in prices for b in caps for d in range(b+1)]
    count = lambda seq: dict(queries=w*sum(q for _,q in seq),
                             fee_units=w*sum(p*q for p,q in seq))
    return dict(paired_worlds=n,terminal_labels=2*w*len(steps),
        shared_prefix=count([(l,b) for l in prices for b in caps]),
        per_stop_depth=count([(l,d) for l,b,d in steps]),
        separate_terminal_paths=count([(l,2*d) for l,b,d in steps]),
        units="Simulated price units of 0.001. Alternative conventions, not measured hardware work or additive.")


def report(folder,dest):
    r = json.loads((folder/"receipt.json").read_bytes())
    checks = json.loads((folder/"independent_verification.json").read_bytes())
    repeat = json.loads((folder/"replay_check.json").read_bytes())
    must(checks["status"]==repeat["status"]=="PASS" and repeat["sha256"]==r["sha256"], "checks")
    cost = accounting(r["paired_worlds"],[20,60,120],[1,2])
    must(cost["per_stop_depth"]["queries"]==r["simulator_queries"]
         and cost["terminal_labels"]==r["terminal_labels"],"resource units")
    trace = read(folder,"training.csv.gz")
    summary = dict(mass_error_max=max(float(x["mass_error"]) for x in trace),
        grid_steps=60*len(trace), ideal_fee_drop_gt_1e_12=sum(int(x["improved"]) for x in trace),
        zero_success=sum(int(x["zero"]) for x in trace), variance_le_1e_15=sum(int(x["flat"]) for x in trace))
    late = {}
    for k in MODES:
        sample = [x for x in trace if x["arm"]==k and x["step"]=="128"]
        must(len(sample)==64,"all fits")
        late[k] = dict(s=np.mean([float(x["success"]) for x in sample]),
                       c=np.mean([float(x["cost"]) for x in sample]))
    first = checks["first_step_mean"]
    contrasts = read(folder,"contrasts.csv")
    comparisons = {}
    for pair in PAIRS:
        a,b = pair
        row, = [x for x in contrasts if x["split"]=="main" and x["pair"]==pair]
        comparisons[pair] = dict(fit_step_1=[first[pair+"_ds"],first[pair+"_dc"]],
                fit_step_128=[late[a][v]-late[b][v] for v in ("s","c")],
                main_step_128={key:(row[key] if key=="status" else float(row[key]))
                               for key in row if key not in ("split","pair")})
    status = dict(task="VPR-S3-E002-COMPARISON01",run=r["run"],status="EXECUTED_PENDING_REVIEW",
            execution=r["execution"],review="PENDING",verdict=r["verdict"],independent_numeric="PASS",
            same_seed_replay="PASS",scope="small synthetic CPU only",protocol_changes=[],
            bookkeeping="Original simulator_queries counts query steps per forced stop depth, shared across terminal options. See alternative conventions in numerical_results.",
            human="NOT_PLANNED",gpu=0,llm=0)
    result = dict(verdict=r["verdict"],delta_order=["success","fee"],accounting=cost,
            warm=r["warm"],tilts=summary,first_step=first,comparisons=comparisons,train_final=late,
            projection_diagnostic=json.loads((folder/"posthoc.json").read_bytes()))
    dest.mkdir(exist_ok=True,parents=True)
    for name,obj in [("execution_status",status),("numerical_results",result)]:
        with (dest/(name+".json")).open("x",encoding="utf8",newline="\n") as f:
            json.dump(obj,f,indent=2,allow_nan=False)
            f.write("\n")
    print(json.dumps(dict(status=status["status"],cost=cost)))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
