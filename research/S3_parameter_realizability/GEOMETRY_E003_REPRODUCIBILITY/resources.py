"""Summarize observed resource consumption, charging all answers including failures."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def pct(x):
    return dict(zip(("p50","p95","max"),np.percentile(x,[50,95,100]).tolist()))


def account(rows):
    n=len(rows)
    return dict(n=n,out=sum(r["out"] for r in rows),inputs=sum(r["in"] for r in rows),
                outputs=pct([r["out"] for r in rows]),
                full_cost=pct([r["out"]+r["in"] for r in rows]),
                stops=Counter(r["stop"] for r in rows),
                V0=Counter(r["v0_status"] for r in rows),
                V1=Counter(r["v1_status"] for r in rows),
                discordant=sum(r["v0"]!=r["v1"] for r in rows),
                transition_counts=Counter(str(r["v0"])+str(r["v1"]) for r in rows))


def costs(batches):
    out=sum(b["out"] for b in batches)
    seconds=sum(b["seconds"] for b in batches)
    return dict(batches=len(batches),steps=sum(b["steps"] for b in batches),
                padded_input_positions=sum(b["width"]*64-b["input"] for b in batches),
                post_stop_positions=sum(b["steps"]*64-b["out"] for b in batches),
                seconds=seconds,batch_seconds=pct([b["seconds"] for b in batches]),
                gen_tokens_per_decode_device_second=out/seconds,
                allocated_bytes=max(b["allocated"] for b in batches),
                reserved_bytes=max(b["reserved"] for b in batches))


def summarize(raw):
    all_rows=[]
    all_batches=[]
    wall_total=workers_total=0.
    panels={}
    for phase in ("AB","CD"):
        panel=read(raw/f"{phase}.json")
        all_rows.extend(panel)
        g=read(raw/f"{phase}_resources.json")
        samples=g["observations"]
        watch=[x[0] for x in samples]
        devices=read(raw/f"{phase}_devices.json")
        wall_total+=g["wall_s"]
        by_slot=[]
        for i,card in enumerate(devices["chosen"]):
            w=read(raw/f"{phase}_worker{i}.json")
            workers_total+=w["wall_s"]
            all_batches.extend(w["ledger"])
            by_slot.append(dict(slot=i,device=card["index"],fingerprint=card["fingerprint"],
                          driver=card["driver"],gpu=card["gpu"],torch=w["torch"],cuda=w["cuda"],
                          start_free_mib=card["free_mib"],min_free_mib=min(x[i+2][0] for x in samples),
                          utilization_pct=pct([x[i+2][1] for x in samples]),worker_wall_s=w["wall_s"],
                          avg_nonpadding_output_per_worker_second=sum(b["out"] for b in w["ledger"])/w["wall_s"],
                          **costs(w["ledger"])))
        panels[phase]=dict(start=devices["utc"],finish=g["utc"],wall_s=g["wall_s"],
                peak_sampled_bytes=max(x[1] for x in samples),n_snapshots=len(watch),
                max_snapshot_spacing_s=float(max(np.diff([0]+watch+[g["wall_s"]]))),
                devices=by_slot, **account(panel))
    models={}
    for m in ("main","small"):
        rows=[r for r in all_rows if r["model"]==m]
        models[m]=dict(actions={str(a):account([r for r in rows if r["a"]==a]) for a in range(4)},
            datasets={ds:account([r for r in rows if r["ds"]==ds]) for ds in ("gsm8k","math")},
            **account(rows),**costs([b for b in all_batches if b["model"]==m]))
    private=read(raw/"audit_restricted.json")["private_index"]
    overall=dict(**account(all_rows),**costs(all_batches))
    return dict(panels=panels,overall=overall,models=models,
            wall_s=wall_total,worker_device_h=workers_total/3600,budget_charge_h=wall_total/900,
            wall_new_tokens_s=overall["out"]/wall_total,
            private_bytes=sum(r["bytes"] for r in private),private_files=len(private))


if __name__=="__main__":
    obj=summarize(Path(sys.argv[1])/"export")
    with (Path(sys.argv[2])/"resources.json").open("x",encoding="utf8") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("paths",obj["overall"]["n"],"H20 hours",round(obj["budget_charge_h"],5))
