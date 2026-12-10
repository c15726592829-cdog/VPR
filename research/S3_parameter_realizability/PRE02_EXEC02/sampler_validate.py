"""Exact dyadic enumeration, checkpoint tests and fixed-seed artificial sampling."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import json
import math
from pathlib import Path
import time

from .certified_sampler import CertifiedCDF, Checkpoint, RandomBits, begin, exp_negative_bounds, resume


MASTER=bytes.fromhex("17"*32)


def exact_uniform_grid(n,bits):
    cdf=CertifiedCDF([0.]*n)
    decisions=Counter()
    for i in range(1<<bits):
        a,b=Fraction(i,1<<bits),Fraction(i+1,1<<bits)
        bucket=next((k for k in range(n) if Fraction(k,n)<=a and b<=Fraction(k+1,n)),None)
        certified=cdf.certify(i,bits,40)
        if certified!=bucket:
            raise AssertionError("Exact dyadic cell classification differs")
        decisions["unresolved" if bucket is None else str(bucket)]+=1
    return dict(decisions)


def run():
    t=time.perf_counter()
    exact={str(n):exact_uniform_grid(n,10) for n in (1,2,3,5)}
    artificial={"balanced":[0.,0.,0.],"skew":[0.,-1.,-3.],
                "rare_tail":[0.,-2.,-18.],"extreme":[0.,-1000.,-2000.]}
    cases={}
    for label,logits in artificial.items():
        cdf=CertifiedCDF(logits)
        lo,hi=cdf.bounds(64)
        estimated=[math.exp(x-max(logits)) for x in logits]
        z=math.fsum(estimated)
        expected=[x/z for x in estimated]
        for i in range(len(logits)+1):
            target=math.fsum(expected[:i])
            if not float(lo[i])-1e-14<=target<=float(hi[i])+1e-14:
                raise AssertionError("Normalized cumulative mass not enclosed")
        counter=Counter()
        N=2048
        consumed=0
        for i in range(N):
            stream=RandomBits(MASTER,"artificial-v1",label,"A",i)
            winner,state=resume(cdf,stream,begin(cdf,stream),64)
            if winner is None:
                raise AssertionError("Unexpected unresolved artificial draw at 64 bits")
            counter[winner]+=1
            consumed+=state.consumed
        standard=[None if p in (0.,1.) else (counter[i]-N*p)/math.sqrt(N*p*(1-p))
                  for i,p in enumerate(expected)]
        # Exclude rare-cell normal z units where a normal approximation is invalid.
        if any(abs(x)>5 for i,x in enumerate(standard) if x is not None and N*expected[i]>=20):
            raise AssertionError("Artificial frequencies exceed predeclared diagnostic envelope")
        cases[label]={"draws":N,"counts":[counter[i] for i in range(len(logits))],
                      "expected":expected,"normal_residual_by_cell":standard,
                      "consumed_bits":consumed,"max_cdf_interval_width":float(max(b-a for a,b in zip(lo,hi)))}

    stream=RandomBits(MASTER,"artificial-v1","resume","A",17)
    cdf=CertifiedCDF([0.,0.,0.])
    undecided,st=resume(cdf,stream,begin(cdf,stream),1)
    if undecided is not None:
        raise AssertionError("Every binary half straddles a uniform-three boundary")
    restored=Checkpoint(**json.loads(json.dumps(asdict(st))))
    resumed,finish=resume(cdf,stream,restored,63)
    direct,direct_state=resume(cdf,stream,begin(cdf,stream),64)
    if (resumed,finish)!=(direct,direct_state):
        raise AssertionError("Checkpoint changed the certified draw")
    try:
        resume(cdf,stream,replace(restored,numerator=1-restored.numerator),63)
    except ValueError:
        pass
    else:
        raise AssertionError("Modified checkpoint prefix was accepted")
    alternate=RandomBits(MASTER,"artificial-v1","resume","B",17)
    if stream.block(0)==alternate.block(0):
        raise AssertionError("A/B domain not separated")
    try:
        resume(cdf,alternate,restored,63)
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-stream checkpoint accepted")

    if cdf.certify(85,8,64) is not None:
        raise AssertionError("A cell straddling 1/3 must remain unresolved")
    p,q=exp_negative_bounds(Fraction(1000),64)
    if p!=0 or not 0<q<=Fraction(1,1<<63):
        raise AssertionError("Directed tail bounds are invalid")
    return {"status":"ARTIFICIAL_CERTIFIED_SAMPLER_VALIDATED","real_generation":0,
            "device":"CPU exact rational arithmetic on artificial logits",
            "dyadic_grid_bits":10,"dyadic_cells_count":4096,"exact_grid":exact,
            "cases":cases,"checkpoint_split_agreement":True,"cross_stream_rejected":True,"modified_checkpoint_rejected":True,
            "one_third_boundary_unresolved":True,"wall_seconds":time.perf_counter()-t}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=run()
    args.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(result["status"], result["dyadic_cells_count"], sum(c["draws"] for c in result["cases"].values()))


if __name__=="__main__":
    main()
