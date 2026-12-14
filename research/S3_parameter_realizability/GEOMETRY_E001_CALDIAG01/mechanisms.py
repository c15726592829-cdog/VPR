"""Post-hoc follow-up to the observed cue rejections and extreme square-design transfers."""
from collections import Counter
import re
import mpmath as mp
import numpy as np
from common import OUT, PUBLIC, read, save, require, base_data, identity, os
from experiments.CAL01.verifier import BOX,CUE,DECORATION,_box_answer,_unescaped,_clean,EXPRESSION
from restricted import relation
from subsets import order


def parser_check(mapping):
    states=Counter()
    seen=0
    for item in read(OUT/"private/reconstructed_inputs_and_answers.json"):
        r=mapping[tuple(item["coordinate"])]
        if r["V0"]==r["V1"]:
            continue
        seen+=1
        text=item["full"]
        boxes=[(m.start(),*_box_answer(text,m.end())) for m in BOX.finditer(text) if _unescaped(text,m.start())]
        require(len(boxes)==1 and boxes[0][1]==item["verifiers"]["V0"]["extracted_answer"],"UNIQUE_BOX")
        start,value,end=boxes[0]
        suffix=text[end:]
        lead=r["V1_status"]
        states[lead+"_same_box"]+=1
        if DECORATION.fullmatch(suffix):
            states[lead+"_terminal"]+=1
        if re.search(r"[a-zA-Z]{2,}",suffix):
            states[lead+"_alphabetic_after"]+=1
        if re.search(r"\d",suffix):
            states[lead+"_digit_after"]+=1
        for cue in CUE.finditer(text):
            a,b=cue.span("answer")
            if a<=start<b:
                states["box_in_cue"]+=1
                continue
            states["cue_before_box" if cue.start()<start else "cue_after_box"]+=1
            cleaned=_clean(cue["answer"])
            plain=re.sub(r"\\[A-Za-z]+","",cleaned)
            if not cleaned:
                states["empty"]+=1
            elif not EXPRESSION.match(cleaned):
                states["unsupported_start"]+=1
            elif re.search(r"[A-Za-z]{2,}(?![A-Za-z])",plain) or re.search(r"\d\s+[A-Za-z]",cleaned):
                states["text_filter"]+=1
            else:
                states["expression_like"]+=1
            states["cue_pair_"+relation(r["dataset"],cleaned,value)]+=1
        for candidate in item["candidates"]:
            states["V1_candidate_vs_V0_"+relation(r["dataset"],candidate,value)]+=1
    require(seen==135,"EXPECTED_DISAGREEMENTS")
    return dict(count=seen,counts=states,scope="Syntax and benchmark comparisons only. Human semantics pending.")


def square_check(mapping):
    qs=read(PUBLIC/"independent_verification.json")["subsets"]["quadratic"]
    mp.mp.dps=80
    results=[]
    for row in qs:
        G=row["G"]
        if G!=row["d"]:
            continue
        label,x,rep=row["label"],row["worst_scope"],row["worst_rep"]
        a=[mapping[x,"A",j] for j in sorted(order(rep)[int(x[1:]),:G])]
        b=[mapping[x,"B",j] for j in range(32)]
        success=[r["cost_tokens"] for r in a if r[label]]
        mu=mp.mpf(sum(success))/len(success)
        f=mp.matrix([(mu-r["cost_tokens"]) if r[label] else 0 for r in a])
        z=mp.matrix([r["score"][:G] for r in a])
        w=mp.lu_solve(z,f)
        h=mp.matrix([r["score"][:G] for r in b])*w
        proxy=mp.mpf("0.01")*(mp.fdot(h,h)/32)/(mp.fdot(f,f)/G)
        err=abs(float(proxy)/row["B_KL_max"]-1)
        require(err<1e-7, "SQUARE_RECHECK")
        results.append(dict(label=label,G=G,prefix=x,rep=rep,condition_Z=row["worst_cond_Z"],
                            QR_B_quadratic=row["B_KL_max"],decimal_B_quadratic=mp.nstr(proxy,27),
                            relative_difference=err,decimal_residual=float(mp.norm(z*w-f))))
    require(len(results)==4, "SQUARE_COUNT")
    return dict(mpmath=mp.__version__,digits=mp.mp.dps,cases=results)


def influence(mapping):
    predicted=read(PUBLIC/"predictive_errors.json")
    out={}
    for label in ("V0","V1"):
        q=predicted[label]["prefixes"][10]
        for batch in "AB":
            terms=np.array(q[batch+"_cost_contributions"])
            i=int(abs(terms).argmax())
            item=mapping["X10",batch,i]
            out[label+batch]=dict(total=terms.sum(),largest_abs_term=terms[i],
                                 index=i,length=item["cost_tokens"],stop=item["stop"],
                                 auto_success=item[label],positive=int((terms>0).sum()),
                                 negative=int((terms<0).sum()))
    return out


if __name__=="__main__":
    by_id={identity(r):r for r in base_data()[0]}
    out=dict(post_hoc=True,high_precision=square_check(by_id),X10=influence(by_id))
    if "RUN" in os.environ:
        out["syntax"]=parser_check(by_id)
    save("mechanism_checks.json",out)
