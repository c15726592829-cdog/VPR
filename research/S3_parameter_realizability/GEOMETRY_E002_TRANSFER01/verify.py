"""Independent checks from Git. No import of the E002 or transfer estimators."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

START = time.process_time()
base = "1f7c103f27a5d212d01488341d78878d18d06303"
source = "930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"
source_path = "validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/labeled_score_dataset.json"
expected = "d79e27565aaaeba1c1bcf30079703c3872c9d2e6b985590a753150bbe224ab6a"


def must(test, reason):
    if not test:
        raise ValueError(reason)


def checked(a,b,tag,high):
    x=np.asarray(a,float)
    y=np.asarray(b,float)
    must(x.shape==y.shape, tag+" shape")
    err=float(np.max(np.abs(x-y)/(1+np.abs(y))))
    must(err<=1e-8,tag+" mismatch")
    high[tag]=max(high[tag],err)


def items(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def coeff(z,r,c):
    # Independent covariance numerator from pair differences to a single success,
    # subtracting the common-origin term. Does not use empirical mean costs.
    result=np.zeros((12,z.shape[2]))
    for i in range(12):
        sel=r[i]>0
        n=int(sel.sum())
        if n>1:
            x,y=z[i,sel],c[i,sel]
            dz=x-x[0]
            dc=y-y[0]
            result[i]=(dz.sum(axis=0)*dc.sum()/n-dc@dz)/r.sum()
    return result


def strata(r,c,t,g):
    # Price each diagonal and off-diagonal pair with vs without replacement.
    mu=var=0.
    for i in range(12):
        successes=r[i]>0
        if not successes.any():
            continue
        for group in np.unique(g[i]):
            ix=successes & (g[i]==group)
            n=int(ix.sum())
            if n==0:
                continue
            a=(np.mean(c[i,successes])-c[i,ix])/r.sum()
            x=t[i,ix]
            first=a.sum()*x.sum()/n
            second=(x@x)*(a@a)/n
            if n>1:
                second+=(x.sum()**2-x@x)*(a.sum()**2-a@a)/(n*(n-1))
            mu+=first
            var+=second-first**2
    return mu,math.sqrt(max(0.,var))


def quantiles(arr):
    a=sorted(arr)
    def q(p):
        pos=p*(len(a)-1)
        k=int(pos)
        return a[k]+(a[k+1]-a[k])*(pos-k)
    return [q(.025),q(.5),q(.975)]


def verify(folder):
    high=defaultdict(float)
    data=subprocess.check_output(["git","show",source+":"+source_path])
    must(hashlib.sha256(data).hexdigest()==expected,"data")
    rows=sorted(json.loads(data),key=lambda r:(r["batch"],r["prefix_id"],r["rollout_index"]))
    must(len(rows)==768,"rows")
    fields=lambda k: np.array([v[k] for v in rows]).reshape(2,12,32,-1)
    X=fields("score")
    C=fields("cost_tokens")[...,0]
    R={label:fields(label)[...,0].astype(float) for label in ("V0","V1")}
    dev=fields("device_sha256")[...,0]
    must(np.all(dev[0]==dev[1]),"device")
    plans=items(folder,"masks")
    cells=items(folder,"cells")
    must((len(cells),len(plans))==(6156,512),"coverage")
    index={(int(i["rep"]),i["label"],i["method"],int(i["d"])):i for i in cells}
    must(len(index)==len(cells),"duplicate")
    key=lambda i:(i["label"],i["method"],int(i["d"]))
    matrix={}; line={}; cross={}
    for name,tab,fields_id,number in [
        ("pairs",matrix,("A_source","B_target"),1728),
        ("prefix",line,("prefix",),144),("cross_labels",cross,("eval_label",),24)]:
        listing=items(folder,name)
        for entry in listing:
            tab[key(entry)+tuple(entry[f] for f in fields_id)]=entry
        must(len(tab)==len(listing)==number,"duplicate "+name)
    perm=json.loads((folder/"permutation.json").read_bytes())
    old=json.loads(subprocess.check_output(["git","show",base+":validation/RQ03_S3_GEOMETRY_E002/points.json"]))["raw"]
    core=("A_W","B_W","gap","B_bound","norm_gap","angle_loss","raw_cos","free_cos",
          "cosine","diagonal","off_diagonal","B_dp","B_L","B_kl")
    by=defaultdict(list)
    for rep in range(-1,512):
        must(time.process_time()-START<3600,"check budget")
        if rep==-1:
            a=np.zeros((12,32),int)
        else:
            mask=plans[rep]
            a=np.unpackbits(np.frombuffer(bytes.fromhex(mask["swap_hex"]),np.uint8)).reshape(12,32).astype(int)
            must(int(mask["rep"])==rep and a.sum()==int(mask["exchanged"]),"plan")
            must(np.array_equal(a,np.random.default_rng([20261214,301,rep]).integers(2,size=a.shape)),"seed")
        ii,jj=np.indices(a.shape)
        A,B=(a,ii,jj),(1-a,ii,jj)
        x,y=X[A],X[B]
        for label,labels in R.items():
            r,s=labels[A],labels[B]
            U=coeff(x,r,C[A])
            V=coeff(y,s,C[B])
            single,zero=[(int((r.sum(1)==k).sum()),int((s.sum(1)==k).sum())) for k in (1,0)]
            for d in (16,32,64):
                Z=x[:,:,:d].reshape(384,d)
                F=Z.T@Z/384
                g=Z.T@r.ravel()/384
                J=np.concatenate((U[:,:d],V[:,:d])).T
                p,q=J[:,:12].sum(1),J[:,12:].sum(1)
                normal=np.linalg.solve(F,J)
                fp,fq=normal[:,:12].sum(1),normal[:,12:].sum(1)
                cosine0=(p@q)/np.linalg.norm(p)/np.linalg.norm(q)
                cosine1=(fp@q)/math.sqrt((p@fp)*(q@fq))
                for mode in ("D3","D1"):
                    item=index[(rep,label,mode,d)]
                    must(item["status"]=="OK" and int(item["rank"])==d and
                         int(item["constrained"])==(mode=="D3"),"status")
                    must([int(item[k]) for k in ("M_A","M_B","single_A","single_B","zero_A","zero_B")]==
                         [int(r.sum()),int(s.sum()),*single,*zero],"support")
                    if mode=="D3":
                        co=np.block([[F,g[:,None]],[g[None,:],np.zeros((1,1))]])
                        sol=np.linalg.solve(co,np.vstack((J,np.zeros(24))))[:-1]
                    else:
                        sol=normal
                    u=sol[:,:12].sum(1)
                    b=sol[:,12:].sum(1)
                    a_norm=math.sqrt(u@F@u)
                    b_norm=math.sqrt(b@F@b)
                    alpha=math.sqrt(.02)/a_norm
                    v=alpha*u
                    T=(sol[:,:12].T@J[:,12:])*alpha
                    t=y[:,:,:d]@v
                    rate=(t*s).mean(1)
                    wa=p@v
                    wb=q@v
                    bound=math.sqrt(.02)*b_norm
                    diag=np.trace(T)
                    values=[wa,wb,wa-wb,bound,wa-bound,bound-wb,cosine0,cosine1,
                            (q@u)/(a_norm*b_norm),diag,wb-diag,rate.mean(),
                            -np.minimum(rate,0).mean(),(t*t).mean()/2]
                    checked([item[f] for f in core],values,"cells",high)
                    by[label,mode,d].append(values)
                    sup=(r.sum(1)[:,None]>=2)&(s.sum(1)[None,:]>=2)
                    nd=int(np.trace(sup))
                    no=int(sup.sum())-nd
                    checked([item["n_diag"],item["n_off"],item["supported_diag_mean"],item["supported_off_mean"]],
                            [nd,no,diag/nd,(wb-diag)/no],"pair_support",high)
                    if rep!=-1:
                        continue
                    saved=old[label]["grid"][str(d)]["methods"][mode]
                    checked(v,np.array(saved["direction"])*saved["scale"],"fixed_v",high)
                    for i in range(12):
                        src=f"X{i:02}"
                        for j in range(12):
                            m=matrix[label,mode,d,src,f"X{j:02}"]
                            checked([m["value"],m["n_A"],m["n_B"]],[T[i,j],r[i].sum(),s[j].sum()],"matrix",high)
                        rec=line[label,mode,d,src]
                        checked([rec[k] for k in ("A_source","B_target","same","B_other","B_dp","n_A","n_B")],
                            [T[i].sum(),T[:,i].sum(),T[i,i],T[:,i].sum()-T[i,i],rate[i],r[i].sum(),s[i].sum()],
                            "margins",high)
                    for other,lab in R.items():
                        test=lab[B]
                        ref=cross[label,mode,d,other]
                        checked([ref["B_W"],ref["B_dp"]],[coeff(y,test,C[B])[:,:d].sum(0)@v,(t*test).mean()],
                                "label_swap",high)
                    for group,ids in (("prefix",np.zeros((12,32))),("prefix_device",dev[1])):
                        mu,sd=strata(s,C[B],t,ids)
                        row=perm[f"{label}/{mode}/{d}"][group]
                        checked([row[n] for n in ("observed","mean","sd","standardized")],
                                [wb,mu,sd,(wb-mu)/sd],"permutation",high)
    summary=json.loads((folder/"summary.json").read_bytes())
    verified=0
    for label in R:
        for mode in ("D1","D3"):
            group=[np.asarray(by[label,mode,d]) for d in (16,32,64)]
            for dim,values in zip(("16","32","64","mean"),[*group,sum(group)/3]):
                for col,vals in zip(core,values.T,strict=True):
                    reported=summary[f"{label}/{mode}/{dim}"][col]
                    orig,a=vals[0],vals[1:]
                    checked([reported["original"],reported["mean"],*reported["q"]],
                            [orig,sum(a)/512,*quantiles(a)],"summary",high)
                    must([reported[k] for k in ("valid","missing","positive","negative","zero","le_original")]==
                         [512,0,sum(a>0),sum(a<0),sum(a==0),sum(a<=orig)],"sign counts")
                    verified+=1
    return dict(status="PASS",methods="independent KKT, translated differences, raw permutation second moments",
                cells=len(index),pairs=len(matrix),prefixes=len(line),cross_labels=len(cross),
                masks=len(plans),permutation_checks=2*len(perm),summary_series=verified,
                max_scaled_errors=dict(high),cpu_seconds=time.process_time()-START)


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,allow_nan=False))
