"""Fixed supports, disjoint metric folds and sensitivity checks on historical G32."""
import csv
import hashlib
import io
import json
from collections import defaultdict
import numpy as np
from .common import check, require, stats, write, dump, git


def inputs(cfg):
    def blob(sha,path):
        return git("show",sha+":"+path)
    data=blob(cfg["input"],cfg["path"])
    require(hashlib.sha256(data).hexdigest()==cfg["sha256"] and
            data==blob(cfg["base"],cfg["path"]),"G32 identity")
    prior={}
    for name,digest in cfg["prior_hashes"].items():
        raw=blob(cfg["base"],cfg["prior"]+"/"+name)
        require(hashlib.sha256(raw).hexdigest()==digest,name)
        prior[name]=raw
    db=json.loads(data)
    ix={(x["batch"],x["prefix_id"],x["rollout_index"]):x for x in db}
    require(len(db)==len(ix)==768,"G32 keys")
    def grid(key):
        return np.array([[[ix[b,f"X{i:02}",j][key] for j in range(32)]
                          for i in range(12)] for b in "AB"])
    z,c=grid("score").astype(float),grid("cost_tokens").astype(float)
    labels={lab:grid(lab).astype(float) for lab in cfg["real"]["labels"]}
    dev=grid("device_sha256")
    require(z.shape==(2,12,32,64) and np.isfinite(z).all(),"score")
    require(np.isin(c,np.arange(1,1025)).all() and int(c.sum())==277653,"cost")
    require(all(np.isin(r,[0.,1.]).all() for r in labels.values()),"label")
    require((dev[0]==dev[1]).all() and len(np.unique(dev))==2 and
            ((dev==dev[:,:,:1]).sum(axis=2)==16).all(),"paired device")
    masks=[]
    for k,r in enumerate(csv.DictReader(io.StringIO(prior["masks.csv"].decode()))):
        m=np.unpackbits(np.frombuffer(bytes.fromhex(r["swap_hex"]),np.uint8)).reshape(12,32)
        require(k==int(r["rep"]) and int(m.sum())==int(r["exchanged"]),"swap")
        masks.append(m.astype(int))
    require(len(masks)==512,"masks")
    return z,c,labels,dev,masks,json.loads(prior["summary.json"])


def split(f,G):
    require(f in range(4) and G in (8,16,24),"fold")
    reference=np.arange(8*f,8*f+8)
    keep=np.setdiff1d(np.arange(32),reference)[:G]
    require(not np.intersect1d(reference,keep).size,"overlap")
    return reference,keep


def exchange(arr,mask):
    i,j=np.indices(mask.shape)
    return np.stack([arr[mask,i,j],arr[1-mask,i,j]])


def gradients(z,c,r):
    n=r.sum(2).astype(int)
    mu=(c*r).sum(2)/np.maximum(n,1)
    u=(mu[:,:,None]-c)*r
    # Rows with n<2 are excluded before averaging. Never use their sample covariance.
    values=np.einsum("bxg,bxgd->bxd",u,z)/np.maximum(n[:,:,None]-1,1)
    return n,values


def inverse_map(z):
    d=z.shape[-1]
    x=z.reshape(-1,d)/np.sqrt(z.size/d)
    _,s,vt=np.linalg.svd(x,full_matrices=False)
    require((s>1e-10*s[0]).sum()==d,"insufficient rank for independent verification")
    return vt.T/s, float((s[0]/s[-1])**2)


def operator(H,z,r,equal):
    K=H@H.T
    if not equal:
        return K,0
    g=z.reshape(-1,z.shape[-1]).T@r.reshape(-1)/r.size
    unit=H.T@g
    if np.linalg.norm(unit)<=1e-10:
        return K,0
    v=H@(unit/np.linalg.norm(unit))
    return K-np.outer(v,v),1


def quantities(U,K):
    a,b=U.mean(axis=1)
    E1,E2,S,N=a@K@a,b@K@b,a@K@b,(a-b)@K@(a-b)/2
    E=(E1+E2)/2
    require(min(E1,E2,N)>=-1e-8,"negative quadratic form")
    err=check(E,S+N,"energy")
    D=(U[0]@K@U[1].T)/(U.shape[1]**2)
    err=max(err,check(D.sum(),S,"pair sum"))
    diag=np.trace(D)
    result=dict(E_A=E1,E_B=E2,S=S,N=N,E=E,diagonal=diag,off=S-diag,
                ratio=S/E if E>1e-20 else None,
                cosine=S/np.sqrt(E1*E2) if min(E1,E2)>1e-20 else None,
                identity_error=err)
    return result,D


def measure(key,K,active,cond,n,U,z,c,r,ids,prefix=None):
    ok=(n[:,ids]>=2).all(0)
    forrow=dict(**key,n_target=len(ids),supported=int(ok.sum()),
        ids=".".join(map(str,ids)),constraint=active,condition=cond,
        unsupported=".".join(map(str,ids[~ok])),zero_A=int(sum(n[0]==0)),
        zero_B=int(sum(n[1]==0)),single_A=int(sum(n[0]==1)),single_B=int(sum(n[1]==1)))
    if not len(ids) or not ok.all():
        return dict(forrow,status="NOT_ESTIMABLE")
    sig=U[:,ids,:]
    q,D=quantities(sig,K)
    terms=dict(forrow,**q)
    if q["E_A"]<=1e-20:
        return dict(terms,status="ZERO_FIT")
    v=(K@sig[0].mean(0))*np.sqrt(.02/q["E_A"])
    t=z[1]@v
    g=(t*r[1]).mean(1)
    u=t-t.mean(1,keepdims=True)
    direct=sig[1]@v
    wb=q["S"]*np.sqrt(.02/q["E_A"])
    check(direct.mean(),wb,"fixed-weight directional derivative")
    if prefix is not None:
        for k,i in enumerate(ids):
            prefix.append(dict(**key,x=f"X{i:02}",nA=n[0,i],nB=n[1,i],
                source=D[k].sum(),target=D[:,k].sum(),self_term=D[k,k],
                B_gain=direct[k],B_harm=max(-g[i],0.)))
    return dict(terms,status="OK",B_gain=wb,B_dp=g.mean(),B_L=np.maximum(-g,0).mean(),
                B_all=-np.mean(u*c[1]),B_kl=np.mean(t*t)/2)


def historic(z,c,labels,masks,saved,monitor):
    # E002 uses the empirical success weights and divides each covariance by M.
    rows=[]
    high=0.
    for rep,mask in enumerate([None]+masks):
        a,b=(z,c) if mask is None else (exchange(z,mask),exchange(c,mask))
        resp={lab:(r if mask is None else exchange(r,mask)) for lab,r in labels.items()}
        goals={}
        for lab,r in resp.items():
            n,U=gradients(a,b,r)
            goals[lab]=(np.maximum(n-1,0)[:,:,None]*U).sum(1)/n.sum(1)[:,None]
        for d in (16,32,64):
            x=a[0,:,:,:d]
            H,_=inverse_map(x)
            for lab,r in resp.items():
                K,_=operator(H,x,r[0],True)
                left,right=goals[lab][:,:d]
                W=(left@K@right)*np.sqrt(.02/(left@K@left))
                rows.append(dict(rep=rep-1,label=lab,d=d,W=W))
        if rep%128==0:
            monitor("prior",rep)
    for lab in labels:
        table=np.array([e["W"] for e in rows if e["label"]==lab]).reshape(513,3)
        for d,u in zip(("16","32","64","mean"),[*table.T,table.mean(1)]):
            ref=saved[f"{lab}/D3/{d}"]["B_W"]
            x=u[1:]
            high=max(high,check([u[0],x.mean(),*np.quantile(x,[.025,.5,.975])],
                            [ref["original"],ref["mean"],*ref["q"]],"historical W"))
            require(sum(x>0)==ref["positive"] and sum(x<=u[0])==ref["le_original"],
                    "historical signs")
    return rows,high


def aggregate(rows):
    grouped=defaultdict(list)
    for row in rows:
        grouped["/".join(str(row[k]) for k in ("label","scope","metric","fold","d"))].append(row)
    result={}
    for key,group in grouped.items():
        require(len(group)==128,"exchange coverage")
        entry={"planned":len(group),"missing_support":sum(x["status"]=="NOT_ESTIMABLE" for x in group)}
        for field in ("E","S","N","ratio","cosine","diagonal","off","B_gain","B_L","B_kl","B_all"):
            entry[field]=stats([x[field] for x in group if x.get(field) is not None])
        result[key]=entry
    return result


def evaluate(cfg,out,monitor):
    z,c,labels,dev,masks,saved=inputs(cfg)
    q=cfg["real"]
    old,res=historic(z,c,labels,masks,saved,monitor)
    write(out/"historical_w.csv",old)
    full=np.arange(12)
    fixed=np.array(q["ten"])
    points,exchanges,prefixes,support=[],[],[],[]
    for f in (-1,0,1,2,3):
        for G in ([32] if f==-1 else q["ordered_G"]):
            C,T=(None,np.arange(32)) if f==-1 else split(f,G)
            candidates=[("I",None)]
            if f!=-1:
                for part in (C,C[:4],C[4:],T):
                    count=(dev[:,:,part]==dev[:,:,:1]).sum(2)
                    require((count==len(part)//2).all(),"device balance")
                candidates.extend([("F",C),("EQ",C),("EQ_LEFT",C[:4]),("EQ_RIGHT",C[4:]),
                                   ("REUSE_A",None)])
            maps={}
            for name,ids in candidates:
                for d in q["dimensions"]:
                    if name=="I":
                        for lab in labels:
                            maps[name,d,lab]=(np.eye(d),0,1.)
                        continue
                    x=z[0,:, :, :d][:,T] if ids is None else z[:,:,ids,:d]
                    H,cond=inverse_map(x)
                    for lab,r in labels.items():
                        y=r[0][:,T] if ids is None else r[:,:,ids]
                        maps[name,d,lab]=(*operator(H,x,y,name!="F"),cond)
            for rep in range(-1, q["masks"] if G==24 else 0):
                original=rep==-1
                def select(v):
                    val=v[:,:,T]
                    return val if original else exchange(val,masks[rep][:,T])
                zz,cc=select(z),select(c)
                for lab,r0 in labels.items():
                    r=select(r0)
                    n,U=gradients(zz,cc,r)
                    ix=np.where((n>=2).all(0))[0]
                    support.append(dict(fold=f,G=G,rep=rep,label=lab,available=len(ix),
                            **{f"{batch}{i:02}":n[b,i] for b,batch in enumerate("AB") for i in range(12)}))
                    scopes={"FULL12":full,"TEN":fixed}
                    if original:
                        scopes["AVAILABLE"]=ix
                    metrics=[k for k,_ in candidates] if original else q["swap_metrics"]
                    for d in q["dimensions"]:
                        for metric in metrics:
                            K,active,cond=maps[metric,d,lab]
                            for scope,ids in scopes.items():
                                key=dict(fold=f,G=G,rep=rep,label=lab,d=d,metric=metric,scope=scope)
                                record=measure(key,K,active,cond,n,U[:,:,:d],zz[:,:,:,:d],cc,r,ids,
                                               prefixes if original else None)
                                (points if original else exchanges).append(record)
            monitor("real",len(points)+len(exchanges))
    require((len(points),len(exchanges),len(support),len(old))==(1314,18432,1050,3078),
            "real denominators")
    for name,table in (("observed.csv",points),("exchanges.csv.gz",exchanges),
                       ("support.csv",support),("prefix.csv",prefixes)):
        write(out/name,table)
    dump(out/"exchange_summary.json",aggregate(exchanges))
    for collection in (points,exchanges):
        for row in collection:
            require(all(np.isfinite(v) for v in row.values() if isinstance(v,float)),"nonfinite")
    return dict(observed=len(points),exchanges=len(exchanges),prefix_rows=len(prefixes),
        support_rows=len(support),prior_D3=len(old),prior_max_error=res,
        max_identity_error=max(row.get("identity_error",0.) for row in points+exchanges),
        status={scope:{what:sum(row["scope"]==scope and row["status"]==what for row in points+exchanges)
                for what in ("OK","NOT_ESTIMABLE","ZERO_FIT")}
                for scope in ("FULL12","TEN","AVAILABLE")})
