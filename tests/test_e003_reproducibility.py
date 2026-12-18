"""E003 pre-generation contract tests, CPU only."""
import sys
from pathlib import Path
import numpy as np
import pytest

S = Path(__file__).resolve().parents[1] / "research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY"
sys.path.insert(0,str(S))
from e003 import (DATA,MODELS,P,apply,load_table,predictions,require_lock,save,schedule,
                  seal,stream,validate_plan,weights,file_sha)
from guard import select
from statistics_e003 import verdict, paired, conditional, harms, resampling, stats
from verify_e003 import centered_weights, effect, ci
sys.path.pop(0)


def roster():
    return [dict(ds=d,i=i,id=d+str(i),norm=d+str(i),widths=[100,108]) for d in DATA for i in range(256)]


def test_balance():
    items=roster()
    validate_plan(items)
    streams=[]
    for mod in MODELS:
        counts={}
        for phase in P["phases"]:
            for slot in range(4):
                groups=list(schedule(items,phase,slot,mod))
                assert len(groups)==16
                for k,g,r,a in groups:
                    streams.append(stream(k))
                    for q in g:
                        counts.setdefault((q["id"],a),set()).add(slot)
        assert len(counts)==2048 and all(t==set(range(4)) for t in counts.values())
    assert len(set(streams))==256


def test_duplicate_source():
    items=roster()
    items[2]["norm"]=items[0]["norm"]
    with pytest.raises(ValueError):
        validate_plan(items)


def test_preserve_and_cross():
    u=np.array([[[1,1,-35],[1,1,-180],[0,0,-20],[0,0,-10]]])
    v=u[:,::-1].copy()
    v[0,1,0]=1
    q=weights(u)
    assert q[0,0]>.25 and q[0,1]<.25 and np.allclose(q[0,2:],.25)
    assert abs(apply(q,u)[0,0])<1e-10 and apply(q,u)[0,2]>0
    assert apply(q,v)[0,0]<0
    assert np.allclose(weights(u*0),.25)
    u[:,0,0]=0
    assert np.allclose(weights(u),.25)


def test_predictions():
    z=np.zeros((512,2,4,3))
    z[:,0,:,0]=1
    z[:,0,:,2]=[-1,-2,-3,-4]
    fixed=predictions(z,roster())
    z[:,1,0,0]=1
    change=predictions(z,roster())
    assert fixed[0]["q"]==change[0]["q"] and fixed[0]["forecast"]!=change[0]["forecast"]


def test_lock_tamper(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("export").mkdir()
    for name in ["roster","preflight","predictions","AB","AB_resources","AB_devices"]+[
            f"AB_worker{i}" for i in range(4)]:
        save(Path("export",name+".json"),[name])
    lock=Path("export/commitment.json")
    save(lock,seal())
    h=file_sha(lock)
    require_lock(h)
    Path("export/predictions.json").write_bytes(b"[]")
    with pytest.raises(ValueError):
        require_lock(h)


def test_defensive_device_choice():
    devices=[dict(gpu="H20",fingerprint=str(i),driver="d",index=i,utilization=7-i,
                  free_mib=52000) for i in range(8)]
    chosen=select([devices]*3)
    assert [i["index"] for i in chosen]==[7,6,5,4]
    devices[7]["free_mib"]=40000
    with pytest.raises(ValueError):
        select([devices]*3,chosen)


@pytest.mark.parametrize("case",["label","cut","stream","missing","duplicate"])
def test_bad_panel(case):
    items=roster()
    rows=[dict(id=q["id"],ds=q["ds"],model="main",r=r,a=a,slot=(q["i"]+ord(r)-65)%4,
          v0=1,v0_status="correct",v1=0,v1_status="incorrect",out=12,stop="eos",
          **{"in":q["widths"][a//2]}) for q in items for r in "AB" for a in range(4)]
    assert load_table(rows,items,"AB","main").shape==(512,2,4,3)
    if case=="label":
        rows[0]["v0"]=0
    elif case=="cut":
        rows[0]["stop"]="length"
    elif case=="stream":
        rows[0]["slot"]=2
    elif case=="missing":
        rows.pop()
    else:
        rows.append(rows[1])
    with pytest.raises(ValueError):
        load_table(rows,items,"AB","main")


@pytest.mark.parametrize("tau",[32,64,128])
def test_independent_algebra(tau):
    rng=np.random.default_rng(42)
    z=rng.integers(0,2,size=(32,4,4,3))
    z[:,:,:,2]=-rng.integers(5,1537,size=(32,4,4))
    z[0,:,:,0]=0
    z[1,:,:,0]=1
    q,same,cross,cover=paired(z,tau)
    assert cover["total"]==128 and cover["unchanged"]>=4
    for i,arr in enumerate(z):
        for a,b in ((0,1),(1,0),(2,3),(3,2)):
            delta=centered_weights(arr[a],tau)
            np.testing.assert_allclose(q[i,a],np.add(.25,delta),atol=1e-12)
            np.testing.assert_allclose(cross[i,a],effect(delta,arr[b]),atol=1e-11)
            gap=effect(q[i,a]-q[i,b],arr[a]-arr[b])/2
            np.testing.assert_allclose((same[i,[a,b]]-cross[i,[a,b]]).mean(0),gap,atol=1e-10)


def test_signed_and_empty_support():
    z=np.zeros((10,4,4,3))
    assert conditional(z,weights(z),0)["status"]=="UNESTIMABLE"
    h=harms(np.asarray([1.,-.02,1e-14,0]))
    assert (h["worse"],h["ties"],h["better"])==(1,2,1)
    z[:,:,:,0]=1
    z[:,:,:,2]=[-1,-2,-3,-4]
    ratio=conditional(z,weights(z),0)
    assert ratio["within"]<0 and abs(ratio["other"])<1e-12


@pytest.mark.parametrize("pt,lower,savings,want",[
    (.01,0,.1,"SUPPORTED"),(.01,-.01,.1,"INSUFFICIENT_EVIDENCE"),
    (-.001,-.001,.1,"NOT_MET"),(.01,.01,0,"NOT_MET")])
def test_no_rescue(pt,lower,savings,want):
    def fixture():
        return {"panels":{p:{"cross":{"mean":[.01,.1,1],"ci95":[[0,.1],[0,.2],[.01,2]]}}
                          for p in ("AB","CD","both")}}
    a,b=fixture(),fixture()
    b["panels"]["CD"]["cross"]["mean"]=[pt,.1,savings]
    b["panels"]["both"]["cross"]["ci95"][0][0]=lower
    assert verdict([a,b])["joint"]==want
    if savings>0:
        assert verdict([a,b],1)["joint"]=="SUPPORTED"


def test_bootstrap_pairing():
    f=resampling()
    assert f.shape==(10000,512) and np.all(f[:,:256].sum(1)==.5) and np.all(f[:,256:].sum(1)==.5)
    x=np.arange(512.)[:,None]
    x=np.column_stack((x,-x,x**2))
    x[:,2]*=1e-3
    g=np.random.Generator(np.random.PCG64(2026121833))
    draws=np.column_stack([g.integers(0,256,(10000,256))+start for start in (0,256)])
    np.testing.assert_allclose(ci(x,draws),stats(f,x)["ci95"],rtol=0,atol=1e-9)
    with pytest.raises(ValueError):
        stats(f,x[:-1])
