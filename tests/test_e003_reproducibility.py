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
