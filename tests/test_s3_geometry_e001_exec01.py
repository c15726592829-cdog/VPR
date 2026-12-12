"""CPU acceptance of EXEC01 reference binding and frozen statistical additions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.S3_parameter_realizability.GEOMETRY_E001.access import DESIGN
from research.S3_parameter_realizability.GEOMETRY_E001.analysis import Batch, bootstrap, primary
from research.S3_parameter_realizability.GEOMETRY_E001.geometry import fit, fixed_moments, stratified_bootstrap_indices
from research.S3_parameter_realizability.GEOMETRY_E001.production import study_plan
from research.S3_parameter_realizability.GEOMETRY_E001.replay_queue import ReplayWord, replay_ordered
from research.S3_parameter_realizability.GEOMETRY_E001.reference_binding import (
    approved_pilot_reference, verified_score_preparer,
)
from research.S3_parameter_realizability.GEOMETRY_E001.secondary import kl_matched, local_prediction
from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import certified_draw,enclose_fast_cpu


def write(path,value):
    data=json.dumps(value,sort_keys=True).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class IdentityTests(unittest.TestCase):
    def test_new_qualification_digest_cannot_hide_wrong_execution_commit(self):
        ref,dirs=approved_pilot_reference()
        design=json.loads(DESIGN.read_bytes())
        dsha=hashlib.sha256(DESIGN.read_bytes()).hexdigest()
        checkouts=["a"*40,"b"*40]
        ids=["1"*64,"2"*64]
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            receipt={"scope":"DEVICE_IDENTITY_ONLY","status":"PASS","execution_commit":checkouts[0],
                     "design_sha256":dsha,"gpu_uuid_sha256":ids,"reference_identity":ref,"direction_sha256":dirs}
            plan={"approved_G":32,"execution_commit":checkouts[0],
                  "design_sha256":dsha,"prefix_manifest_sha256":design["data"]["sha256"],
                  "qualified_gpu_uuid_sha256":ids,"stage_device_seconds":{k:dict.fromkeys(ids,30)
                                                                      for k in ("sample","replay","score")},
                  "qualification_sha256":write(p/"qualification.json",receipt)}
            write(p/"run_plan.json",plan)
            self.assertEqual(study_plan(p)[0],plan)
            changed=receipt|{"execution_commit":checkouts[1]}
            # Rehash both containers so the distinct commit check, rather than a stale digest, is exercised.
            write(p/"run_plan.json",plan|{"qualification_sha256":write(p/"qualification.json",changed)})
            with self.assertRaisesRegex(ValueError,"QUALIFICATION_EXECUTION_COMMIT_MISMATCH"):
                study_plan(p)

    def test_all_actual_direction_hashes_are_required_before_using_preparer(self):
        _,expected=approved_pilot_reference()
        self.assertEqual(set(expected),{str(i) for i in range(1,65)})
        calls=[]
        prepared=lambda: calls.append("VJP")
        self.assertIs(verified_score_preparer((prepared,expected.copy()),expected),prepared)
        with tempfile.TemporaryDirectory() as root:
            report=Path(root)/"direction_binding.json"
            for wrong_id in expected:
                digest=("0"*64 if expected[wrong_id]!="0"*64 else "1"*64)
                with self.subTest(direction=wrong_id),self.assertRaisesRegex(ValueError,"ACTUAL_DIRECTION_HASH_MISMATCH"):
                    verified_score_preparer((prepared,expected|{wrong_id:digest}),expected,report=report)()
                self.assertEqual(json.loads(report.read_bytes())["different_direction_ids"],[wrong_id])
            for altered in ({k:v for k,v in expected.items() if k!="64"},expected|{"65":"0"*64}):
                with self.assertRaisesRegex(ValueError,"ACTUAL_DIRECTION_HASH_MISMATCH"):
                    verified_score_preparer((prepared,altered),expected)()
        self.assertEqual(calls,[])


class SecondaryTests(unittest.TestCase):
    def setUp(self):
        self.x=[0,0,1,1]
        self.z=np.asarray([[1.,0.],[-1.,0.],[0.,2.],[0.,-2.]])
        self.r=[1,0,1,1]
        self.c=[2,4,6,10]
        self.delta=.01
        self.a=fixed_moments(self.x,self.z,self.r,self.c,group_count=2)

    def test_complete_predictors_are_A_sized_and_B_cost_and_KL_are_independent(self):
        b=fixed_moments(self.x,2*self.z,self.r,self.c,group_count=2)
        f=fit(self.a,2,"mixture_equal")
        x=local_prediction(self.a,b,f,16/3,self.delta)
        self.assertAlmostEqual(x["P_raw_A"],8/3)
        self.assertAlmostEqual(x["P_KL_A"],.2/.75)
        self.assertAlmostEqual(x["KL"]["A_scale"],.1)
        self.assertAlmostEqual(x["KL"]["A_KL_quadratic"],.01)
        self.assertAlmostEqual(x["B_KL_cost"],.4/.75)
        self.assertAlmostEqual(x["KL"]["B"]["local_KL_quadratic"],.04)
        zero_B=fixed_moments(self.x,2*self.z,[0]*4,self.c,group_count=2)
        y=local_prediction(self.a,zero_B,f,None,self.delta)
        self.assertAlmostEqual(y["P_KL_A"],x["P_KL_A"])
        self.assertIsNone(y["B_KL_cost"])

    def test_zero_or_unestimable_A_quadratic_is_never_rescaled(self):
        constant=fixed_moments(self.x,self.z,self.r,[8]*4,group_count=2)
        yes=fit(constant,2,"mixture_equal")
        zero=local_prediction(constant,self.a,yes,0.,self.delta)
        self.assertEqual(zero["P_raw_A"],0.)
        self.assertIsNone(zero["P_KL_A"])
        self.assertIsNone(zero["KL"]["A_scale"])
        none=fixed_moments(self.x,self.z,[0]*4,self.c,group_count=2)
        self.assertIsNone(kl_matched(none,self.a,fit(none,2,"mixture_equal"),self.delta)["B"])

    def test_primary_unchanged_and_device_strata_and_diagnostics_on_mock_batches(self):
        rng=np.random.default_rng(193)
        devices=np.tile(np.asarray(["g0","g1"]*16),(12,1))
        a=Batch(rng.normal(size=(12,32,64)),rng.integers(0,2,size=(12,32)),rng.integers(2,150,size=(12,32)),
                np.zeros((12,32),dtype=bool),devices)
        b=Batch(rng.normal(size=(12,32,64)),rng.integers(0,2,size=(12,32)),rng.integers(2,150,size=(12,32)),
                np.zeros((12,32),dtype=bool),devices.copy())
        b.reward[0]=0
        expected,_=primary(a,b,8)
        added,details=primary(a,b,8,delta=self.delta)
        self.assertEqual(added,expected)
        self.assertEqual(len(added),4)
        self.assertEqual(set(details["secondary"]["H3_3_KL_matched"]),{16,32,64})
        idx=stratified_bootstrap_indices(32,rng,device=devices)
        np.testing.assert_array_equal(devices[np.arange(12)[:,None],idx],devices)
        stats=json.loads(DESIGN.read_bytes())["stats"]|{"bootstrap_reps":4}
        got=bootstrap(a,b,stats,prefix_device=True)
        self.assertEqual(got["nominal_simultaneous_confidence"],.9875)
        self.assertEqual(got["paths_per_prefix_device_and_batch"][0]["g0"],{"A":16,"B":16})
        diag=got["nonregular_diagnostics"]
        self.assertEqual(diag["local_X00_equal_d16"]["B_zero_success"]["frequencies"],{"true":4})
        self.assertEqual(sum(diag["mixture_one_sided_d64"]["A_active_constraint_ids"]["frequencies"].values()),4)
        self.assertEqual(got["stratified_primary_intervals"]["H3_1_free_B_correctness"]["requested_replicates"],4)


class ReplayTelemetryTests(unittest.TestCase):
    def test_profiled_cpu_queue_keeps_scalar_check_and_bounded_order(self):
        raw=np.asarray([0.,-1.,-2.],dtype="<f4").tobytes()
        seed=bytes(range(32))
        stream=RandomBits(seed,"profile-test","a"*64,"A",0)
        cert=certified_draw(raw,stream,0,enclose_fast_cpu)
        word=ReplayWord(("X00.A.000",0),raw,hashlib.sha256(raw).hexdigest(),"v","v",seed,"profile-test",
                        "a"*64,"A",0,0,cert,True)
        got,timing=[],{}
        replay_ordered((word,),got.append,lambda:None,workers=2,limit=4,timing=timing)
        self.assertEqual(got,[word.coordinate])
        self.assertEqual(timing["certificate_methods"],{cert["method"]:1})
        self.assertEqual(timing["scalar_baseline_checks"],1)
        self.assertEqual(timing["submitted"],timing["accepted"])
        self.assertEqual(timing["max_inflight"],1)


if __name__=="__main__":
    unittest.main()
