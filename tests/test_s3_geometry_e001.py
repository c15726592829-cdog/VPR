"""CPU-only acceptance experiments with mock rows, scores and interrupted databases."""
from dataclasses import replace
from fractions import Fraction
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import certified_draw, enclose_fast_cpu
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import proof_row
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import (
    PreparedVJP,ScoreGateError,fp64_bits,history_sha256,
)
from research.S3_parameter_realizability.GEOMETRY_E001.analysis import batches,quantile_ci
from research.S3_parameter_realizability.GEOMETRY_E001.coordinates import coordinates, fixed_shards
from research.S3_parameter_realizability.GEOMETRY_E001.cpu_certification import ToyBits, artificial, equal_bounds
from research.S3_parameter_realizability.GEOMETRY_E001.geometry import (
    evaluate, fit, fixed_moments, retained_span_error, spectrum, stratified_bootstrap_indices,
)
from research.S3_parameter_realizability.GEOMETRY_E001.ledger import Ledger
from research.S3_parameter_realizability.GEOMETRY_E001.path_pipeline import independent_replay,sample_path,validated_score
from research.S3_parameter_realizability.GEOMETRY_E001.q30 import enclose_vector
from research.S3_parameter_realizability.GEOMETRY_E001.replay_queue import ReplayWord, replay_ordered


SEED = bytes(range(32))
RAW = struct.pack("<3f",0.,-1.,-2.)
PROMPT = (7,8)
BIND = {"seed_sha256":hashlib.sha256(SEED).hexdigest(),"prefix_sha256":history_sha256(PROMPT),
        "namespace":"cpu-test","batch":"A","index":0,"qualified_device":"fixture","reference_design":"canonical-fixture"}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.p=[0,0,1,1]
        self.z=[[1,0],[-1,0],[0,2],[0,-2]]
        self.r=[1,0,1,1]
        self.cost=[2,4,6,10]
        self.a=fixed_moments(self.p,self.z,self.r,self.cost,group_count=2)

    def test_weighted_mixture_exact_derivatives_and_decomposition(self):
        a=self.a
        self.assertEqual((a.p,a.mu,a.V,a.uncentered_energy,a.between_prefix_energy),(0.75,6.,4.,8.,4.))
        np.testing.assert_array_equal(a.F,np.diag([0.5,2.]))
        np.testing.assert_array_equal(a.b,[1.,2.])
        np.testing.assert_array_equal(a.g,[0.25,0.])
        self.assertEqual(a.prefix_success_cost,(2.,8.))
        self.assertAlmostEqual(fit(a,2,"free")["chi"],1.)
        f=fit(a,2,"mixture_equal")
        self.assertAlmostEqual(f["chi"],0.5)
        self.assertAlmostEqual(f["solution"].L_constraint,2.)
        got=evaluate(a,f["solution"].direction)
        self.assertAlmostEqual(got["correctness_derivative"],0.)
        self.assertAlmostEqual(got["cost_improvement_derivative"],2./0.75)
        self.assertAlmostEqual(got["local_KL_quadratic"],1.)
        self.assertAlmostEqual(got["prefix"][1]["cost_improvement_derivative"],4.)
        self.assertAlmostEqual(got["equal_question_cost_improvement_derivative"],2.)
        self.assertAlmostEqual(retained_span_error(a,1,2),0.)

    def test_centering_rank_ridge_and_zero_success(self):
        shifted=np.array(self.z)+np.array([[3,2],[3,2],[4,0],[4,0]])
        raw= fixed_moments(self.p,shifted,self.r,self.cost,group_count=2)
        ctr= fixed_moments(self.p,shifted,self.r,self.cost,group_count=2,center_score=True)
        self.assertFalse(np.allclose(raw.F,ctr.F))
        np.testing.assert_array_equal(ctr.F,self.a.F)
        np.testing.assert_allclose(raw.b,ctr.b)
        self.assertIsNone(fit(ctr,2,"prefix_equal",trace_multiplier=1e-4)["chi"])
        zero=fixed_moments(self.p,shifted,[0,0,0,0],self.cost,group_count=2)
        self.assertIsNone(zero.mu)
        self.assertIsNone(fit(zero,2,"free")["chi"])
        self.assertIsNone(evaluate(zero,[1.,2.])["cost_improvement_derivative"])
        rank=fixed_moments(self.p,[[1,2]]*4,self.r,self.cost,group_count=2,center_score=True)
        self.assertEqual(spectrum(rank,2)["rank"],0)

    def test_coordinates_and_g_bootstrap_share_only_registered_prefix_blocks(self):
        self.assertEqual(coordinates(128)[:len(coordinates(64))],coordinates(64))
        self.assertEqual(coordinates(64)[:len(coordinates(32))],coordinates(32))
        self.assertEqual(len(set(c.uid for c in coordinates(32))),768)
        shards=fixed_shards(32,("A-device","B-device"))
        self.assertEqual([len(xs) for xs in shards.values()],[384,384])
        for shard in shards.values():
            self.assertEqual({(c.prefix,c.index) for c in shard if c.batch=="A"},
                             {(c.prefix,c.index) for c in shard if c.batch=="B"})
        indices=stratified_bootstrap_indices(128,np.random.default_rng(20261211))
        self.assertEqual(indices.shape,(12,128))
        for i,j in ((0,32),(32,64),(64,128)):
            self.assertTrue(np.all((indices[:,i:j]>=i)&(indices[:,i:j]<j)))
        np.testing.assert_array_equal(indices[:,:32],stratified_bootstrap_indices(32,np.random.default_rng(20261211)))

    def test_exact_formal_input_denominator_and_insufficient_bootstrap_coverage(self):
        rows=[{"prefix_id":c.prefix,"batch":c.batch,"rollout_index":c.index,"cost_tokens":1,
               "stop":"eos","score":[0.]*64,"V0":False} for c in coordinates(32)]
        a,b=batches(rows,32,"V0")
        self.assertEqual(a.score.shape,b.score.shape)
        self.assertEqual(a.score.shape,(12,32,64))
        with self.assertRaisesRegex(ValueError,"EXACT_A_B_PATH_INVENTORY_REQUIRED"):
            batches(rows[:-1],32,"V0")
        self.assertIsNone(quantile_ci([1.,None,None],3,.95,.9)["interval"])


class CertificationTests(unittest.TestCase):
    def test_artificial_word_width_bounds_tail_fallback_and_unresolved(self):
        x=artificial()
        self.assertEqual(len(x["cdf_cases"]),5)
        self.assertEqual([r["case"] for r in x["fallback_cases"]],["FRACTION","UNRESOLVED"])
        self.assertEqual(x["fallback_cases"][-1]["bits"],128)

    def test_genuine_binary32_neighbors_and_invalid_rows(self):
        close=np.float32(-32)
        raw=np.array([0,-0.,close,np.nextafter(close,np.float32(np.inf)),np.nextafter(close,np.float32(-np.inf)),
                      np.finfo(np.float32).smallest_subnormal,-np.finfo(np.float32).max],dtype="<f4").tobytes()
        equal_bounds(raw)
        for b in (b"x",struct.pack("<f",float("nan")),struct.pack("<f",float("inf"))):
            with self.assertRaises(ValueError):
                enclose_vector(b)
        stream=ToyBits(Fraction(1,3)+Fraction(1,2**32))
        toy=struct.pack("<3f",0.,0.,0.)
        self.assertEqual(certified_draw(toy,stream,0,enclose_fast_cpu),certified_draw(toy,stream,0,enclose_vector))

    def test_ordered_worker_gate_stops_on_failed_evidence(self):
        with tempfile.TemporaryDirectory() as t, Ledger(Path(t)/"one.sqlite",BIND,PROMPT,SEED) as ledger:
            proof=certified_draw(RAW,ledger.stream,0,enclose_fast_cpu)
            job=ReplayWord(("X00.A.000",0),RAW,hashlib.sha256(RAW).hexdigest(),"same","same",
                           SEED,BIND["namespace"],BIND["prefix_sha256"],"A",0,0,proof)
        good=[]
        replay_ordered((job,replace(job,coordinate=("X00.A.000",1))),good.append,lambda:None,workers=2,limit=2)
        self.assertEqual(good,[("X00.A.000",0),("X00.A.000",1)])
        good.clear()
        with self.assertRaisesRegex(ValueError,"REPLAY_RAW_OR_PROBABILITY_MISMATCH"):
            replay_ordered((replace(job,probability_bits="changed"),job),good.append,lambda:None,workers=2,limit=2)
        self.assertEqual(good,[])


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"path.sqlite"

    def fresh(self):
        return Ledger(self.path,BIND,PROMPT,SEED)

    @staticmethod
    def start(book):
        book.reserve_forward(0,2)
        book.bind_primal(0,RAW)
        proof=certified_draw(RAW,book.stream,0,enclose_vector,checkpoint=lambda cell:book.checkpoint(0,cell))
        return proof_row(0,PROMPT,proof["token_id"],RAW,-1.,proof)

    def test_os_exit_during_transaction_rolls_back_then_reuses_same_draw(self):
        with self.fresh() as book:
            word=self.start(book)
        crash="import os,sqlite3,sys; db=sqlite3.connect(sys.argv[1]); db.execute('BEGIN IMMEDIATE'); db.execute('DELETE FROM pending'); os._exit(19)"
        self.assertEqual(subprocess.run([sys.executable,"-B","-c",crash,str(self.path)],check=False).returncode,19)
        with self.fresh() as book:
            self.assertEqual(book.audit()["cursor"],0)
            after=self.start(book)
            self.assertEqual(after,word)
            book.commit(0,after)
            self.assertEqual(book.audit()["rows"],[word])

    def test_commit_before_stale_activity_marker_and_duplicate_work(self):
        marker=self.path.with_suffix(".activity")
        with self.fresh() as book:
            word=self.start(book)
            marker.write_text("0 still pending",encoding="utf8")
            book.commit(0,word)
        with self.fresh() as book:
            self.assertEqual(book.audit()["history"],PROMPT+(word["target"],))
            self.assertEqual(book.audit()["cursor"],word["certificate"]["bit_end"])
            self.assertIsNone(book.audit()["pending"])
            with self.assertRaisesRegex(ValueError,"DUPLICATE_OR_UNPLANNED_TOKEN"):
                book.commit(0,word)

    def test_recovery_rejects_kernel_or_raw_row_mismatch(self):
        with self.fresh() as book:
            self.start(book)
        with self.assertRaisesRegex(ValueError,"IMMUTABLE_PATH_BINDING_MISMATCH"):
            Ledger(self.path,BIND|{"reference_design":"other"},PROMPT,SEED)
        with self.fresh() as book:
            with self.assertRaisesRegex(ValueError,"RECOVERY_LOGITS_HASH_MISMATCH"):
                book.bind_primal(0,RAW[::-1])

    def test_cursor_or_rng_cell_corruption_never_advances(self):
        with self.fresh() as book:
            word=self.start(book)
            expected=book.audit()["pending"]
            cell={k:word["certificate"][k] for k in ("bit_start","bit_end","uniform_bits","uniform_numerator","stream_sha256")}
            for key,value in (("bit_start",1),("uniform_numerator",cell["uniform_numerator"]^1)):
                with self.assertRaisesRegex(ValueError,"LEDGER_STREAM_OR_CURSOR_MISMATCH"):
                    book.checkpoint(0,cell|{key:value})
                self.assertEqual(book.audit()["pending"],expected)
            self.assertEqual(book.audit()["cursor"],0)

    def test_sample_then_replay_then_score_on_artificial_eos(self):
        logits=np.full(151936,-1000.,dtype="<f4")
        logits[151645]=0.
        raw=logits.tobytes()
        logp=np.full(151936,-1000.,dtype=np.float64)
        logp[151645]=0.
        def forward(history):
            self.assertEqual(history,PROMPT)
            return raw,logp
        def unchanged(*_):
            return None
        with self.fresh() as ledger:
            sampled=sample_path(ledger,forward,enclose_vector,lambda:None,2,unchanged)
            self.assertEqual(sampled["continuation"],(151645,))
        replay=independent_replay("X00.A.000", BIND, sampled, SEED, forward, lambda:None,unchanged,workers=1,limit=1)
        def vjp(_route,_offset,history,_token):
            return PreparedVJP(history_sha256(history),raw,fp64_bits(0.),lambda:[0.5]*64)
        values=validated_score("X00.A.000",sampled,replay,vjp)
        self.assertEqual(values["score"],[0.5]*64)
        ran=[]
        with self.assertRaisesRegex(ScoreGateError,"AD_LOGP_BITS_MISMATCH"):
            validated_score("X00.A.000",sampled,replay,
                            lambda *_:PreparedVJP(history_sha256(PROMPT),raw,fp64_bits(-1.),lambda:ran.append(1)))
        self.assertEqual(ran,[])


if __name__ == "__main__":
    unittest.main()
