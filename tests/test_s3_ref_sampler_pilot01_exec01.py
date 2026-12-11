"""CPU-only tests of EXEC01's local JVP comparison and interruption record."""
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import certified_draw, enclose_fast_cpu
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.jvp_gate import (
    JVP_DIRECTIONS, check_direction, positions,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import (
    DESIGN, EXEC01_DESIGN, digest_file, exec01_limits, proof_row, read, write,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import ScoreGateError, fp64_bits, history_sha256, sha256
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.sampling_ledger import audit, bit_prefix, verify_witness


class LocalJvpTests(unittest.TestCase):
    def setUp(self):
        self.row = struct.pack("<3f", 0., -1., -2.)
        self.values = tuple([1.0] * 64)
        self.logp = fp64_bits(-0.25)

    def compare(self, value, direction=8, row=None, logp=None):
        return check_direction("O1.A0", 0, direction, self.values, sha256(self.row), self.logp,
                               self.row if row is None else row, self.logp if logp is None else logp, value)

    def test_two_registered_directions_and_singleton_dedup(self):
        self.assertEqual(JVP_DIRECTIONS, (8, 48))
        self.assertEqual(positions(0), (0,))
        self.assertEqual(positions(15), (0, 15))
        self.assertEqual(sum(len(positions(last)) * len(JVP_DIRECTIONS) for last in (0,5,9,3)), 14)
        self.assertEqual(self.compare(1.01015, direction=48)["direction"], 48)

    def test_jvp_primal_and_directional_mismatches_are_fatal(self):
        with self.assertRaisesRegex(ScoreGateError, "JVP_PRIMAL_MISMATCH"):
            self.compare(1.0, row=struct.pack("<3f", 0., -2., -1.))
        with self.assertRaisesRegex(ScoreGateError, "JVP_PRIMAL_MISMATCH"):
            self.compare(1.0, logp=fp64_bits(-0.25000000000000006))
        with self.assertRaisesRegex(ScoreGateError, "UNREGISTERED_JVP_DIRECTION"):
            self.compare(1.0, direction=16)
        with self.assertRaisesRegex(ScoreGateError, "JVP_DIRECTIONAL_MISMATCH") as failure:
            self.compare(0.99 - 0.0002)
        self.assertEqual(failure.exception.detail["direction"], 8)
        with self.assertRaisesRegex(ScoreGateError, "NONFINITE_JVP_COMPARISON"):
            self.compare(float("nan"))

    def test_jvp_requires_separate_score_scope_and_same_frozen_plan(self):
        plan, parent_hash, plan_hash = read(EXEC01_DESIGN), digest_file(DESIGN), digest_file(EXEC01_DESIGN)
        record = {"exec01_design_sha256": plan_hash, "max_seconds": 1800, "allocator_gib": 24,
                  "initial_free_gib": 32, "stop_free_gib": 4, "extra_jvp_max_calls": 16}
        self.assertEqual(exec01_limits(record, "score", parent_hash, plan, plan_hash), 16)
        self.assertEqual(exec01_limits(record | {"extra_jvp_max_calls": 0}, "score", parent_hash, plan, plan_hash), 0)
        with self.assertRaisesRegex(ValueError, "JVP_SCOPE_OR_LIMIT_MISMATCH"):
            exec01_limits(record, "certify", parent_hash, plan, plan_hash)
        with self.assertRaisesRegex(ValueError, "EXEC01_DESIGN_BINDING_MISMATCH"):
            exec01_limits(record, "score", parent_hash, plan, "a"*64)
        with self.assertRaisesRegex(ValueError, "EXEC01_RESOURCE_LIMIT_MISMATCH"):
            exec01_limits(record | {"max_seconds": 7201}, "score", parent_hash, plan, plan_hash)


class InterruptedLedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seed = bytes(range(32))
        self.prompt = (2, 3)
        self.path = "O1.A0"
        namespace = "synthetic-ledger-tests"
        self.stream = RandomBits(self.seed, namespace, history_sha256(self.prompt), "A", 0)
        self.logits = struct.pack("<3f", 0., -1., -2.)
        self.plan = {"namespace": namespace, "seed_sha256": hashlib.sha256(self.seed).hexdigest(),
                     "eos": [151645], "max_tokens_per_path": 1024,
                     "paths": [{"path_id": self.path, "prompt": self.prompt, "stream_sha256": self.stream.identity}]}
        write(self.root/"sampling_plan.json", self.plan)
        self.proof = certified_draw(self.logits, self.stream, 0, enclose_fast_cpu)
        self.step = proof_row(0, self.prompt, self.proof["token_id"], self.logits, -1., self.proof)
        write(self.root/f"{self.path}.step0000.json", self.step)

    def marker(self, offset, cursor, history, bits=24):
        return {"status": "PENDING", "path_id": self.path, "offset": offset,
                "history_sha256": history_sha256(history), "logits_sha256": sha256(self.logits),
                "uniform_cell": {"bit_start": cursor, "bit_end": cursor+bits, "stream_sha256": self.stream.identity,
                                 "uniform_bits": bits, "uniform_numerator": bit_prefix(self.stream, cursor, bits)}}

    def test_atomic_step_before_marker_change_keeps_committed_token(self):
        stale = self.marker(0, 0, self.prompt, self.proof["uniform_bits"])
        write(self.root/"inflight.json", stale)
        result = audit(self.root, self.seed)
        self.assertEqual(result["total_committed_tokens"], 1)
        self.assertEqual(result["paths"][0]["bits_committed"], self.proof["bit_end"])
        self.assertEqual(result["paths"][0]["current_history_sha256"],
                         history_sha256(self.prompt+(self.step["target"],)))

    def test_pending_cell_reconstruction_and_corruption(self):
        marker = self.marker(1, self.proof["bit_end"], self.prompt + (self.step["target"],))
        write(self.root/"inflight.json", marker)
        self.assertTrue(audit(self.root, self.seed)["pending_record_exists"])
        marker["uniform_cell"]["uniform_numerator"] ^= 1
        write(self.root/"inflight.json", marker)
        with self.assertRaisesRegex(ValueError, "LEDGER_STREAM_OR_CURSOR_MISMATCH"):
            audit(self.root, self.seed)
        with self.assertRaisesRegex(ValueError, "LEDGER_SEED_MISMATCH"):
            audit(self.root, b"x"*32)

    def test_bad_certificate_is_not_considered_a_committed_token(self):
        cert = self.step["certificate"] | {"lower_right_numerator": 0}
        with self.assertRaisesRegex(ValueError, "LEDGER_INVALID_COMMITTED_CERTIFICATE"):
            verify_witness(self.step | {"certificate": cert})


if __name__ == "__main__":
    unittest.main()
