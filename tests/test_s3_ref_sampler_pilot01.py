"""CPU-only gates use artificial byte rows and fake pullbacks; no model or AD."""
from argparse import Namespace
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import (
    VOCAB_LIMIT, certified_draw, enclose_fast_cpu, enclose_fraction, unpack_logits,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import (
    approval_for, read_receipt, run as run_pilot, stop_kind, verify_checkout,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import (
    Position, PreparedVJP, ScoreGateError, VerifiedPath, calculate_scores, fp64_bits,
    history_sha256, sha256,
)


def raw(*values):
    return struct.pack("<" + "f" * len(values), *values)


class ScoreGateTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.row = raw(2., 0., -1., -2.)
        self.logp = fp64_bits(-1.)
        p = (0, 1)
        s = (2, 3, 1)
        self.pos = tuple(Position(i, history_sha256(p + s[:i]), sha256(self.row), y, self.logp)
                         for i, y in enumerate(s))
        self.path = VerifiedPath("test.A0", p, s, self.pos, self.pos)

    def prepare(self, path, offset, history, target):
        self.calls.append(("primal", offset))
        return PreparedVJP(history_sha256(history), self.row, self.logp,
                           lambda: self.reverse(offset))

    def reverse(self, offset):
        self.calls.append(("reverse", offset))
        return tuple(float(x + offset) for x in range(1, 65))

    def run_path(self, prepare=None, path=None):
        return calculate_scores([path or self.path], ["test.A0"],
                                prepare or self.prepare, vocabulary=4)

    def test_every_position_returns_all_64_directions(self):
        result = self.run_path()["test.A0"]
        self.assertEqual(result["direction_ids"], tuple(range(1, 65)))
        self.assertEqual(result["score"], [3. * (x + 1) for x in range(1, 65)])
        self.assertEqual(result["positions_verified"], 3)
        self.assertEqual([row["offset"] for row in result["position_ledger"]], [0, 1, 2])

    def test_late_hidden_logit_change_stops_before_reverse_or_next_path(self):
        extra = replace(self.path, path_id="test.B0")
        staged = []
        def prepare(path, offset, history, target):
            normal = self.prepare(path, offset, history, target)
            if offset == 1:
                # Swapping non-target logits preserves the selected logp and normalizer.
                return replace(normal, logits_fp32_le=raw(0., 2., -1., -2.))
            return normal
        with self.assertRaisesRegex(ScoreGateError, "AD_LOGITS_HASH_MISMATCH .*offset=1"):
            staged.append(calculate_scores([self.path, extra], ["test.A0", "test.B0"],
                                           prepare, vocabulary=4))
        self.assertEqual(staged, [])
        self.assertEqual(self.calls, [("primal", 0), ("reverse", 0), ("primal", 1)])

    def test_scalar_last_bit_is_checked_before_pullback(self):
        def prepare(*args):
            return replace(self.prepare(*args), logp_bits=fp64_bits(math.nextafter(-1., -2.)))
        with self.assertRaisesRegex(ScoreGateError, "AD_LOGP_BITS_MISMATCH"):
            self.run_path(prepare)
        self.assertEqual(self.calls, [("primal", 0)])

    def test_history_and_vocab_are_checked_before_pullback(self):
        for field, value, error in (("history_sha256", "0" * 64, "AD_HISTORY_MISMATCH"),
                                    ("logits_fp32_le", self.row[:-4], "AD_LOGITS_SHAPE_MISMATCH")):
            with self.subTest(field=field), self.assertRaisesRegex(ScoreGateError, error):
                self.run_path(lambda *args: replace(self.prepare(*args), **{field: value}))
        self.assertEqual(self.calls, [("primal", 0), ("primal", 0)])

    def test_missing_replay_or_wrong_target_fails_before_any_ad(self):
        for replay in (self.pos[:-1], (replace(self.pos[0], target=3),) + self.pos[1:]):
            with self.subTest(replay=replay), self.assertRaises(ScoreGateError):
                self.run_path(path=replace(self.path, replayed=replay))
        self.assertEqual(self.calls, [])

    def test_final_position_with_incomplete_or_nonfinite_projection_cannot_publish(self):
        for values in ((0.,) * 63, (0.,) * 63 + (float("nan"),)):
            def prepare(*args):
                normal = self.prepare(*args)
                return replace(normal, pullback_all_directions=lambda: values) if args[1] == 2 else normal
            with self.subTest(values=values[-1]), self.assertRaisesRegex(
                    ScoreGateError, "INCOMPLETE_OR_NONFINITE_PROJECTIONS"):
                self.run_path(prepare)


class IntervalTests(unittest.TestCase):
    def test_independent_fraction_bounds_fit_fast_envelope(self):
        # Includes the tail threshold, signed zeros, subnormals, and maximal binary32.
        inputs = [
            raw(0., -1., -32., -31.9999961853, -7., -0., -1.401298464e-45),
            raw(3.402823466e38, -3.402823466e38, 0., -1.),
            raw(0., -0.03125, -17.5, -1000.),
        ]
        for data in inputs:
            fast, fine = enclose_fast_cpu(data), enclose_fraction(data, 96)
            for i in range(len(fast.lower) - 1):
                a = Fraction(fast.lower[i+1] - fast.lower[i], 2**fast.precision)
                b = Fraction(fast.upper[i+1] - fast.upper[i], 2**fast.precision)
                x = Fraction(fine.lower[i+1] - fine.lower[i], 2**fine.precision)
                y = Fraction(fine.upper[i+1] - fine.upper[i], 2**fine.precision)
                self.assertTrue(a <= x <= y <= b)

    def test_vocab_cardinality_and_known_uniform_cells(self):
        data = raw(0.) * VOCAB_LIMIT
        cdf = enclose_fast_cpu(data)
        self.assertEqual(len(cdf.lower), VOCAB_LIMIT + 1)
        self.assertEqual(cdf.lower, cdf.upper)
        for token in (0, 1, VOCAB_LIMIT // 2, VOCAB_LIMIT - 1):
            point = Fraction(2 * token + 1, 2 * VOCAB_LIMIT)
            n = int(point * 2**24)
            self.assertEqual(cdf.witness(n, 24)["token_id"], token)

    def test_boundary_uses_more_bits_then_certifies_same_draw(self):
        class Stream:
            identity = "toy"
            def bit(self, index):
                self.last_index = index
                return int(self.point * (1 << (index + 1))) & 1
        stream = Stream()
        data = raw(0., 0., 0.)
        stream.point = Fraction(1, 3) + Fraction(1, 2**32)
        result = certified_draw(data, stream, 0, enclose_fast_cpu)
        self.assertEqual(result["token_id"], 1)
        self.assertEqual(result["method"], "FRACTION")
        self.assertEqual(stream.last_index + 1, result["bit_end"])
        self.assertEqual(result, certified_draw(data, stream, 0, enclose_fast_cpu))
        stream.point = Fraction(1, 3)
        result = certified_draw(data, stream, 0, enclose_fast_cpu)
        self.assertEqual(result["status"], "UNRESOLVED")
        self.assertEqual(result["bit_start"], 0)
        self.assertEqual(result["bit_end"], 128)
        self.assertNotIn("token_id", result)

    def test_budget_interrupt_leaves_exact_bits_of_unresolved_draw(self):
        class Stream:
            identity = "test-stream"
            def bit(self, index):
                return 1 & index
        snapshots = []
        data = raw(0., -1.)

        def interrupt(_):
            raise RuntimeError("synthetic budget stop")
        with self.assertRaisesRegex(RuntimeError, "synthetic budget stop"):
            certified_draw(data, Stream(), 17, interrupt, checkpoint=snapshots.append)
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["bit_start"], 17)
        self.assertEqual(snapshots[0]["bit_end"], 41)
        self.assertEqual(snapshots[0]["uniform_numerator"], int("10"*12, 2))

    def test_nonfinite_or_broken_word_rejected(self):
        for data in (b"a", raw(0., float("nan")), raw(float("-inf"), 0.)):
            with self.assertRaises(ValueError):
                unpack_logits(data)


class PipelineBoundaryTests(unittest.TestCase):
    def test_reject_unapproved_wrong_scope_expired_or_other_device_without_cuda(self):
        now = datetime.now(timezone.utc)
        auth = {"status":"APPROVED", "scope":"ALLOW_CERTIFY_H20", "approval_id":"fixture",
                "design_sha256":"b"*64, "execution_commit":"c"*40, "gpu_count":1,
                "physical_gpu_index":3, "driver":"fixture-driver", "max_seconds":15,
                "initial_free_gib":32, "stop_free_gib":4, "allocator_gib":24,
                "not_before_utc":(now-timedelta(minutes=1)).isoformat(),
                "expires_utc":(now+timedelta(minutes=1)).isoformat()}
        variants = (
            {"status":"PENDING"}, {"scope":"ALLOW_PILOT_SCORE64"}, {"design_sha256":"d"*64},
            {"expires_utc":(now-timedelta(seconds=1)).isoformat()}, {"physical_gpu_index":7},
        )
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {
                "CUDA_VISIBLE_DEVICES":"3", "EXEC01_DRIVER":"fixture-driver"}):
            file = Path(folder)/"approval.json"
            for var in variants:
                with self.subTest(var=var):
                    file.write_bytes(json.dumps(auth|var).encode())
                    with self.assertRaises(ValueError):
                        approval_for(file, "certify", "c"*40, "b"*64)
            file.write_bytes(json.dumps(auth).encode())
            supplied, _ = approval_for(file, "certify", "c"*40, "b"*64)
            self.assertEqual(supplied["scope"], "ALLOW_CERTIFY_H20")

    def test_pending_stage_never_creates_an_output_or_loads_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            auth = root/"pending.json"
            auth.write_bytes(b'{"scope":"ALLOW_CERTIFY_H20","status":"PENDING"}')
            target = root/"must_not_exist"
            args = Namespace(stage="certify", authorization=auth, result_root=target,
                             execution_commit="c"*40, model_snapshot=root/"unavailable_model",
                             e001_source=root/"unavailable_e001", seed_file=None)
            with self.assertRaisesRegex(ValueError, "APPROVAL_REQUIRED_FOR_THIS_STAGE"):
                run_pilot(args)
            self.assertFalse(target.exists())

    def test_approved_commit_requires_matching_clean_checkout(self):
        module = "research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot.subprocess"
        commit = "c" * 40
        with patch(module + ".check_output", return_value=commit + "\n"), patch(module + ".run") as diff:
            with self.assertRaisesRegex(ValueError, "APPROVED_CHECKOUT_MISMATCH"):
                verify_checkout("d" * 40)
            diff.assert_not_called()
            diff.return_value = CompletedProcess(args=[], returncode=1)
            with self.assertRaisesRegex(ValueError, "TRACKED_EXECUTION_FILES_CHANGED"):
                verify_checkout(commit)
            diff.return_value = CompletedProcess(args=[], returncode=0)
            verify_checkout(commit)

    def test_receipt_rejects_mutated_prerequisite_ledger(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root/"sample"
            stage.mkdir()
            artifacts = ("inputs.json","weights.json","O1.A0.json","O1.B0.json","O5.A0.json","O5.B0.json")
            for name in artifacts:
                (stage/name).write_bytes(b"original")
            receipt = {"stage":"sample","status":"PASS","design_sha256":"d"*64,
                       "execution_commit":"a"*40,"artifact_sha256":{name:sha256(b"original") for name in artifacts}}
            marker = stage/"COMPLETE.json"
            marker.write_bytes(json.dumps(receipt).encode())
            self.assertEqual(read_receipt(root, "sample", "d"*64, "a"*40), receipt)
            file = stage/"O5.B0.json"
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "PREREQUISITE_ARTIFACT_MISMATCH"):
                read_receipt(root, "sample", "d"*64, "a"*40)
            del receipt["artifact_sha256"]["O5.B0.json"]
            marker.write_bytes(json.dumps(receipt).encode())
            with self.assertRaisesRegex(ValueError, "PREREQUISITE_ARTIFACT_COVERAGE_MISMATCH"):
                read_receipt(root, "sample", "d"*64, "a"*40)

    def test_native_eos_takes_precedence_at_cap(self):
        self.assertEqual(stop_kind([1]*1023 + [151645]), "eos")
        self.assertEqual(stop_kind([1]*1024), "length")
        with self.assertRaisesRegex(ValueError, "INVALID_STOP_HISTORY"):
            stop_kind([151643, 1])


if __name__ == "__main__":
    unittest.main()
