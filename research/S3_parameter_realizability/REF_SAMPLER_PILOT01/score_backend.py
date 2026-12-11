"""Future approved H20 production adapter for the fail-closed primal gate."""
import math
import time

from .jvp_gate import JVP_DIRECTIONS, check_direction, positions
from .primal_gate import DIRECTIONS, PreparedVJP, ScoreGateError, fp64_bits, history_sha256, sha256


def make_vjp_preparer(model, spec, device, budget, final_offsets, projection_checks, phase_seconds,
                      jvp_limit, jvp_checks, counters):
    import numpy as np
    import torch

    from research.S3_parameter_realizability.PRE02_EXEC01.inputs import ROOT
    from research.S3_parameter_realizability.PRE02_EXEC01.kernels import cpu_logits, logprobs
    from research.S3_parameter_realizability.PRE02_EXEC01.runtime import tensor_sha
    from research.S3_parameter_realizability.PRE02_EXEC02.execute import directions_for, functional_logits

    bank_spec = dict(spec, directions_one_based=list(DIRECTIONS))
    basis = directions_for(bank_spec, device)
    direction_hashes = {str(i): tensor_sha(basis[i]) for i in DIRECTIONS}
    dense = torch.stack(tuple(basis.values())).reshape(len(DIRECTIONS), -1)
    del basis
    factors = np.load(ROOT / spec["direction_bank"], allow_pickle=False)
    target_name = spec["parameter"]
    base = model.get_parameter(target_name).detach()

    def prepare(path_id, offset, history, label):
        budget()
        started = time.perf_counter()
        source = torch.tensor([history], dtype=torch.long, device=device)
        evaluate = functional_logits(model, target_name, source)

        def objective(weight):
            logits = evaluate(weight)
            return logprobs(logits)[label], logits

        # The auxiliary logits are from this actual VJP forward. The reverse
        # closure remains unused until calculate_scores accepts both primals.
        with torch.enable_grad():
            primal, reverse, logits = torch.func.vjp(objective, base, has_aux=True)
        if primal.dtype != torch.float64 or not math.isfinite(float(primal)):
            raise ScoreGateError("INVALID_AD_PRIMAL", path_id, offset)
        encoded = cpu_logits(logits).tobytes()
        binary64 = fp64_bits(float(primal))
        phase_seconds["vjp_primal_and_record"] += time.perf_counter() - started

        def pullback():
            budget()
            started = time.perf_counter()
            gradient, = reverse(torch.ones_like(primal))
            torch.cuda.synchronize(device)
            phase_seconds["vjp_reverse"] += time.perf_counter() - started
            started = time.perf_counter()
            double = gradient.detach().reshape(-1).double()
            projected = []
            for start in range(0, len(DIRECTIONS), 8):
                projected.extend(torch.mv(dense[start:start+8].double(), double).tolist())
            phase_seconds["64_direction_projection"] += time.perf_counter() - started
            if offset in positions(final_offsets[path_id]):
                started = time.perf_counter()
                host_gradient = gradient.detach().cpu().numpy().astype(np.float64)
                independent = []
                for i in DIRECTIONS:
                    u, v = factors[0, :, i-1], factors[1, :, i-1]
                    round_once = (u[:, None] * v[None, :]).astype("<f4").astype(np.float64)
                    independent.append(float(np.einsum("ij,ij->", host_gradient, round_once)))
                if not all(math.isfinite(x) for x in projected + independent):
                    raise ScoreGateError("NONFINITE_INDEPENDENT_PROJECTION", path_id, offset)
                if not all(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
                           for a, b in zip(projected, independent, strict=True)):
                    comparison = [{"direction": i, "vjp_projection": a, "cpu_projection": b}
                                  for i, a, b in zip(DIRECTIONS, projected, independent, strict=True)
                                  if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)]
                    raise ScoreGateError("INDEPENDENT_PROJECTION_MISMATCH", path_id, offset,
                                         detail={"failures": comparison})
                projection_checks.append({
                    "path_id": path_id, "offset": offset, "directions": len(DIRECTIONS),
                    "max_abs": max(abs(a-b) for a, b in zip(projected, independent, strict=True)),
                })
                phase_seconds["independent_cpu_projection"] += time.perf_counter() - started
                if jvp_limit:
                    for direction in JVP_DIRECTIONS:
                        budget()
                        if counters["jvp_calls"] >= jvp_limit:
                            raise ScoreGateError("JVP_BUDGET_EXCEEDED", path_id, offset)
                        counters["jvp_calls"] += 1
                        started = time.perf_counter()
                        tangent = dense[DIRECTIONS.index(direction)].view_as(base)
                        with torch.enable_grad():
                            jvp_primal, jvp_value, jvp_raw = torch.func.jvp(objective, (base,), (tangent,), has_aux=True)
                        if jvp_primal.dtype != torch.float64 or not math.isfinite(float(jvp_primal)):
                            raise ScoreGateError("INVALID_JVP_PRIMAL", path_id, offset, detail={"direction": direction})
                        jvp_checks.append(check_direction(
                            path_id, offset, direction, projected, sha256(encoded), binary64,
                            cpu_logits(jvp_raw).tobytes(), fp64_bits(float(jvp_primal)), float(jvp_value),
                        ))
                        phase_seconds["jvp_local_check"] += time.perf_counter() - started
            return projected

        return PreparedVJP(history_sha256(history), encoded, binary64, pullback)

    return prepare, direction_hashes
