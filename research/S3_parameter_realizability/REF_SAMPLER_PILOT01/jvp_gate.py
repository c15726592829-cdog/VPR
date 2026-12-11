"""Frozen local forward-mode checks for two non-boundary directions."""
import math

from .primal_gate import DIRECTIONS, ScoreGateError, sha256


JVP_DIRECTIONS = (8, 48)
MAX_JVP_CALLS = 16
JVP_ATOL = 1e-4
JVP_RTOL = 0.01


def positions(last_offset):
    return (0,) if last_offset == 0 else (0, last_offset)


def check_direction(path_id, offset, direction, projections, expected_row_hash, expected_logp,
                    actual_row, actual_logp, tangent):
    if direction not in JVP_DIRECTIONS:
        raise ScoreGateError("UNREGISTERED_JVP_DIRECTION", path_id, offset)
    actual_row_hash = sha256(actual_row)
    if actual_row_hash != expected_row_hash or actual_logp != expected_logp:
        raise ScoreGateError("JVP_PRIMAL_MISMATCH", path_id, offset, detail={
            "direction": direction, "reference_logits_sha256": expected_row_hash,
            "jvp_logits_sha256": actual_row_hash, "logp_bits_equal": actual_logp == expected_logp,
        })
    vjp = projections[DIRECTIONS.index(direction)]
    if not math.isfinite(vjp) or not math.isfinite(tangent):
        raise ScoreGateError("NONFINITE_JVP_COMPARISON", path_id, offset, detail={"direction": direction})
    tolerance = JVP_ATOL + JVP_RTOL * max(abs(vjp), abs(tangent))
    record = {"path_id": path_id, "offset": offset, "direction": direction, "vjp": vjp, "jvp": tangent,
              "abs_error": abs(vjp - tangent), "tolerance": tolerance, "logits_sha256": actual_row_hash}
    if record["abs_error"] > tolerance:
        raise ScoreGateError("JVP_DIRECTIONAL_MISMATCH", path_id, offset, detail=record)
    return record
