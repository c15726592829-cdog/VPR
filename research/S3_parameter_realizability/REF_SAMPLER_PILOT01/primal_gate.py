"""Fail closed before a production pullback if any actual primal lacks exact evidence."""
from dataclasses import dataclass
import hashlib
from math import fsum, isfinite
import re
import struct
from typing import Callable, Sequence


VOCABULARY = 151936
DIRECTIONS = tuple(range(1, 65))
HEX_SHA = re.compile(r"[0-9a-f]{64}")
PUBLIC_ID = re.compile(r"[A-Za-z0-9_.-]+")


class ScoreGateError(RuntimeError):
    def __init__(self, code, path_id=None, offset=None, detail=None):
        self.code = code
        self.path_id = path_id
        self.offset = offset
        self.detail = detail
        where = "" if path_id is None else f" {path_id}"
        where += "" if offset is None else f" offset={offset}"
        super().__init__(code + where)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def history_sha256(tokens):
    h = hashlib.sha256(b"VPR_CANONICAL_HISTORY_U32LE_V1\0")
    h.update(struct.pack("<I", len(tokens)))
    for token in tokens:
        h.update(struct.pack("<I", token))
    return h.hexdigest()


def fp64_bits(value):
    if not isfinite(value):
        raise ValueError("Expected finite FP64 log probability")
    return struct.pack("<d", value).hex()


@dataclass(frozen=True)
class Position:
    offset: int
    history_sha256: str
    logits_sha256: str
    target: int
    logp_bits: str


@dataclass(frozen=True)
class VerifiedPath:
    path_id: str
    prompt: tuple[int, ...]
    continuation: tuple[int, ...]
    sampled: tuple[Position, ...]
    replayed: tuple[Position, ...]


@dataclass(frozen=True)
class PreparedVJP:
    history_sha256: str
    logits_fp32_le: bytes
    logp_bits: str
    pullback_all_directions: Callable[[], Sequence[float]]


def validate_inputs(paths, expected_ids, vocabulary):
    ids = tuple(p.path_id for p in paths)
    if not ids or ids != tuple(expected_ids) or len(set(ids)) != len(ids):
        raise ScoreGateError("MISSING_DUPLICATE_OR_REORDERED_PATHS")
    for p in paths:
        if not PUBLIC_ID.fullmatch(p.path_id):
            raise ScoreGateError("INVALID_PUBLIC_PATH_ID")
        T = len(p.continuation)
        if not p.prompt or not T or T != len(p.sampled) or T != len(p.replayed):
            raise ScoreGateError("INCOMPLETE_POSITION_EVIDENCE", p.path_id)
        whole = p.prompt + p.continuation
        if any(type(token) is not int or not 0 <= token < vocabulary for token in whole):
            raise ScoreGateError("INVALID_TOKEN_LAYOUT", p.path_id)
        P = len(p.prompt)
        for i, (sampled, replayed) in enumerate(zip(p.sampled, p.replayed, strict=True)):
            if sampled != replayed:
                raise ScoreGateError("SAMPLING_REPLAY_PRIMAL_MISMATCH", p.path_id, i)
            if (sampled.offset != i or sampled.target != whole[P + i] or
                    history_sha256(whole[:P + i]) != sampled.history_sha256 or
                    not HEX_SHA.fullmatch(sampled.logits_sha256)):
                raise ScoreGateError("POSITION_IDENTITY_MISMATCH", p.path_id, i)
            try:
                scalar = struct.unpack("<d", bytes.fromhex(sampled.logp_bits))[0]
            except (ValueError, struct.error):
                raise ScoreGateError("INVALID_REFERENCE_LOGP", p.path_id, i) from None
            if not isfinite(scalar) or scalar > 0 or fp64_bits(scalar) != sampled.logp_bits:
                raise ScoreGateError("INVALID_REFERENCE_LOGP", p.path_id, i)


def calculate_scores(paths, expected_ids, prepare_vjp, *, vocabulary=VOCABULARY):
    """Return only a complete run. No reverse call is made at a mismatching position."""
    paths = tuple(paths)
    validate_inputs(paths, expected_ids, vocabulary)
    results = {}
    for p in paths:
        contributions = [[] for _ in DIRECTIONS]
        primitives = []
        for pos in p.sampled:
            history = (p.prompt + p.continuation)[:len(p.prompt) + pos.offset]
            actual = prepare_vjp(p.path_id, pos.offset, history, pos.target)
            if actual.history_sha256 != pos.history_sha256:
                raise ScoreGateError("AD_HISTORY_MISMATCH", p.path_id, pos.offset)
            if len(actual.logits_fp32_le) != 4 * vocabulary:
                raise ScoreGateError("AD_LOGITS_SHAPE_MISMATCH", p.path_id, pos.offset)
            actual_sha = sha256(actual.logits_fp32_le)
            if actual_sha != pos.logits_sha256:
                raise ScoreGateError("AD_LOGITS_HASH_MISMATCH", p.path_id, pos.offset, detail={
                    "expected_sha256": pos.logits_sha256, "actual_sha256": actual_sha,
                })
            if actual.logp_bits != pos.logp_bits:
                raise ScoreGateError("AD_LOGP_BITS_MISMATCH", p.path_id, pos.offset, detail={
                    "expected_logp_bits": pos.logp_bits, "actual_logp_bits": actual.logp_bits,
                })
            values = tuple(actual.pullback_all_directions())
            if len(values) != len(DIRECTIONS) or not all(isfinite(x) for x in values):
                raise ScoreGateError("INCOMPLETE_OR_NONFINITE_PROJECTIONS", p.path_id, pos.offset)
            for column, value in zip(contributions, values, strict=True):
                column.append(value)
            primitives.append({"offset": pos.offset, "history_sha256": actual.history_sha256,
                               "logits_sha256": actual_sha, "logp_bits": actual.logp_bits,
                               "projection_values": values})
            del actual
        totals = [fsum(values) for values in contributions]
        if not all(isfinite(x) for x in totals):
            raise ScoreGateError("NONFINITE_PATH_SCORE", p.path_id)
        results[p.path_id] = {"positions_verified": len(p.sampled), "direction_ids": DIRECTIONS,
                              "score": totals, "position_ledger": primitives}
    return results
