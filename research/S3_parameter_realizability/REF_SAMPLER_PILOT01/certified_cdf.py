"""Full-support softmax certificates using outward-rounded dyadic arithmetic."""
from dataclasses import dataclass
from fractions import Fraction
import math
import struct

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import exp_negative_bounds


FAST_BITS = 30
SCALE = 1 << FAST_BITS
RANGE = 32
TERMS = 17
VOCAB_LIMIT = 151936
BIT_SCHEDULE = (24, 32, 40, 48, 56, 64, 80, 96, 128)


def unpack_logits(data):
    if not data or len(data) % 4 or len(data) // 4 > VOCAB_LIMIT:
        raise ValueError("Invalid FP32 vocabulary byte row")
    result = [value for (value,) in struct.iter_unpack("<f", data)]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Nonfinite canonical logit")
    return result


@dataclass(frozen=True)
class CDFBounds:
    lower: tuple[int, ...]
    upper: tuple[int, ...]
    method: str
    precision: int

    def witness(self, n, bits):
        scale = 1 << bits
        if not 0 <= n < scale:
            raise ValueError("Invalid uniform bit prefix")
        total_low, total_high = self.lower[-1], self.upper[-1]

        # Find the largest lower bin edge whose upper bound is <= n/2**bits.
        a, b = 0, len(self.upper) - 1
        while a + 1 < b:
            mid = (a + b) // 2
            if self.upper[mid] * scale <= n * total_low:
                a = mid
            else:
                b = mid
        # The last CDF edge is exactly one.
        next_lower = self.lower[a + 1] if a + 1 < len(self.lower) - 1 else total_high
        if (n + 1) * total_high > next_lower * scale:
            return None
        return {"token_id": a, "uniform_numerator": n, "uniform_bits": bits,
                "upper_left_numerator": self.upper[a], "lower_right_numerator": next_lower,
                "normalizer_lower": total_low, "normalizer_upper": total_high,
                "method": self.method, "weight_precision": self.precision}


def grid_inputs(logits):
    """Enclose the exact FP32 offsets with adjacent binary64 values."""
    top = max(logits)
    lows, highs, tails, straddles = [], [], [], []
    for x in logits:
        delta = top - x
        if delta == 0:
            low = high = 0
        else:
            low = max(0.0, math.nextafter(delta, -math.inf))
            high = math.nextafter(delta, math.inf)
        tails.append(low >= RANGE)
        straddles.append(high > RANGE)
        lows.append(math.floor(min(low, RANGE) * (SCALE // RANGE)))
        highs.append(math.ceil(min(high, RANGE) * (SCALE // RANGE)))
    return lows, highs, tails, straddles


def scalar_weights(lo_u, hi_u, tail, straddles):
    if tail:
        return 0, 1
    if hi_u == 0:
        return SCALE, SCALE
    lo = hi = tlo = thi = previous_hi = SCALE
    for n in range(1, TERMS + 1):
        denominator = n * SCALE
        tlo = tlo * lo_u // denominator
        thi = (thi * hi_u + denominator - 1) // denominator
        previous_hi = hi
        if n % 2:
            lo, hi = lo - thi, hi - tlo
        else:
            lo, hi = lo + tlo, hi + thi
    lo, hi = max(0, lo), min(SCALE, previous_hi)
    for _ in range(5):
        lo, hi = lo * lo // SCALE, (hi * hi + SCALE - 1) // SCALE
    return (0 if straddles else lo), hi


def enclose_fast_cpu(data):
    grids = grid_inputs(unpack_logits(data))
    lower, upper = [0], [0]
    for row in zip(*grids, strict=True):
        lo, hi = scalar_weights(*row)
        lower.append(lower[-1] + lo)
        upper.append(upper[-1] + hi)
    return CDFBounds(tuple(lower), tuple(upper), "Q30", FAST_BITS)


def enclose_fast_h20(data, device):
    """GPU integer circuit. The offset grid is prepared from the exact host bytes."""
    import torch

    lows, highs, tails, straddles = grid_inputs(unpack_logits(data))
    lo_u = torch.tensor(lows, dtype=torch.int64, device=device)
    hi_u = torch.tensor(highs, dtype=torch.int64, device=device)
    tail = torch.tensor(tails, dtype=torch.bool, device=device)
    straddles = torch.tensor(straddles, dtype=torch.bool, device=device)
    lo = hi = tlo = thi = previous_hi = torch.full_like(lo_u, SCALE)
    for n in range(1, TERMS + 1):
        denominator = n * SCALE
        tlo = torch.div(tlo * lo_u, denominator, rounding_mode="floor")
        thi = torch.div(thi * hi_u + denominator - 1, denominator, rounding_mode="floor")
        previous_hi = hi
        if n % 2:
            lo, hi = lo - thi, hi - tlo
        else:
            lo, hi = lo + tlo, hi + thi
    lo, hi = lo.clamp_min(0), previous_hi.clamp_max(SCALE)
    for _ in range(5):
        lo = torch.div(lo * lo, SCALE, rounding_mode="floor")
        hi = torch.div(hi * hi + SCALE - 1, SCALE, rounding_mode="floor")
    lo = torch.where(straddles | tail, 0, lo)
    hi = torch.where(tail, 1, hi)
    lo = torch.where(hi_u == 0, SCALE, lo)
    hi = torch.where(hi_u == 0, SCALE, hi)
    return CDFBounds((0, *lo.cumsum(0).cpu().tolist()), (0, *hi.cumsum(0).cpu().tolist()),
                     "Q30", FAST_BITS)


def enclose_fraction(data, precision, budget=lambda: None):
    """Independent certified fallback, with no process-wide vocabulary cache."""
    logits = unpack_logits(data)
    top = Fraction(max(logits))
    scale = 1 << precision
    lower, upper = [0], [0]
    for i, item in enumerate(logits):
        if i % 256 == 0:
            budget()
        x = top - Fraction(item)
        if x >= precision + 1:
            lo, hi = 0, 1
        else:
            exact_low, exact_high = exp_negative_bounds(x, precision)
            lo, hi = int(exact_low * scale), int(exact_high * scale)
        lower.append(lower[-1] + lo)
        upper.append(upper[-1] + hi)
    return CDFBounds(tuple(lower), tuple(upper), "FRACTION", precision)


def certified_draw(data, stream, cursor, enclose, budget=lambda: None, checkpoint=lambda _: None):
    """Leave an ambiguous draw pending at its original cursor, with no rejection."""
    numerator = count = 0
    for bits in BIT_SCHEDULE:
        budget()
        for j in range(count, bits):
            numerator = 2 * numerator + stream.bit(cursor + j)
        count = bits
        checkpoint({"bit_start": cursor, "bit_end": cursor + bits, "stream_sha256": stream.identity,
                    "uniform_bits": bits, "uniform_numerator": numerator})
        bounds = enclose(data) if bits == BIT_SCHEDULE[0] else enclose_fraction(data, 2 * bits + 32, budget)
        proof = bounds.witness(numerator, bits)
        if proof:
            return proof | {"bit_start": cursor, "bit_end": cursor + bits, "stream_sha256": stream.identity}
        del bounds
    return {"status": "UNRESOLVED", "bit_start": cursor, "bit_end": cursor + count,
            "uniform_bits": count, "uniform_numerator": numerator, "stream_sha256": stream.identity}
