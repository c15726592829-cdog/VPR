"""Independent vectorized Q30 integer certification of canonical FP32 rows."""
from bisect import bisect_right

import numpy as np

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import (
    CDFBounds, FAST_BITS, RANGE, SCALE, TERMS, VOCAB_LIMIT,
)


class VectorCDF(CDFBounds):
    def witness(self, n, bits):
        dyadic = 1 << bits
        if not 0 <= n < dyadic:
            raise ValueError("Invalid uniform bit prefix")
        total_low, total_high = self.lower[-1], self.upper[-1]
        threshold = n * total_low // dyadic
        word = bisect_right(self.upper, threshold, hi=len(self.upper)-1) - 1
        upper_left = self.upper[word]
        lower_right = self.lower[word+1] if word+1 < len(self.lower)-1 else total_high
        if (n+1)*total_high > lower_right*dyadic:
            return None
        return {"token_id": word, "uniform_numerator": n, "uniform_bits": bits,
                "upper_left_numerator": upper_left, "lower_right_numerator": lower_right,
                "normalizer_lower": total_low, "normalizer_upper": total_high,
                "method": self.method, "weight_precision": self.precision}


def enclose_vector(data):
    if not data or len(data) % 4 or len(data)//4 > VOCAB_LIMIT:
        raise ValueError("Invalid FP32 vocabulary byte row")
    logits = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite canonical logit")
    delta = logits.max() - logits
    lower = np.maximum(np.nextafter(delta, -np.inf), 0.)
    upper = np.where(delta == 0., 0., np.nextafter(delta, np.inf))
    tail = lower >= RANGE
    crosses = upper > RANGE
    unit = SCALE//RANGE
    lo_u = np.floor(np.minimum(lower, RANGE)*unit).astype(np.int64)
    hi_u = np.ceil(np.minimum(upper, RANGE)*unit).astype(np.int64)
    low = high = term_low = term_high = np.full(logits.size, SCALE, dtype=np.int64)
    for k in range(1, TERMS+1):
        divisor = k*SCALE
        term_low = term_low*lo_u//divisor
        term_high = (term_high*hi_u + divisor-1)//divisor
        previous_high = high
        if k % 2:
            low, high = low-term_high, high-term_low
        else:
            low, high = low+term_low, high+term_high
    low, high = np.maximum(low, 0), np.minimum(previous_high, SCALE)
    for _ in range(5):
        low, high = low*low//SCALE, (high*high+SCALE-1)//SCALE
    low = np.where(hi_u == 0, SCALE, np.where(crosses | tail, 0, low))
    high = np.where(hi_u == 0, SCALE, np.where(tail, 1, high))
    return VectorCDF((0, *np.cumsum(low, dtype=np.int64).tolist()),
                     (0, *np.cumsum(high, dtype=np.int64).tolist()), "Q30", FAST_BITS)
