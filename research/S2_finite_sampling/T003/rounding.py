"""Directed Decimal enclosures for selected certificates, separate from the float search."""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction


_NEAR = Context(prec=45, rounding=ROUND_HALF_EVEN)
_DOWN = Context(prec=45, rounding=ROUND_FLOOR)
_UP = Context(prec=45, rounding=ROUND_CEILING)


@dataclass(frozen=True)
class Interval:
    lo: Decimal
    hi: Decimal

    @classmethod
    def point(cls, value):
        if isinstance(value, Fraction):
            n, d = Decimal(value.numerator), Decimal(value.denominator)
            return cls(_DOWN.divide(n, d), _UP.divide(n, d))
        v = Decimal.from_float(value) if isinstance(value, float) else Decimal(value)
        return cls(v, v)

    def __add__(self, other):
        return Interval(_DOWN.add(self.lo, other.lo), _UP.add(self.hi, other.hi))

    def __sub__(self, other):
        return Interval(_DOWN.subtract(self.lo, other.hi), _UP.subtract(self.hi, other.lo))

    def __mul__(self, other):
        ends = [(a, b) for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(_DOWN.multiply(a, b) for a, b in ends),
                        max(_UP.multiply(a, b) for a, b in ends))

    def __truediv__(self, other):
        if other.lo <= 0:
            raise ValueError("Denominator interval must be positive.")
        return self * Interval(_DOWN.divide(Decimal(1), other.hi), _UP.divide(Decimal(1), other.lo))

    def exp(self):
        return Interval(_NEAR.next_minus(_NEAR.exp(self.lo)), _NEAR.next_plus(_NEAR.exp(self.hi)))

    def ln(self):
        if self.lo <= 0:
            raise ValueError("Logarithm interval must be positive.")
        return Interval(_NEAR.next_minus(_NEAR.ln(self.lo)), _NEAR.next_plus(_NEAR.ln(self.hi)))

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("Square-root interval must be nonnegative.")
        return Interval(max(Decimal(0), _NEAR.next_minus(_NEAR.sqrt(self.lo))),
                        _NEAR.next_plus(_NEAR.sqrt(self.hi)))

    def minimum(self, other):
        return Interval(min(self.lo, other.lo), min(self.hi, other.hi))
