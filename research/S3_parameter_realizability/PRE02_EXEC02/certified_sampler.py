"""Certified inverse CDF for fixed artificial logits; model-agnostic, no generation."""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import hmac
import json
import math


def dyadic_interval(lo, hi, scale):
    left = (lo.numerator*scale)//lo.denominator
    right = -((-hi.numerator*scale)//hi.denominator)
    return Fraction(left,scale), Fraction(right,scale)


def exp_negative_bounds(x, bits):
    """Certified exp(-x) enclosure by alternating series and outward squaring."""
    if x < 0 or bits < 1:
        raise ValueError("Expected a nonnegative rational and positive precision")
    if x == 0:
        return Fraction(1),Fraction(1)
    s=max(0,x.numerator.bit_length()-x.denominator.bit_length()+1)
    u=x/(1<<s)
    target=Fraction(1,1<<(bits+4))
    term=partial=Fraction(1)
    n=0
    while True:
        n+=1
        term*=u/n
        before=partial
        partial=partial-term if n%2 else partial+term
        if term<=target:
            lo,hi=sorted((partial,before))
            break
    scale=1<<bits
    lo,hi=dyadic_interval(lo,hi,scale)
    for _ in range(s):
        lo,hi=dyadic_interval(lo*lo,hi*hi,scale)
    return max(Fraction(0),lo),min(Fraction(1),hi)


class CertifiedCDF:
    def __init__(self, logits):
        if not logits or not all(math.isfinite(x) for x in logits):
            raise ValueError("Expected a nonempty finite logit vector")
        weights=tuple(Fraction(x) for x in logits)
        m=max(weights)
        self.offsets=tuple(m-x for x in weights)
        identity=json.dumps([(x.numerator,x.denominator) for x in self.offsets],separators=(",",":"))
        self.identity=hashlib.sha256(identity.encode()).hexdigest()

    @lru_cache(maxsize=32)
    def bounds(self,bits):
        weights=[exp_negative_bounds(x,bits) for x in self.offsets]
        z_lower=sum((x for x,_ in weights),Fraction(0))
        z_upper=sum((x for _,x in weights),Fraction(0))
        if z_lower<1:
            raise ValueError("Shifted normalizer must include a unit mass")
        partial_lo=partial_hi=Fraction(0)
        lower=[Fraction(0)]
        upper=[Fraction(0)]
        for lo,hi in weights[:-1]:
            partial_lo+=lo
            partial_hi+=hi
            lower.append(partial_lo/z_upper)
            upper.append(min(Fraction(1),partial_hi/z_lower))
        lower.append(Fraction(1))
        upper.append(Fraction(1))
        return tuple(lower),tuple(upper)

    def certify(self, numerator, length, precision):
        if length<0 or not 0<=numerator<(1<<length):
            raise ValueError("Invalid dyadic interval")
        lower,upper=self.bounds(precision)
        left,right=Fraction(numerator,1<<length),Fraction(numerator+1,1<<length)
        candidate=bisect_right(upper,left)-1
        if candidate+1<len(lower) and right<=lower[candidate+1]:
            return candidate
        return None


class RandomBits:
    """Reproducible per-coordinate PRNG; independent unbiased bits are the idealization."""
    def __init__(self, master_seed, namespace, prefix, batch, index):
        if len(master_seed)<16 or not namespace or not prefix or batch not in ("A","B") or index<0:
            raise ValueError("Invalid stream coordinates")
        payload=json.dumps(["VPR_S3_REFERENCE_FP32_BITSTREAM_V1",namespace,prefix,batch,index],
                           ensure_ascii=True,separators=(",",":")).encode()
        self.key=hmac.digest(master_seed,payload,"sha256")
        self.identity=hmac.digest(self.key,b"checkpoint-v1","sha256").hex()

    @lru_cache(maxsize=128)
    def block(self, number):
        return hmac.digest(self.key,b"bits-v1:"+number.to_bytes(16,"big"),"sha256")

    def bit(self,index):
        if index<0:
            raise ValueError("Negative stream cursor")
        block,offset=divmod(index,256)
        octet,bit=divmod(offset,8)
        return (self.block(block)[octet]>>(7-bit))&1


@dataclass(frozen=True)
class Checkpoint:
    distribution: str
    stream: str
    start_bit: int
    consumed: int=0
    numerator: int=0

    @property
    def cursor(self):
        return self.start_bit+self.consumed


def begin(cdf,stream,cursor=0):
    if cursor<0:
        raise ValueError("Negative stream cursor")
    return Checkpoint(cdf.identity,stream.identity,cursor)


def resume(cdf,stream,checkpoint,additional_bits=32):
    if (checkpoint.distribution!=cdf.identity or checkpoint.stream!=stream.identity or
            checkpoint.start_bit<0 or checkpoint.consumed<0 or additional_bits<0):
        raise ValueError("Checkpoint is incompatible")
    count,n=checkpoint.consumed,checkpoint.numerator
    if not 0<=n<1<<count:
        raise ValueError("Invalid checkpoint uniform prefix")
    from_stream=0
    for index in range(checkpoint.start_bit,checkpoint.cursor):
        from_stream=2*from_stream+stream.bit(index)
    if n!=from_stream:
        raise ValueError("Checkpoint uniform bits do not match the stream")
    stop=count+additional_bits
    while True:
        chosen=cdf.certify(n,count,max(40,2*count+16))
        state=Checkpoint(cdf.identity,stream.identity,checkpoint.start_bit,count,n)
        if chosen is not None or count==stop:
            return chosen,state
        n=2*n+stream.bit(state.cursor)
        count+=1
