"""Double-double truncated-polynomial kernels (numba).

Every dd number is an unevaluated sum hi+lo.  Products are accumulated in the
Ogita-Rump-Oishi 'Dot2' manner: TwoProd + TwoSum, with all error terms collected in lo.
The rigorous error bound used by the callers is stated in rigor.py.
"""
import numpy as np
from numba import njit, prange, types
from numba.extending import intrinsic


@intrinsic
def fma(typingctx, a, b, c):
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        return builder.fma(*args)

    return sig, codegen


@njit(cache=True, inline='always')
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@njit(cache=True)
def conv_dd(ch, cl, ah, al, bh, bl, D0, p0, q0, t0, p1, q1, t1):
    """c += a*b truncated at total degree n.  Pairs of monomials come from tkernel.pair_lists:
    list 0 (target degree <= D0) is accumulated in double-double, list 1 (D0 < degree <= n) in plain double
    (those coefficients are tiny in the scaled variables)."""
    for p in range(len(ah)):
        xh = ah[p]; xl = al[p]
        if xh == 0.0 and xl == 0.0:
            continue
        for r in range(p0[p], p0[p + 1]):
            q = q0[r]; t = t0[r]; y = bh[q]
            pr = xh * y
            e = fma(xh, y, -pr) + (xh * bl[q] + xl * y)
            s, d = two_sum(ch[t], pr)
            ch[t] = s; cl[t] += d + e
        for r in range(p1[p], p1[p + 1]):
            ch[t1[r]] += xh * bh[q1[r]]


@njit(cache=True)
def renorm(ch, cl):
    for i in range(len(ch)):
        s = ch[i] + cl[i]
        cl[i] = cl[i] - (s - ch[i]) if abs(ch[i]) >= abs(cl[i]) else ch[i] - (s - cl[i])
        ch[i] = s


