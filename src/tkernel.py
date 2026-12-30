"""Time-convolution kernels:  c_k = sum_{i<=k} a_i b_{k-i}  for polynomial-valued time series.

Storage: a[monomial, i] forward in time, b[monomial, K-j] reversed, so every pair of monomials costs one dot
product over the time index (vectorised).  Target degrees <= D0: compensated (Dot2) sums, above: plain double.
Rounding (used by Series.tprod): with L = number of two_sum operations met by one target coefficient,
  dd part   error <= (L+4)^2 u^2 sum|a||b| ;   plain part  error <= 2(N+8) u sum|a||b|  (any summation order).
"""
import numpy as np
from numba import njit
from ddkernel import fma, two_sum


def pair_lists(alg):
    """for every p: the q with deg p+deg q<=D0 (dd list) and those with D0<deg<=n (plain list), and the targets"""
    if hasattr(alg, 'pairs'):
        return alg.pairs
    n, D0, E, deg = alg.n, alg.D0, alg.exps, alg.deg
    base = n + 1; w = np.array([base ** i for i in range(alg.nv)], dtype=np.int64); key = E @ w
    look = np.full(base ** alg.nv, -1, dtype=np.int32); look[key] = np.arange(alg.size)
    out = []
    for lo, hi in ((-1, D0), (D0, n)):
        ptr = np.zeros(alg.size + 1, dtype=np.int64); Q = []; T = []
        for p in range(alg.size):
            s = deg + deg[p]; q = np.nonzero((s > lo) & (s <= hi))[0]
            Q.append(q); T.append(look[key[p] + key[q]]); ptr[p + 1] = ptr[p] + len(q)
        out += [ptr, np.concatenate(Q).astype(np.int32), np.concatenate(T).astype(np.int32)]
    alg.pairs = tuple(out)
    return alg.pairs


@njit(cache=True, fastmath={'reassoc', 'contract'})
def plain_part(out, a, b, ptr, qi, ti, k, K, w):
    o = K - k; m = k + 1
    for p in range(a.shape[0]):
        r0 = ptr[p]; r1 = ptr[p + 1]
        if r0 == r1:
            continue
        nz = 0.0
        for i in range(m):
            nz += abs(a[p, i])
        if nz == 0.0:
            continue
        r = r0
        while r + 3 < r1:                                    # four partners at a time
            q0 = qi[r]; q1 = qi[r + 1]; q2 = qi[r + 2]; q3 = qi[r + 3]
            s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
            for i in range(m):
                x = a[p, i]
                s0 += x * b[q0, o + i]; s1 += x * b[q1, o + i]; s2 += x * b[q2, o + i]; s3 += x * b[q3, o + i]
            out[ti[r]] += w * s0; out[ti[r + 1]] += w * s1; out[ti[r + 2]] += w * s2; out[ti[r + 3]] += w * s3
            r += 4
        while r < r1:
            q0 = qi[r]; s0 = 0.0
            for i in range(m):
                s0 += a[p, i] * b[q0, o + i]
            out[ti[r]] += w * s0
            r += 1


@njit(cache=True)
def dd_part(oh, ol, ah, al, bh, bl, ptr, qi, ti, k, K, w):
    o = K - k; m = k + 1
    for p in range(ah.shape[0]):
        r0 = ptr[p]; r1 = ptr[p + 1]
        if r0 == r1:
            continue
        nz = 0.0
        for i in range(m):
            nz += abs(ah[p, i])
        if nz == 0.0:
            continue
        for r in range(r0, r1):
            q = qi[r]; s = 0.0; c = 0.0
            for i in range(m):
                x = ah[p, i]; y = bh[q, o + i]
                pr = x * y
                e = fma(x, y, -pr) + (x * bl[q, o + i] + al[p, i] * y)
                s2, t = two_sum(s, pr)
                s = s2; c += t + e
            t = ti[r]
            s2, e = two_sum(oh[t], w * s)
            oh[t] = s2; ol[t] += e + w * c
