"""Truncated multivariate polynomial algebra (float64), nested storage.

A polynomial in nv variables of total degree <= n is stored as a flat array.
The first nv-1 exponents form a 'prefix'; for each prefix the exponents of the
last variable are contiguous.  Prefixes are sorted by total degree.
"""
import itertools
import numpy as np
from numba import njit


def _prefixes(nv, n):
    out = []

    def rec(pos, left, cur):
        if pos == nv - 1:
            out.append(tuple(cur))
            return
        for e in range(left + 1):
            cur.append(e)
            rec(pos + 1, left - e, cur)
            cur.pop()

    rec(0, n, [])
    out.sort(key=lambda p: (sum(p), p))
    return out


class Alg:
    def __init__(self, nv, n):
        self.nv, self.n = nv, n
        pre = _prefixes(nv, n)
        self.pre = np.array(pre, dtype=np.int64).reshape(len(pre), nv - 1)
        self.pdeg = self.pre.sum(axis=1)
        self.off = np.zeros(len(pre) + 1, dtype=np.int64)
        self.off[1:] = np.cumsum(n - self.pdeg + 1)
        self.size = int(self.off[-1])
        base = n + 1
        w = np.array([base ** i for i in range(nv - 1)], dtype=np.int64)
        self.key = self.pre @ w
        look = np.full(base ** (nv - 1), -1, dtype=np.int64)
        look[self.key] = np.arange(len(pre))
        self.look = look
        # number of prefixes with degree <= d
        self.cnt = np.array([int((self.pdeg <= d).sum()) for d in range(n + 1)], dtype=np.int64)
        self.exps = np.zeros((self.size, nv), dtype=np.int64)
        for i, p in enumerate(pre):
            o = self.off[i]
            L = n - self.pdeg[i] + 1
            self.exps[o:o + L, :nv - 1] = p
            self.exps[o:o + L, nv - 1] = np.arange(L)
        self.deg = self.exps.sum(axis=1)
        self.index = {tuple(e): i for i, e in enumerate(self.exps.tolist())}
        self.T = (self.off, self.pdeg, self.key, self.look, self.cnt, n)

    def zero(self, dtype=np.float64):
        return np.zeros(self.size, dtype=dtype)

    def const(self, c, dtype=np.float64):
        a = self.zero(dtype)
        a[0] = c
        return a

    def var(self, i, dtype=np.float64):
        a = self.zero(dtype)
        e = [0] * self.nv
        e[i] = 1
        a[self.index[tuple(e)]] = 1.0
        return a

    def mul(self, a, b):
        c = np.zeros(self.size, dtype=np.result_type(a, b))
        muladd(c, a, b, self.T)
        return c

    def inv(self, a):
        """1/a by Newton."""
        x = self.zero(a.dtype)
        x[0] = 1.0 / a[0]
        d = 1
        while d <= self.n:
            d *= 2
            r = -self.mul(a, x)
            r[0] += 2.0
            x = self.mul(x, r)
        return x

    def powr(self, a, s):
        """a**s for real s, by the Euler (radial) recurrence, degree by degree."""
        res = self.zero(a.dtype)
        res[0] = a[0] ** s
        powrec(res, a, s, self.deg, self.T)
        return res


@njit(cache=True)
def muladd(c, a, b, T):
    off, pdeg, key, look, cnt, n = T
    for p in range(len(pdeg)):
        dp = pdeg[p]
        op = off[p]
        kp = key[p]
        for q in range(cnt[n - dp]):
            L = n - dp - pdeg[q] + 1
            oq = off[q]
            ot = off[look[kp + key[q]]]
            for i in range(L):
                ai = a[op + i]
                if ai != 0:
                    for j in range(L - i):
                        c[ot + i + j] += ai * b[oq + j]


@njit(cache=True)
def powrec(res, a, s, deg, T):
    """res = a**s:  a * E(res) = s * res * E(a), E = Euler operator (degree weight)."""
    off, pdeg, key, look, cnt, n = T
    a0 = a[0]
    # process target degree by degree
    for d in range(1, n + 1):
        # accumulate sum_{i>=1} (s*di - (d-di)) a_i res_{d-di}
        for p in range(cnt[d]):
            dp = pdeg[p]
            op = off[p]
            kp = key[p]
            for i in range(d - dp + 1):
                di = dp + i
                if di == 0:
                    continue
                ai = a[op + i]
                if ai == 0:
                    continue
                w = (s * di - (d - di)) * ai / (a0 * d)
                for q in range(cnt[d - di]):
                    j = d - di - pdeg[q]
                    res[off[look[kp + key[q]]] + i + j] += w * res[off[q] + j]
