"""Rigorous 'graded ball' arithmetic for analytic functions of nv variables.

A GP (graded polynomial) represents the set of all analytic functions
     f = sum_d f_d + f_tail      (f_d homogeneous of degree d<=n, f_tail of degree >n)
with   ||f_d - p_d|| <= er[d]  (d<=n)   and   ||f_tail|| <= er[n+1],
where ||.|| is the l1 norm of the Taylor coefficients (= norm on the unit polydisc of the
scaled variables, a Banach algebra norm) and p is a polynomial with double-double coefficients.
nu[d] is an upper bound for ||p_d||.

Rounding model: IEEE-754 double, round to nearest, u = 2^-53.
 * all bound computations are sums/products of non-negative doubles with fewer than 2^13
   operations each, and are multiplied by UP = 1+2^-39 to dominate their rounding;
 * a double-double accumulation of N products has error <= (N+4)^2 u^2 * sum|a||b|
   (proof in the paper, Lemma 'dd');  TINY covers underflow.
 * coefficients of degree > D0 are accumulated in plain double: error <= 2(N+8) u sum|a||b|.
"""
import numpy as np
from numba import njit, prange
from polyalg import Alg, muladd
from tkernel import pair_lists
from ddkernel import conv_dd, two_sum, renorm

U = 2.0 ** -53
UP = 1.0 + 2.0 ** -39
TINY = 1e-280
NT = 8


def up(x):
    return x * UP + TINY


@njit(cache=True)
def degnorm(h, l, deg, n):
    out = np.zeros(n + 1)
    for i in range(len(h)):
        out[deg[i]] += abs(h[i]) + abs(l[i])
    return out


@njit(cache=True, parallel=True)
def conv_multi(H, L, va, ka, vb, kb, wt, tg, ntg, nt, D0, off, pdeg, key, look, cnt, n):
    size = H.shape[2]
    m = len(va)
    Th = np.zeros((nt, ntg, size)); Tl = np.zeros((nt, ntg, size))
    for w in prange(nt):
        for r in range(w, m, nt):
            conv_dd(Th[w, tg[r]], Tl[w, tg[r]], H[va[r], ka[r]] * wt[r], L[va[r], ka[r]] * wt[r],
                    H[vb[r], kb[r]], L[vb[r], kb[r]], D0, off, pdeg, key, look, cnt, n)
    ch = np.zeros((ntg, size)); cl = np.zeros((ntg, size))
    for g in prange(ntg):
        for w in range(nt):
            for i in range(size):
                s, t = two_sum(ch[g, i], Th[w, g, i])
                ch[g, i] = s
                cl[g, i] += t + Tl[w, g, i]
        renorm(ch[g], cl[g])
    return ch, cl


@njit(cache=True)
def conv_bounds(NU, ER, va, ka, vb, kb, wt, tg, ntg, n):
    """S[g,d] = sum nu*nu ; E[g,d] error propagation, E[g,n+1] tail"""
    S = np.zeros((ntg, n + 1)); E = np.zeros((ntg, n + 2)); cntg = np.zeros(ntg)
    for r in range(len(va)):
        g = tg[r]; a = NU[va[r], ka[r]]; b = NU[vb[r], kb[r]]; ea = ER[va[r], ka[r]]; eb = ER[vb[r], kb[r]]
        w = abs(wt[r]); cntg[g] += 1
        ta = 0.0; tb = 0.0
        for i in range(n + 1):
            ta += a[i] + ea[i]; tb += b[i] + eb[i]
            for j in range(n + 1):
                if i + j <= n:
                    S[g, i + j] += w * a[i] * b[j]
                    E[g, i + j] += w * (a[i] * eb[j] + ea[i] * b[j] + ea[i] * eb[j])
                else:
                    E[g, n + 1] += w * (a[i] + ea[i]) * (b[j] + eb[j])
        E[g, n + 1] += w * (ta * eb[n + 1] + ea[n + 1] * tb + ea[n + 1] * eb[n + 1])
    return S, E, cntg


class RAlg(Alg):
    def __init__(self, nv, n, D0=12):
        super().__init__(nv, n)
        self.D0 = min(D0, n)
        mp = np.prod(self.exps + 1, axis=1)
        self.maxpairs = np.array([mp[self.deg == d].max() for d in range(n + 1)], dtype=float)
        self.T0 = self.T; self.T = pair_lists(self)

    def mul(self, a, b):
        c = np.zeros(self.size, dtype=np.result_type(a, b)); muladd(c, a, b, self.T0)
        return c

    def products(self, H, L, NU, ER, terms, ntg):
        """terms: list of (va,ka,vb,kb,weight,target); weights are +-1,+-2 (exact)."""
        t = np.array([x[:4] + (x[5],) for x in terms], dtype=np.int64).reshape(-1, 5)
        wt = np.array([x[4] for x in terms], dtype=float)
        ch, cl = conv_multi(H, L, t[:, 0], t[:, 1], t[:, 2], t[:, 3], wt, t[:, 4], ntg, NT, self.D0, *self.T)
        S, E, c = conv_bounds(NU, ER, t[:, 0], t[:, 1], t[:, 2], t[:, 3], wt, t[:, 4], ntg, self.n)
        N = c[:, None] * self.maxpairs[None, :] + 2 * NT + 4
        d = np.arange(self.n + 1)[None, :]
        E[:, :-1] += np.where(d <= self.D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U) * S
        nu = np.array([degnorm(ch[g], cl[g], self.deg, self.n) for g in range(ntg)])
        return ch, cl, up(nu), up(E)


class GP:
    __slots__ = ('alg', 'h', 'l', 'nu', 'er')

    def __init__(self, alg, h=None, l=None, er=None, nu=None):
        self.alg = alg
        self.h = np.zeros(alg.size) if h is None else h
        self.l = np.zeros(alg.size) if l is None else l
        self.er = np.zeros(alg.n + 2) if er is None else er
        self.nu = up(degnorm(self.h, self.l, alg.deg, alg.n)) if nu is None else nu

    @staticmethod
    def const(alg, hi, lo=0.0, err=0.0):
        g = GP(alg)
        g.h[0] = hi; g.l[0] = lo
        g.nu = up(degnorm(g.h, g.l, alg.deg, alg.n)); g.er[0] = err
        return g

    def copy(self):
        return GP(self.alg, self.h.copy(), self.l.copy(), self.er.copy(), self.nu.copy())

    def bar(self):
        """vector of bounds of ||f_d||, last entry = tail"""
        b = self.er.copy(); b[:-1] += self.nu
        return b * UP

    def norm(self):
        return float(up(self.bar().sum()))

    def __add__(self, o):
        return lincomb([(1, self), (1, o)])

    def __sub__(self, o):
        return lincomb([(1, self), (-1, o)])

    def __neg__(self):
        return GP(self.alg, -self.h, -self.l, self.er.copy(), self.nu.copy())

    def __mul__(self, o):
        return dot([(1, self, o)])

    def scale(self, ch, cl=0.0, rel=0.0):
        """multiply by the real number c = (ch+cl)(1+d), |d|<=rel"""
        h, l = _scale(self.h, self.l, float(ch), float(cl))
        a = abs(ch) + abs(cl)
        er = self.er * a * (1 + rel) * UP
        er[:-1] += (16 * U * U + rel) * a * self.nu
        return GP(self.alg, h, l, up(er))


@njit(cache=True)
def _scale(h, l, ch, cl):
    from_h = np.zeros(len(h)); from_l = np.zeros(len(h))
    # Dekker/Veltkamp-free product with fma via conv kernel semantics
    for i in range(len(h)):
        p, e = _tp(h[i], ch)
        e += h[i] * cl + l[i] * ch
        s = p + e
        from_h[i] = s; from_l[i] = e - (s - p)
    return from_h, from_l


from ddkernel import fma


@njit(cache=True, inline='always')
def _tp(a, b):
    p = a * b
    return p, fma(a, b, -p)


@njit(cache=True)
def _lin(hs, ls, ws):
    n = hs.shape[1]
    ch = np.zeros(n); cl = np.zeros(n)
    for r in range(len(ws)):
        for i in range(n):
            s, t = two_sum(ch[i], ws[r] * hs[r, i])
            ch[i] = s; cl[i] += t + ws[r] * ls[r, i]
    renorm(ch, cl)
    return ch, cl


def lincomb(terms):
    """sum w_i g_i with weights w_i that are small integers times powers of two (exact products)"""
    alg = terms[0][1].alg
    ws = np.array([float(w) for w, _ in terms])
    assert all(w in (1, -1, 2, -2, .5, -.5, 4, -4) for w in ws)
    ch, cl = _lin(np.array([g.h for _, g in terms]), np.array([g.l for _, g in terms]), ws)
    er = np.zeros(alg.n + 2); s = np.zeros(alg.n + 1)
    for w, (_, g) in zip(ws, terms):
        er += abs(w) * g.er; s += abs(w) * g.nu
    er[:-1] += (len(ws) + 8) ** 2 * U * U * s
    return GP(alg, ch, cl, up(er))


def dot(terms):
    """sum w_i a_i b_i"""
    alg = terms[0][1].alg
    gs = []; t = []
    for w, a, b in terms:
        gs += [a, b]
        t.append((len(gs) - 2, 0, len(gs) - 1, 0, w, 0))
    H = np.array([g.h for g in gs])[:, None, :]; L = np.array([g.l for g in gs])[:, None, :]
    NU = np.array([g.nu for g in gs])[:, None, :]; ER = np.array([g.er for g in gs])[:, None, :]
    ch, cl, nu, E = alg.products(H, L, NU, ER, t, 1)
    return GP(alg, ch[0], cl[0], E[0], nu[0])


def gconv(a, b):
    """product of graded bound vectors (last entry = tail)"""
    n = len(a) - 2
    c = np.zeros(n + 2)
    for i in range(n + 2):
        for j in range(n + 2):
            c[min(i + j, n + 1) if i <= n and j <= n else n + 1] += a[i] * b[j]
    return up(c)


def neumann(g):
    """graded bound for  sum_{j>=1} eta^j  when eta has graded bound g, total < 1/2"""
    tot = up(g.sum()); assert tot < 0.5, tot
    s = g.copy(); p = g.copy()
    for _ in range(3):
        p = gconv(p, g); s = up(s + p)
    return up(s + up(p.sum()) * tot / (1 - tot) * 2)


def _approx_inv(alg, a, steps=None):
    """approximate inverse in dd by Newton; a: GP; returns GP with zero error field"""
    x = GP.const(alg, 1.0 / a.h[0])
    a0 = GP(alg, a.h, a.l)
    k = int(np.ceil(np.log2(alg.n + 1))) + 3
    two = GP.const(alg, 2.0)
    for _ in range(k):
        x = x * (two - a0 * x)
        x = GP(alg, x.h, x.l)
    return x


def inverse(a):
    alg = a.alg
    v = _approx_inv(alg, a)
    eta = GP.const(alg, 1.0) - a * v
    d = gconv(v.bar(), neumann(eta.bar()))
    return GP(alg, v.h, v.l, up(v.er + d))


def sqrt_pos(q):
    """positive square root of q (q(0)>0)"""
    alg = q.alg
    q0 = GP(alg, q.h, q.l)
    x = GP.const(alg, q.h[0] ** -0.5)
    three = GP.const(alg, 3.0)
    for _ in range(int(np.ceil(np.log2(alg.n + 1))) + 3):
        x = x * (three - q0 * (x * x))
        x = GP(alg, x.h * .5, x.l * .5)
    eta = GP.const(alg, 1.0) - q * (x * x)
    # sqrt(q) = q x (1-eta)^(-1/2), Taylor coefficients of (1-s)^(-1/2) are in [0,1]
    s = q * x
    d = gconv(s.bar(), neumann(eta.bar()))
    return GP(alg, s.h, s.l, up(s.er + d))
