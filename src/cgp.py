"""Graded balls for polynomials in the complex canonical variables (z1,z2,w1,w2) (w=conj z), double-double precision.

Same conventions as rigor.GP: value = polynomial c (degree<=n) + errors er[d] per degree + tail er[n+1], l1 norm,
scaled radius 1.  c has 4 rows (re_hi,re_lo,im_hi,im_lo).
Rounding: a complex dd accumulation of N products has error <= 8(N+8)^2 u^2 sum|a||b|.
Scaled Hamiltonians H^=H/rho^2 so that  {z_j,w_j}=-2i  also in scaled variables.
"""
import math
import numpy as np
from numba import njit, prange
from mpmath import mp, mpf, mpc
from ddkernel import conv_dd, renorm, fma, two_sum
from rigor import U, UP, up, gconv, RAlg
from apint import real_levels, basis_matrix, Blocks

mp.prec = 220


@njit(cache=True)
def _cmul(out, a, b, D0, off, pdeg, key, look, cnt, n):
    conv_dd(out[0], out[1], a[0], a[1], b[0], b[1], D0, off, pdeg, key, look, cnt, n)
    conv_dd(out[0], out[1], -a[2], -a[3], b[2], b[3], D0, off, pdeg, key, look, cnt, n)
    conv_dd(out[2], out[3], a[0], a[1], b[2], b[3], D0, off, pdeg, key, look, cnt, n)
    conv_dd(out[2], out[3], a[2], a[3], b[0], b[1], D0, off, pdeg, key, look, cnt, n)
    renorm(out[0], out[1]); renorm(out[2], out[3])


@njit(cache=True, parallel=True)
def cmul_levels(P, G, par, var, D0, off, pdeg, key, look, cnt, n):
    m = len(par); out = np.zeros((m, 4, P.shape[2]))
    for i in prange(m):
        _cmul(out[i], P[par[i]], G[var[i]], D0, off, pdeg, key, look, cnt, n)
    return out


@njit(cache=True)
def _ax(sh, sl, x, y, ph, pl):
    for i in range(len(sh)):
        p = x * ph[i]
        e = fma(x, ph[i], -p) + (x * pl[i] + y * ph[i])
        s, t = two_sum(sh[i], p)
        sh[i] = s; sl[i] += t + e


@njit(cache=True)
def caccum(acc, C, P):
    """acc += sum_r C[:,r] * P[r]"""
    for r in range(P.shape[0]):
        a, b, c, d = C[0, r], C[1, r], C[2, r], C[3, r]
        if a == 0 and c == 0:
            continue
        _ax(acc[0], acc[1], a, b, P[r, 0], P[r, 1]); _ax(acc[0], acc[1], -c, -d, P[r, 2], P[r, 3])
        _ax(acc[2], acc[3], a, b, P[r, 2], P[r, 3]); _ax(acc[2], acc[3], c, d, P[r, 0], P[r, 1])


@njit(cache=True)
def cbounds(NP, EP, NG, EG, par, var, rnd, n):
    m = len(par); E = np.zeros((m, n + 2))
    for t in range(m):
        a = NP[par[t]]; ea = EP[par[t]]; b = NG[var[t]]; eb = EG[var[t]]
        ta = 0.; tb = 0.
        for i in range(n + 1):
            ta += a[i] + ea[i]; tb += b[i] + eb[i]
            for j in range(n + 1):
                if i + j <= n:
                    E[t, i + j] += rnd[i + j] * a[i] * b[j] + a[i] * eb[j] + ea[i] * b[j] + ea[i] * eb[j]
                else:
                    E[t, n + 1] += (a[i] + ea[i]) * (b[j] + eb[j])
        E[t, n + 1] += ta * eb[n + 1] + ea[n + 1] * tb + ea[n + 1] * eb[n + 1]
    return E


@njit(cache=True)
def _sc(h, l, ch, cl):
    """(h,l)*(ch,cl), arrays"""
    n = len(h); a = np.zeros(n); b = np.zeros(n)
    for i in range(n):
        p = h[i] * ch[i]; e = fma(h[i], ch[i], -p) + (h[i] * cl[i] + l[i] * ch[i])
        s = p + e; a[i] = s; b[i] = e - (s - p)
    return a, b


def mpsplit(x):
    hi = float(x); return hi, float(x - mpf(hi))


class CAlg(RAlg):
    def __init__(self, n):
        super().__init__(4, n, n)
        self.swap = np.array([self.index[(e[2], e[3], e[0], e[1])] for e in self.exps.tolist()])
        self.rnd = 8 * (2 * self.maxpairs + 8) ** 2 * U * U
        self.lv = {k: real_levels(self, k) for k in range(2, n + 1)}
        self.lev1 = [i for i in range(self.size) if self.deg[i] == 1]
        self.od = [int(np.argmax(self.exps[i])) for i in self.lev1]
        self.unit = [self.index[tuple(int(a == i) for a in range(4))] for i in range(4)]
        e = self.exps
        self.kk = np.stack([e[:, 0] - e[:, 2], e[:, 1] - e[:, 3]], axis=1)
        self.dt = []
        for v in range(4):
            src = np.nonzero(e[:, v] > 0)[0]; t = []
            for i in src:
                f = e[i].copy(); f[v] -= 1; t.append(self.index[tuple(f.tolist())])
            self.dt.append((src, np.array(t), e[src, v].astype(float)))

    def dn(self, c):
        a = np.hypot(c[0], c[2]) + np.abs(c[1]) + np.abs(c[3])
        return up(np.bincount(self.deg, weights=a, minlength=self.n + 1))


class CP:
    __slots__ = ('alg', 'c', 'er')

    def __init__(self, alg, c, er=None):
        self.alg, self.c = alg, c
        self.er = np.zeros(alg.n + 2) if er is None else er

    def nu(self):
        return self.alg.dn(self.c)

    def bar(self):
        b = self.er.copy(); b[:-1] += self.nu()
        return up(b)

    def norm(self):
        return float(up(self.bar().sum()))

    def conj(self):
        s = self.alg.swap
        return CP(self.alg, np.array([self.c[0][s], self.c[1][s], -self.c[2][s], -self.c[3][s]]), self.er.copy())

    def get(self, i):
        return mpc(mpf(float(self.c[0][i])) + mpf(float(self.c[1][i])), mpf(float(self.c[2][i])) + mpf(float(self.c[3][i])))

    def put(self, i, v):
        v = mpc(v)
        self.c[0][i], self.c[1][i] = mpsplit(v.real); self.c[2][i], self.c[3][i] = mpsplit(v.imag)

    def __add__(self, o):
        c = np.zeros_like(self.c)
        for r in (0, 2):
            s, t = _ts(self.c[r], o.c[r]); t = t + (self.c[r + 1] + o.c[r + 1])
            c[r] = s + t; c[r + 1] = t - (c[r] - s)
        return CP(self.alg, c, up(self.er + o.er + np.append(64 * U * U * (self.nu() + o.nu()), 0)))

    def neg(self):
        return CP(self.alg, -self.c, self.er.copy())

    def __sub__(self, o):
        return self + o.neg()

    def times(self, a):
        """multiply by the mp complex number a"""
        a = mpc(a); C = np.zeros((4, 1)); C[0, 0], C[1, 0] = mpsplit(a.real); C[2, 0], C[3, 0] = mpsplit(a.imag)
        acc = np.zeros_like(self.c); caccum(acc, C, self.c[None])
        renorm(acc[0], acc[1]); renorm(acc[2], acc[3])
        m = float(abs(a)) * (1 + 1e-12)
        return CP(self.alg, acc, up(self.er * m + np.append(64 * U * U * m * self.nu(), 0)))

    def __mul__(self, o):
        alg = self.alg; r = np.zeros((4, alg.size))
        _cmul(r, self.c, o.c, alg.D0, *alg.T)
        E = cbounds(self.nu()[None], self.er[None], o.nu()[None], o.er[None], np.zeros(1, int), np.zeros(1, int), alg.rnd, alg.n)[0]
        return CP(alg, r, up(E))

    def dil(self, s):
        """f(s x), 0<s<=1 (s an exact double)"""
        alg = self.alg; pw = [mpsplit(mpf(s) ** k) for k in range(alg.n + 1)]
        ph = np.array([p[0] for p in pw])[alg.deg]; pl = np.array([p[1] for p in pw])[alg.deg]
        a, b = _sc(self.c[0], self.c[1], ph, pl); c, d = _sc(self.c[2], self.c[3], ph, pl)
        q = np.array([float(mpf(s) ** k) for k in range(alg.n + 2)]) * (1 + 1e-13)
        return CP(alg, np.array([a, b, c, d]), up(self.er * q + np.append(64 * U * U * self.nu() * q[:-1], 0)))


def _ts(a, b):
    s = a + b; bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def zero(alg):
    return CP(alg, np.zeros((4, alg.size)))


def var(alg, j):
    f = zero(alg); f.c[0][alg.unit[j]] = 1
    return f


def from_real(alg, g):
    """Z_j = g_j + i g_{2+j}, variables x=(z+w)/2, y=(z-w)/(2i); g: real GPs in (x1,x2,y1,y2)"""
    bl = Blocks(g[0].alg); out = []
    for j in range(2):
        f = zero(alg); er = np.zeros(alg.n + 2)
        a, b = g[j], g[2 + j]
        for k in range(alg.n + 1):
            for m1 in range(k + 1):
                m2 = k - m1; tab = bl.tab[k, m1]
                re = np.array([[mpf(float(a.h[i])) + mpf(float(a.l[i])) for i in row] for row in tab], dtype=object)
                im = np.array([[mpf(float(b.h[i])) + mpf(float(b.l[i])) for i in row] for row in tab], dtype=object)
                A, B = basis_matrix(m1), basis_matrix(m2)
                r, s = A[0].T.dot(re) - A[1].T.dot(im), A[0].T.dot(im) + A[1].T.dot(re)
                r, s = r.dot(B[0]) - s.dot(B[1]), r.dot(B[1]) + s.dot(B[0])
                t = mpf(2) ** -k
                for p in range(m1 + 1):
                    for q in range(m2 + 1):
                        f.put(alg.index[(p, q, m1 - p, m2 - q)], mpc(r[p, q], s[p, q]) * t)
        er[:alg.n + 1] = a.er[:alg.n + 1] + b.er[:alg.n + 1] + 16 * U * U * (a.nu + b.nu)[:alg.n + 1]
        er[-1] = a.er[alg.n + 1:].sum() + b.er[alg.n + 1:].sum() + (a.nu + b.nu)[alg.n + 1:].sum()
        out.append(CP(alg, f.c, up(er)))
    return out


def embed(alg, G):
    """same functions in an algebra of higher degree: the old tail t bounds every new degree and the new tail"""
    out = []
    for g in G:
        o = g.alg; assert alg.n >= o.n
        ix = np.array([alg.index[tuple(e)] for e in o.exps.tolist()])
        c = np.zeros((4, alg.size)); c[:, ix] = g.c
        out.append(CP(alg, c, np.append(g.er, np.full(alg.n - o.n, g.er[-1]))))
    return out


def ccompose(fs, g2):
    """f o (Z1,Z2,conj Z1,conj Z2)"""
    alg = g2[0].alg; n = alg.n; g = [g2[0], g2[1], g2[0].conj(), g2[1].conj()]
    G = np.array([x.c for x in g]); NG = np.array([x.nu() for x in g]); EG = np.array([x.er for x in g])
    G1 = max(x.norm() for x in g2)
    assert G1 <= 1 + 1e-12, 'inner map leaves the polydisc %g' % G1
    g0 = max(x.bar()[0] for x in g2)
    P, NP, EP = G[alg.od], NG[alg.od], EG[alg.od]
    acc = [np.zeros((4, alg.size)) for _ in fs]; E = np.zeros((len(fs), n + 2))
    for q, f in enumerate(fs):
        acc[q][:, 0] = f.c[:, 0]; E[q, 0] = f.er[0]
    lev = alg.lev1
    for k in range(1, n + 1):
        if k > 1:
            lev, par, var_ = alg.lv[k]
            En = up(cbounds(NP, EP, NG, EG, par, var_, alg.rnd, n))
            P = cmul_levels(P, G, par, var_, alg.D0, *alg.T); EP = En
            NP = up(np.array([alg.dn(p) for p in P]))
        mx = np.append((NP + EP[:, :-1]).max(axis=0), EP[:, -1].max())
        for q, f in enumerate(fs):
            C = f.c[:, lev]; ab = np.hypot(C[0], C[2]) * (1 + 1e-12)
            caccum(acc[q], C, P)
            E[q] = up(E[q] + up(ab @ EP) + np.append(8 * (2 * len(lev) + 8) ** 2 * U * U * (ab @ NP), 0) + f.er[k] * mx)
    out = []
    for q, f in enumerate(fs):
        t = f.er[-1]
        E[q, :-1] += 4 * (n + 2) * g0 * t; E[q, -1] += t * G1 ** (n + 1) * (1 + 1e-12)
        renorm(acc[q][0], acc[q][1]); renorm(acc[q][2], acc[q][3])
        out.append(CP(alg, acc[q], up(E[q])))
    return out


def deriv(f, v):
    alg = f.alg; S, t, m = alg.dt[v]; r = np.zeros((4, alg.size)); z = np.zeros(len(S))
    for k in (0, 2):
        a, b = _sc(f.c[k][S], f.c[k + 1][S], m, z); r[k][t] = a; r[k + 1][t] = b
    return r


def bracket(f, X, i):
    """{f,X}/i = -2i/i sum (d_z f d_w X - d_w f d_z X)   (polynomial parts)"""
    alg = f.alg; r = np.zeros((4, alg.size))
    for j in range(2):
        _cmul(r, deriv(f, j), deriv(X, j + 2), alg.D0, *alg.T)
        _cmul(r, -deriv(f, j + 2), deriv(X, j), alg.D0, *alg.T)
    return CP(alg, r).times(mpc(0, mpf(-2) / i)).c


def flow(X, eX, d, sign=1):
    """components Z1,Z2 of the time-1 flow of the homogeneous Hamiltonian X (degree d), exact X within eX (l1 norm)"""
    alg = X.alg; n = alg.n; x = float(X.nu()[d]); xe = up(x + eX); out = []
    Xs = X if sign > 0 else X.neg()

    def M(i, y):                       # majorant of the i-th Lie term: prod_{l<i} (1+l(d-2)) (2 d y)^i / i!
        r = 1.0
        for l in range(i):
            r *= (1 + l * (d - 2)) * 2 * d * y / (l + 1)
        return r

    def dM(i):                         # M(i,xe)-M(i,x) <= i eX/xe M(i,xe)
        return i * eX / xe * M(i, xe) if xe > 0 else 0.0
    q = 2 * d * xe * (d - 2)
    assert q < .7, 'flow series does not converge: %g' % q
    for j in range(2):
        t = var(alg, j); tot = t; er = np.zeros(n + 2); i = 0
        while True:
            i += 1; dg = 1 + i * (d - 2)
            if dg > n:
                break
            t = CP(alg, bracket(t, Xs, i)); tot = tot + t
            er[dg] += dM(i) * (1 + 1e-9) + i * 1000 * alg.rnd[dg] * M(i, xe)
        er[-1] = M(i, xe) / (1 - q) * (1 + 1e-9)
        out.append(CP(alg, tot.c, up(er + tot.er)))
    return out
