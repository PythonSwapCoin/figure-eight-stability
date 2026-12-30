"""Rigorous bound of |J(G(u))-J(u)| on  |z1|<=R1, |z2|<=R2, |e|<=s  for the explicit polynomials J found by j3.integrals.

G = p + delta : p has exactly the stored double coefficients, delta is covered by the graded error bounds.
J(G)-J = [J(p)-J]_{degree<=n}  (computed, sup norm bounded block by block)  + rounding errors of this computation
         + [J(p)]_{degree>n}   (majorant in the complex basis)  + J(p+delta)-J(p)  (mean value theorem)."""
import os, sys, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from numba import njit
from j3 import *
from rigor import U
SL = 1 + 1e-9


@njit(cache=True)
def _cv(a, b):
    m = len(a); c = np.zeros(m)
    for i in range(m):
        if a[i] == 0.: continue
        for j in range(m - i): c[i + j] += a[i] * b[j]
    return c


@njit(cache=True)
def _horner(J5, S, D):
    """sum J5[m1,m2,l1,l2,l3] S0^m1 S1^m2 S2^l1 S3^l2 S4^l3 as polynomial in t up to degree D"""
    K = J5.shape[0] - 1; r1 = np.zeros(D + 1)
    for m1 in range(K, -1, -1):
        r2 = np.zeros(D + 1)
        for m2 in range(K - m1, -1, -1):
            r3 = np.zeros(D + 1)
            for l1 in range(K - m1 - m2, -1, -1):
                r4 = np.zeros(D + 1)
                for l2 in range(K - m1 - m2 - l1, -1, -1):
                    r5 = np.zeros(D + 1)
                    for l3 in range(K - m1 - m2 - l1 - l2, -1, -1): r5 = _cv(r5, S[4]); r5[0] += J5[m1, m2, l1, l2, l3]
                    r4 = _cv(r4, S[3]) + r5
                r3 = _cv(r3, S[2]) + r4
            r2 = _cv(r2, S[1]) + r3
        r1 = _cv(r1, S[0]) + r2
    return r1


def table(bs, D, w=None):
    """sums of the entries of a dense array (spin monomial, planar monomial) by (m1,m2,spin degree)"""
    a = bs.alg; n = a.n; R = np.zeros((n + 1, len(a.Z))); D = D if w is None else D * w[:, None]; np.add.at(R, a.dl, D); c = (a.Z[:, 0] + a.Z[:, 2]) * (n + 1) + a.Z[:, 1] + a.Z[:, 3]
    return np.array([np.bincount(c, weights=R[i], minlength=(n + 1) ** 2) for i in range(n + 1)]).reshape(n + 1, n + 1, n + 1).transpose(1, 2, 0)


def embed(alg, alg2, f):
    """the same polynomial in the algebra with a larger degree"""
    ix = {tuple(e): i for i, e in enumerate(alg2.L.tolist())}; g = np.zeros(f.shape[:-1] + (alg2.size,))
    for i, e in enumerate(alg.L.tolist()): m = alg.off[i + 1] - alg.off[i]; o = alg2.off[ix[tuple(e)]]; g[..., o:o + m] = f[..., alg.off[i]:alg.off[i + 1]]
    return g


def main_tables(alg, Gh, J, k, n2):
    """tables (m1,m2,spin degree) of sup norms of [J_{<=k} o p - J_{<=k}]_{degree<=n2}, p = stored polynomial without its constant term"""
    alg2 = TAlg(n2, 4) if n2 > alg.n else alg; alg2.mu = None; J2 = embed(alg, alg2, np.where(alg.deg <= k, J, 0.)); T = Comp(alg2, embed(alg, alg2, Gh))(J2, 2, k); bs = Basis(alg2, light=True); nm = Norms(bs); out = []
    for q in range(2):
        d = T[q] - J2[q][:alg2.N0]; f = np.zeros(alg2.size); f[:alg2.N0] = np.abs(d); out.append(nm.tables(d)[1] * SL + 1e-12 * table(bs, bs.dense(f)))              # second term: rounding in the change of basis
    return np.array(out), alg2.maxpairs


class Drift:
    def __init__(self, alg, bs, nm, Gh, Gl, er, J, k, sc, scl, main, maxpairs):
        """J: (2,size) array of doubles, even class; the terms of degree >k are dropped; main, maxpairs from main_tables (degree n2 >= n)"""
        self.alg, self.k, self.n, self.sc, self.scl = alg, k, alg.n, sc, scl; n = alg.n; self.n2 = main.shape[1] - 1; self.J = J = np.where(alg.deg <= k, J, 0.); N0 = alg.N0; self.main = main; self.maxpairs = maxpairs
        self.er = er.copy()
        for v in range(7): self.er[v, :n + 1] += np.bincount(alg.deg, weights=np.abs(Gl[v]), minlength=n + 1); self.er[v, 0] += abs(Gh[v][0])
        self.er *= SL; m1 = alg.Z[:, 0] + alg.Z[:, 2]; m2 = alg.Z[:, 1] + alg.Z[:, 3]; self.J5 = []; self.J5r = []; self.H = []
        s = bs.mask & (bs.deg <= k); I, Zi = np.nonzero(s); key = (m1[Zi], m2[Zi], alg.L[I, 0], alg.L[I, 1], alg.L[I, 2])
        for q in range(2):
            j = J[q].copy(); assert np.all(j[N0:] == 0); X = np.zeros((k + 1,) * 5); Y = np.zeros((k + 1,) * 5); np.add.at(X, key, np.abs(bs.r2c(j))[s]); np.add.at(Y, key, np.abs(bs.dense(j))[s]); self.J5.append(X * SL + 1e-12 * Y); self.J5r.append(Y * SL)
            h = J[q].copy()
            for v in (3 + q, 5 + q): e = [0] * 7; e[v] = 2; h[alg.index(e)] -= 1.
            self.H.append(nm.tables(h[:N0])[1] * SL + 1e-12 * table(bs, np.abs(bs.dense(h))))
        # graded norms of the components of G by (m1,m2,spin degree): complex basis (z1,z2,e1,e2,e3) and real basis (max of x,y)
        real = [[3, 5], [4, 6], [0], [1], [2]]; self.gc = []; self.gr = []
        for rr in real:
            c = bs.r2c(Gh[rr[0]]) + (1j * bs.r2c(Gh[rr[1]]) if len(rr) > 1 else 0); t = table(bs, np.abs(c)); del c; u = np.array([table(bs, np.abs(bs.dense(Gh[v]))) for v in rr]); self.gc.append(t * SL + 1e-12 * u.sum(axis=0)); self.gr.append(u.max(axis=0) * SL)
        a = np.arange(n + 1); self.dg = a[:, None, None] + a[None, :, None] + a[None, None, :]; self.cnt = np.array([math.comb(d + 7, 7) for d in range(self.n2 + 1)], float)

    def series(self, tab, r, D):
        p = np.arange(self.n + 1); val = np.einsum('abc,a,b,c->abc', tab, r[0] ** p, r[1] ** p, r[2] ** p); out = np.zeros(D + 1); np.add.at(out, np.minimum(self.dg, D), val); out[D] = 0.; m = min(self.n, D - 1); return out[:D + 1] * SL if m == self.n else None

    def value(self, tab, r): p = np.arange(len(tab)); return float(np.einsum('abc,a,b,c->', tab, r[0] ** p, r[1] ** p, r[2] ** p)) * SL

    def eval(self, R1, R2, s, parts=False):
        n, k = self.n, self.k; r = np.array([R1 / self.sc, R2 / self.sc, s / self.scl]); D = 72; rm = r.max(); out = []; dg = self.dg; assert rm < 1
        gc = np.array([self.series(t, r, D) for t in self.gc]); gr = np.array([self.series(t, r, D) for t in self.gr]); t0 = 1.6; tp = t0 ** np.arange(D + 1.); del_ = [float((self.er[v] * rm ** np.arange(n + 2)).sum()) * SL for v in range(7)]
        for q in range(2):
            main = self.value(self.main[q], r); a = _horner(self.J5[q], gc, D); big = _horner(self.J5[q], np.array([[(g * tp).sum() * SL] for g in gc]), 0)[0]; tail = (a[self.n2 + 1:].sum() + big * t0 ** -(D + 1.)) * SL
            b = _horner(self.J5r[q], gr, D)[:self.n2 + 1]; rnd = float((b * (k * (self.maxpairs + 3) + self.cnt + 60)).sum()) * U * 1.01
            # derivatives of J on the box  |x_j|,|y_j| <= r_j(1+eta), |e_i| <= r_s(1+eta)
            eta = 1.02; ge = 0.; X = self.J5r[q]; i = np.arange(k + 1.); w = [(r[0] * eta) ** i, (r[1] * eta) ** i, (r[2] * eta) ** i, (r[2] * eta) ** i, (r[2] * eta) ** i]; f = np.einsum('abcde,a,b,c,d,e->abcde', X, *w)
            # image of the domain: |G_v| <= gr_v(1)
            grow = max(float(gr[c].sum() + max(del_[v] for v in vv)) / (r[min(c, 2)] * eta) for c, vv in enumerate(([3, 5], [4, 6], [0], [1], [2])))
            f = f * max(1., grow) ** (i[:, None, None, None, None] + i[None, :, None, None, None] + i[None, None, :, None, None] + i[None, None, None, :, None] + i[None, None, None, None, :])
            for c, vv in enumerate(([3, 5], [4, 6], [0], [1], [2])):
                sh = [1] * 5; sh[c] = k + 1; dv = float((f * i.reshape(sh)).sum()) / (r[min(c, 2)] * eta); ge += dv * sum(del_[v] for v in vv)
            tot = (main + tail + rnd + ge * SL) * SL; out.append((tot, main, tail, rnd, ge) if parts else tot)
        return out

    def rest(self, R1, R2, s):
        """bounds of |J_q - |z_q|^2| (scaled units)"""
        r = np.array([R1 / self.sc, R2 / self.sc, s / self.scl]); return [self.value(h, r) for h in self.H]

    def growth(self, R1, R2, s):
        """factors g with |z_q(G(u))| <= g_q R_q (q=1,2) and |e_i(G(u))| <= g_{2+i} s (i=1,2,3) on the domain"""
        r = np.array([R1 / self.sc, R2 / self.sc, s / self.scl]); rm = r.max(); assert rm < 1; e = [float((self.er[v] * rm ** np.arange(self.n + 2)).sum()) for v in range(7)]
        return [(self.value(self.gc[q], r) + e[3 + q] + e[5 + q]) / r[q] * SL for q in range(2)] + [(self.value(self.gc[2 + i], r) + e[i]) / r[2] * SL for i in range(3)]

    def laps(self, r1, r2, s, grid1, grid2):
        """N laps for which |z1|<=R1,|z2|<=R2 at every crossing is certain, if |z1|<=r1,|z2|<=r2 at the start and |lambda|<=s always.  While
        the orbit is in the domain, J_q changes by at most eval()_q per step; so |z_q|^2 <= r_q^2 + rest_q(start) + rest_q(now) + 6 N eval_q"""
        best = (0,); h0 = self.rest(r1, r2, s)
        for a in grid1:
            for b in grid2:
                R1, R2 = r1 * a, r2 * b; g = self.growth(R1, R2, s); h1 = self.rest(R1 * g[0], R2 * g[1], s); gap = [((R / self.sc) ** 2 - (r / self.sc) ** 2) / SL - x - y for R, r, x, y in ((R1, r1, h0[0], h1[0]), (R2, r2, h0[1], h1[1]))]
                if min(gap) <= 0: continue
                e = self.eval(R1, R2, s); N = min(gap[0] / e[0], gap[1] / e[1]) / 6 / SL
                if N > best[0]: best = (N, R1, R2, gap[0], gap[1], e)
        return best


def load(name):
    f = np.load(os.path.join(HERE, '..', 'results', name)); n = int(f['n']); return TAlg(n, min(4, n)), f['h'], f['l'], f['er'], float(f['sc']), float(f['scl'])


def spin_ratio(R1, R2, s, n=5):
    """kappa with | |L| - |lambda| | <= kappa |lambda| on the domain; |L| is conserved exactly.  L_3=lambda_3 and (L_1,L_2) - V(lambda_1,lambda_2) is
    a series all terms of which contain lambda_1 or lambda_2; on |lambda_1|,|lambda_2| <= s its norm is divided by s"""
    from map3 import frame
    from flow3 import start, GP, lincomb
    from mpmath import mpf
    R = max(R1, R2); fr = frame(R, s); alg = TAlg(n, n); S, L = start(alg, fr); out = []
    for i in range(2):
        g = L[i]
        for j in range(2):
            t = GP(alg); v = -fr.V[i, j] * mpf(s); k = alg.unit(j); t.h[k], t.l[k] = fr.sp(v); g = g + GP(alg, t.h, t.l)
        assert np.all(np.abs(g.h[(alg.exps[:, 0] + alg.exps[:, 1]) == 0]) == 0); out.append(g.norm())
    return math.hypot(*out) / s * (1 + 1e-9) * math.sqrt(2) + 1e-15                   # |term| <= |coefficient| (|e1|+|e2|) <= |coefficient| sqrt(2) |e_h|
