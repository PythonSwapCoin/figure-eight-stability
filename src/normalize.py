"""Rigorous finite Birkhoff normalisation of the exact map:  Psi^-1 o G o Psi = R o T_N o (Id + phi),
phi = O(degree n0), with enclosures of the twist Hamiltonian N (in turns) and graded bounds of phi."""
import math
import numpy as np
from mpmath import mp, mpf
from cgp import *


class S2:
    """series in (I1,I2) up to total degree p, mp complex coefficients with an error radius per coefficient"""

    def __init__(self, p):
        self.p = p
        self.c = {}; self.r = {}

    def add(self, o, a=1):
        t = S2(self.p); t.c = dict(self.c); t.r = dict(self.r)
        for k in o.c:
            t.c[k] = t.c.get(k, mpc(0)) + a * o.c[k]; t.r[k] = (t.r.get(k, 0.) + float(abs(a)) * o.r[k]) * UP
        return t

    def __mul__(self, o):
        t = S2(self.p)
        for i in self.c:
            for j in o.c:
                k = (i[0] + j[0], i[1] + j[1])
                if sum(k) <= self.p:
                    x, y, e, f = self.c[i], o.c[j], self.r[i], o.r[j]
                    t.c[k] = t.c.get(k, mpc(0)) + x * y
                    t.r[k] = (t.r.get(k, 0.) + (float(abs(x)) * f + e * float(abs(y)) + e * f) * (1 + 1e-12)) * UP
        return t


def normalize(alg, G, al, dal, n0, log=print, rec=None):
    """rec: optional list that receives the generating functions (radius unit, degree, exponents, coefficients), for check/nf_points.py"""
    lam = [mp.expjpi(2 * a) for a in al]
    kk = alg.kk; deg = alg.deg; n = alg.n
    lk = lambda i: mp.expjpi(2 * (int(kk[i, 0]) * al[0] + int(kk[i, 1]) * al[1]))
    e1 = 2 * math.pi * dal + 1e-31

    def clean(G, m):
        """impose what is exactly true: degree 0 vanishes, degree 1 is the rotation, degrees 2..m are pure twist"""
        out = []
        for j in range(2):
            g = CP(alg, G[j].c.copy(), G[j].er.copy()); er = g.er
            ab = np.hypot(g.c[0], g.c[2]) + abs(g.c[1]) + abs(g.c[3])
            assert ab[0] <= er[0] + 1e-28
            g.c[:, 0] = 0; er[0] = 0
            lin = [alg.unit[i] for i in range(4)]
            dl = float(sum(abs(g.get(i) - (lam[j] if i == lin[j] else 0)) for i in lin))
            assert dl <= er[1] * 1.01 + 1e-25, (dl, er[1])
            g.c[:, lin] = 0; g.put(lin[j], lam[j]); er[1] = e1
            res = (kk[:, 0] == (j == 0)) & (kk[:, 1] == (j == 1))
            for q in range(2, m + 1):
                w = (deg == q) & ~res
                assert ab[w].sum() <= er[q] * 1.01 + 1e-250, ('not normal', q, ab[w].sum(), er[q])
                g.c[:, w] = 0
                if q % 2 == 0:
                    er[q] = 0
            out.append(g)
        return out
    G = clean(G, 1); rho = 1.0; disp = []; sel_deg = [np.nonzero(deg == q)[0] for q in range(n + 1)]
    for m in range(2, n0):
        d = m + 1
        sel = np.nonzero(deg == d)[0]
        chi = zero(alg); mind = 9.
        er = [G[0].er[m], G[1].er[m]]
        for i in sel:
            a1, a2, b1, b2 = alg.exps[i]
            if a1 == b1 and a2 == b2:
                continue
            i2 = alg.swap[i]
            if max(b1, b2) < max(a1, a2) or (max(b1, b2) == max(a1, a2) and i > i2):
                continue
            j = 0 if b1 >= b2 else 1
            f = [a1, a2, b1, b2]; f[2 + j] -= 1; i3 = alg.index[tuple(int(q) for q in f)]
            dv = lam[j] - lk(i3); mind = min(mind, float(abs(dv)))
            u = -G[j].get(i3) / dv
            v = mpc(0, 1) * u / (2 * int(f[2 + j]) + 2); chi.put(i, v); chi.put(i2, mp.conj(v))
        nX = chi.nu()[d]; before = G
        if rec is not None: rec.append((rho, d, alg.exps[sel].copy(), chi.c[:, sel].copy()))
        eX = up((er[0] + er[1]) / (mind - 100 * e1) * 1.001 + (100 * e1 / mind + 1e-30) * nX)
        # dilate so that everything stays in the polydisc
        s0 = 1.0
        while 2 * d * (nX + eX) * (d - 2) * s0 ** (d - 2) > .3:
            s0 *= .95
        X = chi.dil(s0).times(1 / mpf(s0) ** 2); eX = up((eX + X.er[d]) * s0 ** (d - 2)); X.er[:] = 0; nX = X.nu()[d]
        G = [g.dil(s0).times(1 / mpf(s0)) for g in G]
        P, Q = flow(X, eX, d, 1), flow(X, eX, d, -1)
        bG = np.max([g.bar() for g in G], axis=0); bP = np.max([g.bar() for g in P], axis=0); q = np.arange(n + 2)
        s = 1.0
        while True:
            y = (bP * s ** q).sum()
            if (bG * y ** q).sum() <= 1 and y <= 1:
                break
            s -= 1 / 256
        Ps = [p.dil(s) for p in P]
        H = ccompose(Q, ccompose(G, Ps))
        G = clean([h.times(1 / mpf(s)) for h in H], m)
        # chi has no terms in the actions alone, so this step does not change the resonant terms of degree m (only the dilation does):
        # keep them, with their old error, if that is smaller
        for j in range(2):
            f = mpf(s0 * s) ** (m - 1) * (1 + mpf(2) ** -50); old = up(before[j].er[m] * float(f)); ix = [i for i in sel_deg[m] if kk[i, 0] == (j == 0) and kk[i, 1] == (j == 1)]
            v = [before[j].get(i) * (mpf(s0) * mpf(s)) ** (m - 1) for i in ix]; new = up(old + 1e-30 * float(sum(abs(x) for x in v)))
            if ix and new < G[j].er[m]:
                assert sum(abs(G[j].get(i) - x) for i, x in zip(ix, v)) <= G[j].er[m] * 1.01 + new, 'resonant terms changed'
                for i, x in zip(ix, v): G[j].put(i, x)
                G[j].er[m] = new
        rho *= s0 * s
        disp.append((rho, d, float(bP[2:].sum())))
        log('  degree %2d: min divisor %.2e  |chi|=%.2e +- %.1e  radius factor %.4f  tail %.1e  er_low %.1e' % (
            d, mind, nX, eX, rho, max(g.er[-1] for g in G), max(g.er[2:n0].max() for g in G)))
    # twist: log( Z_j/(lam_j z_j) ) = i theta_j(I)
    pmax = (n0 - 2) // 2; th = []
    for j in range(2):
        t = S2(pmax)
        for p1 in range(pmax + 1):
            for p2 in range(pmax + 1 - p1):
                if p1 + p2 == 0:
                    continue
                e = [p1, p2, p1, p2]; e[j] += 1; i = alg.index[tuple(e)]
                f = 2.0 ** (p1 + p2)
                t.c[p1, p2] = G[j].get(i) * mp.conj(lam[j]) * f; t.r[p1, p2] = up((G[j].er[2 * (p1 + p2) + 1] + e1 * float(abs(G[j].get(i)))) * f)
        pw = t; tot = t; sg = -1
        for k in range(2, pmax + 1):
            pw = pw * t; tot = tot.add(pw, mpf(sg) / k); sg = -sg
        q = S2(pmax); q = q.add(tot, mpc(0, -1))               # theta_j
        th.append(q)
    # N in turns, scaled actions I^=I/rho^2 :  d_j N^ = theta_j/(2 pi)
    Nc = np.zeros((pmax + 2, pmax + 2)); Nr = np.zeros((pmax + 2, pmax + 2)); Nm = {}
    for p1 in range(pmax + 2):
        for p2 in range(pmax + 2 - p1):
            if p1 + p2 < 2:
                continue
            c = []
            if p1:
                c.append((th[0].c[p1 - 1, p2] / (2 * mp.pi * p1), th[0].r[p1 - 1, p2] / (2 * math.pi * p1)))
            if p2:
                c.append((th[1].c[p1, p2 - 1] / (2 * mp.pi * p2), th[1].r[p1, p2 - 1] / (2 * math.pi * p2)))
            for x, r in c:
                assert abs(x.imag) <= r * 1.01 + 1e-40, ('twist not real', p1, p2, x, r)
            if len(c) == 2:
                assert abs(c[0][0].real - c[1][0].real) <= (c[0][1] + c[1][1]) * 1.01 + 1e-40, ('not a gradient', p1, p2, c)
            x, r = min(c, key=lambda v: v[1])
            Nm[p1, p2] = x.real; Nc[p1, p2] = float(x.real); Nr[p1, p2] = r * (1 + 1e-9)
    # phi = T_N^-1 R^-1 G - Id
    Ti = []
    for j in range(2):
        x = zero(alg)
        for p1 in range(pmax + 1):
            for p2 in range(pmax + 1 - p1):
                if p1 + p2:
                    k = (p1 + (j == 0), p2 + (j == 1)); mu = (p1 + 1) if j == 0 else (p2 + 1); f = 2.0 ** -(p1 + p2)
                    x.put(alg.index[(p1, p2, p1, p2)], mpc(0, -2) * mp.pi * Nm[k] * mu * f)
                    x.er[2 * (p1 + p2)] += up(2 * math.pi * Nr[k] * mu * f * 1.001 + 1e-30 * abs(Nc[k]) * mu)
        one = zero(alg); one.c[0][0] = 1; e = one; pw = one
        nx = x.norm(); assert nx < .5
        for k in range(1, 26):
            pw = (pw * x).times(mpf(1) / k); e = e + pw
        e.er[-1] += nx ** 26 * 1e-26 * 2
        Ti.append(var(alg, j) * e)
    Y = []
    for j in range(2):
        y = G[j].times(mp.conj(lam[j])); y.put(alg.unit[j], 1); y.er[1] = 0
        Y.append(y)
    s = 1.0; q = np.arange(n + 2); b = np.max([y.bar() for y in Y], axis=0)
    while (b * s ** q).sum() > 1:
        s -= 1 / 256
    F = ccompose(Ti, [y.dil(s) for y in Y])
    phi = np.zeros(n + 2)
    for j in range(2):
        g = CP(alg, F[j].c.copy()); g.put(alg.unit[j], g.get(alg.unit[j]) - mpf(s))
        nn = alg.dn(g.c)
        assert np.all(nn[:n0] <= F[j].er[:n0] * 1.01 + 1e-300), (nn[:n0], F[j].er[:n0])
        v = np.append(nn, 0) + F[j].er; v[:n0] = 0
        phi = np.maximum(phi, v / s)
    rho *= s
    f = np.array([[s ** (2 * (a + b) - 2) for b in range(pmax + 2)] for a in range(pmax + 2)])
    Nc = Nc * f; Nr = Nr * f * (1 + 1e-12)
    return dict(rho=rho, phi=up(phi), Nc=Nc, Nr=Nr, disp=disp, n0=n0, n=n)
