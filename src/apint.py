"""Rigorous approximate first integrals of a symplectic map with an elliptic fixed point.

Input : GPs g_1..g_4 (scaled real canonical coordinates x1,x2,y1,y2, radius sc) enclosing the EXACT map in
        exact canonical coordinates (g(0)=0, Dg(0)=rotation by 2 pi alpha_j in the planes (x_j,y_j)).
Output: polynomials J^(1),J^(2) (J^(j)=|z_j|^2+...) enclosing the exact formal integrals up to degree nJ,
        and enclosures of the parts of J o g - J of degree > nJ.
"""
import math, time
from fractions import Fraction as Fr
import numpy as np
from numba import njit, prange
from mpmath import mp, mpf, mpc
from rigor import *
from ddkernel import conv_dd, fma, two_sum, renorm

mp.prec = 220


@njit(cache=True, parallel=True)
def level_mul(Ph, Pl, Gh, Gl, par, var, D0, off, pdeg, key, look, cnt, n):
    m = len(par); size = Ph.shape[1]
    Oh = np.zeros((m, size)); Ol = np.zeros((m, size))
    for i in prange(m):
        conv_dd(Oh[i], Ol[i], Ph[par[i]], Pl[par[i]], Gh[var[i]], Gl[var[i]], D0, off, pdeg, key, look, cnt, n)
        renorm(Oh[i], Ol[i])
    return Oh, Ol


@njit(cache=True)
def level_bounds(NP, EP, NG, EG, par, var, rnd, n):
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


@njit(cache=True, parallel=True)
def level_norms(H, L, deg, n):
    out = np.zeros((H.shape[0], n + 1))
    for i in prange(H.shape[0]):
        for k in range(H.shape[1]):
            out[i, deg[k]] += abs(H[i, k]) + abs(L[i, k])
    return out


@njit(cache=True, parallel=True)
def accumulate(ah, al, Jh, Jl, Ph, Pl):
    nc = Ph.shape[1]; nb = 64
    for b in prange(nb):
        lo = b * nc // nb; hi = (b + 1) * nc // nb
        for r in range(len(Jh)):
            x = Jh[r]; y = Jl[r]
            for i in range(lo, hi):
                p = x * Ph[r, i]
                e = fma(x, Ph[r, i], -p) + (x * Pl[r, i] + y * Ph[r, i])
                s, t = two_sum(ah[i], p)
                ah[i] = s; al[i] += t + e


_M = {}


def basis_matrix(m):
    """x^a y^(m-a) = sum_j M[a][j] z^j w^(m-j);  returned as (Re,Im) integer matrices times 2^-m"""
    if m in _M:
        return _M[m]
    re = np.zeros((m + 1, m + 1), dtype=object); im = np.zeros((m + 1, m + 1), dtype=object)
    for a in range(m + 1):
        c = m - a
        # (z+w)^a (z-w)^c * (-i)^c / 2^m
        poly = [0] * (m + 1)
        for i in range(a + 1):
            for k in range(c + 1):
                poly[i + k] += math.comb(a, i) * math.comb(c, k) * (-1) ** (c - k)
        ph = [(1, 0), (0, -1), (-1, 0), (0, 1)][c % 4]
        for j in range(m + 1):
            re[a, j] = poly[j] * ph[0]; im[a, j] = poly[j] * ph[1]
    _M[m] = (re, im)
    return _M[m]


def inv_matrix(m):
    """z^j w^(m-j) = sum_a N[j][a] x^a y^(m-a) (Gaussian integers)"""
    re = np.zeros((m + 1, m + 1), dtype=object); im = np.zeros((m + 1, m + 1), dtype=object)
    for j in range(m + 1):
        for i in range(j + 1):
            for k in range(m - j + 1):          # i factors iy from z, k factors -iy from w
                c = i + k
                v = math.comb(j, i) * math.comb(m - j, k) * (-1) ** k
                r, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][c % 4]
                re[j, m - c] += v * r; im[j, m - c] += v * s
    return re, im


class Blocks:
    """index tables: homogeneous degree k, split by (m1,m2) = degrees in (x1,y1),(x2,y2)"""

    def __init__(self, alg):
        self.alg = alg
        self.tab = {}
        for k in range(alg.n + 1):
            for m1 in range(k + 1):
                m2 = k - m1
                self.tab[k, m1] = np.array([[alg.index[(a, b, m1 - a, m2 - b)] for b in range(m2 + 1)] for a in range(m1 + 1)])

    def complex_abs(self, h, k, m1):
        """|coefficients| in the z,w basis (upper bounds) of the degree-k block, float64"""
        m2 = k - m1
        c = h[self.tab[k, m1]]
        def f(m):
            re, im = basis_matrix(m)
            return (re.astype(float) + 1j * im.astype(float)) * 2.0 ** -m
        A, B = f(m1), f(m2)
        out = A.T @ c @ B
        err = np.abs(A).T @ np.abs(c) @ np.abs(B) * (8 * (k + 4)) * 2.0 ** -53
        return np.abs(out) * (1 + 1e-14) + err

    def pair_norm(self, h1, h2, k):
        """l1 norm in the z,w basis of the degree-k part of h1 + i h2"""
        s = 0.0
        for m1 in range(k + 1):
            m2 = k - m1; tab = self.tab[k, m1]
            c = h1[tab] + 1j * h2[tab]
            def f(m):
                re, im = basis_matrix(m)
                return (re.astype(float) + 1j * im.astype(float)) * 2.0 ** -m
            A, B = f(m1), f(m2)
            s += np.abs(A.T @ c @ B).sum() + (np.abs(A).T @ np.abs(c) @ np.abs(B)).sum() * (8 * (k + 4)) * 2.0 ** -53
        return s * (1 + 1e-12)

    def ball_norm(self, h, k):
        """upper bound of max |h_k| over the unit ball |z1|^2+|z2|^2<=1 (scaled variables)"""
        s = 0.0
        for m1 in range(k + 1):
            m2 = k - m1
            w = (m1 / k) ** (m1 / 2) * (m2 / k) ** (m2 / 2) if k else 1.0
            s += self.complex_abs(h, k, m1).sum() * w
        return s * (1 + 1e-12)


def solve_level(blocks, k, rh, rl, alpha, res_tol):
    """J_k with J_k o R - J_k = -r_k ; returns real dd coefficients, min |lambda-1|, max resonant leftover"""
    alg = blocks.alg
    Jh = {}; mind = 1e9; left = 0.0
    for m1 in range(k + 1):
        m2 = k - m1; tab = blocks.tab[k, m1]
        c = np.array([[mpf(float(rh[i])) + mpf(float(rl[i])) for i in row] for row in tab], dtype=object)
        r1, i1 = basis_matrix(m1); r2, i2 = basis_matrix(m2)
        re, im = r1.T.dot(c), i1.T.dot(c)
        re, im = re.dot(r2) - im.dot(i2), re.dot(i2) + im.dot(r2)
        sc = mpf(2) ** -k
        for j1 in range(m1 + 1):
            for j2 in range(m2 + 1):
                k1 = 2 * j1 - m1; k2 = 2 * j2 - m2
                v = mpc(re[j1, j2], im[j1, j2]) * sc
                if k1 == 0 and k2 == 0:
                    left = max(left, float(abs(v)))
                    v = mpc(0)
                else:
                    lam = mp.expjpi(2 * (k1 * alpha[0] + k2 * alpha[1])) - 1
                    mind = min(mind, float(abs(lam)))
                    v = -v / lam
                re[j1, j2] = v.real; im[j1, j2] = v.imag
        n1r, n1i = inv_matrix(m1); n2r, n2i = inv_matrix(m2)
        a, b = n1r.T.dot(re) - n1i.T.dot(im), n1r.T.dot(im) + n1i.T.dot(re)
        out = a.dot(n2r) - b.dot(n2i)
        for a_ in range(m1 + 1):
            for b_ in range(m2 + 1):
                x = out[a_, b_]; hi = float(x); Jh[tab[a_, b_]] = (hi, float(x - mpf(hi)))
    return Jh, mind, left


def real_levels(alg, k):
    lev = [i for i in range(alg.size) if alg.deg[i] == k]
    low = {tuple(alg.exps[i].tolist()): j for j, i in enumerate([i for i in range(alg.size) if alg.deg[i] == k - 1])}
    par, var = [], []
    for i in lev:
        e = alg.exps[i].tolist()
        v = max(j for j in range(alg.nv) if e[j] > 0)
        e[v] -= 1
        par.append(low[tuple(e)]); var.append(v)
    return np.array(lev), np.array(par), np.array(var)


def integrals(g, alpha, dalpha, nJ, log=print):
    """alpha: two mpf, dalpha: error bound.  Yields after each level k the data needed for the bounds."""
    alg = g[0].alg; n = alg.n; D0 = alg.D0
    bl = Blocks(alg)
    d = np.arange(n + 1); N = alg.maxpairs + 4
    rnd = np.where(d <= D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U)
    Gh = np.array([x.h for x in g]); Gl = np.array([x.l for x in g])
    NG = np.array([x.nu for x in g]); EG = np.array([x.er for x in g])
    lev = [i for i in range(alg.size) if alg.deg[i] == 1]
    od = [int(np.argmax(alg.exps[i])) for i in lev]
    Ph, Pl, NP, EP = Gh[od], Gl[od], NG[od], EG[od]
    # majorant g^ of the map in the complex basis: ghat[d] >= ||Z_{j,d}||, last entry = tail
    ghat = np.zeros(n + 2)
    for j in range(2):
        for dd in range(1, n + 1):
            ghat[dd] = max(ghat[dd], bl.pair_norm(g[j].h, g[j + 2].h, dd) + 2 * max(g[j].er[dd], g[j + 2].er[dd]))
        ghat[-1] = max(ghat[-1], g[j].er[-1] + g[j + 2].er[-1])
    gp = ghat.copy(); ec = np.zeros((2, n + 2)); ecJ = np.zeros((2, n + 1))
    acc = [(np.zeros(alg.size), np.zeros(alg.size)) for _ in range(2)]
    ea = np.zeros((2, n + 2)); ef = np.zeros((2, n + 2)); J = np.zeros((2, 2, alg.size)); eJ = np.zeros((2, n + 1))
    out = []
    t0 = time.time()
    for k in range(2, nJ + 1):
        lev, par, var = real_levels(alg, k)
        E = up(level_bounds(NP, EP, NG, EG, par, var, rnd, n))
        Ph, Pl = level_mul(Ph, Pl, Gh, Gl, par, var, D0, *alg.T)
        NP = up(level_norms(Ph, Pl, alg.deg, n)); EP = E
        mx = (NP + EP[:, :-1]).max(axis=0); mxt = EP[:, -1].max()
        info = []; gp = gconv(gp, ghat)
        for q in range(2):
            if k == 2:
                e = [0] * 4; e[q] = 2; J[q, 0, alg.index[tuple(e)]] = 1.0
                e = [0] * 4; e[q + 2] = 2; J[q, 0, alg.index[tuple(e)]] = 1.0
                mind = 1.0; left = 0.0
            else:
                sol, mind, left = solve_level(bl, k, acc[q][0], acc[q][1], alpha, 0)
                for i, (hi, lo) in sol.items():
                    J[q, 0, i] = hi; J[q, 1, i] = lo
                nr = np.abs(J[q, 0, lev]).sum() * UP
                eps = 2 * math.pi * k * dalpha + 1e-60
                assert eps < mind / 100
                eJ[q, k] = 2.0 ** k * (ea[q, k] / (mind - eps) * 1.0001 + 2 * eps / mind * nr) + nr * 2.0 ** -100 * 2.0 ** k
                ecJ[q, k] = up((ef[q, k] + ec[q, k]) / (mind - eps) * 1.0001 + 2 * eps / mind * nr + nr * 2.0 ** -100)
                assert left <= ea[q, k] * 1.01 + 1e-250, (k, left, ea[q, k])
            jh, jl = J[q, 0, lev], J[q, 1, lev]
            accumulate(acc[q][0], acc[q][1], jh, jl, Ph, Pl)
            ab = np.abs(jh) + np.abs(jl)
            ea[q, :-1] = up(ea[q, :-1] + up(ab @ EP[:, :-1]) + (len(lev) + 6) ** 2 * U * U * up(ab @ NP) + eJ[q, k] * mx)
            ea[q, -1] = up(ea[q, -1] + up(ab @ EP[:, -1]) + eJ[q, k] * mxt)
            ef[q, :-1] = up(ef[q, :-1] + up(ab @ EP[:, :-1]) + (len(lev) + 6) ** 2 * U * U * up(ab @ NP))
            ef[q, -1] = up(ef[q, -1] + up(ab @ EP[:, -1]))
            ec[q] = up(ec[q] + ecJ[q, k] * gp)
            info.append((mind, left, float(ea[q, k])))
        # residual norms for truncation at degree k
        # residual of the floating polynomial J^{<=k}: (acc-J) + error ef ; degree 2 vanishes exactly
        low = np.zeros((2, k + 1))
        for q in range(2):
            r = (acc[q][0] - J[q, 0]) + (acc[q][1] - J[q, 1])
            for j in range(3, k + 1):
                low[q, j] = np.abs(r[alg.deg == j]).sum() * (1 + 1e-10) + ef[q, j]
        out.append(dict(k=k, acc=[a[0] + a[1] for a in acc], ea=ea.copy(), ef=ef.copy(), low=low, ec=ec + ef))
        if log: log('k=%2d %6.1fs min|lam-1|=%.4f leftover %.1e/%.1e bound %.1e  |J_k|=%.2e eJ=%.1e eJc=%.1e' % (
            k, time.time() - t0, info[0][0], info[0][1], info[1][1], info[0][2], np.abs(J[0, 0, lev]).sum(), eJ[:, k].max(), ecJ[:, k].max()))
    return J, ecJ, out, bl


def table(J, eJ, out, bl, sc, Rs, w=(1., 1.), ratio=.5, mode='float', gbar=None):
    """certified numbers of iterations of the map g: starts in |x|<=ratio*R, stays in |x|<=R.
    Returns array [level][R].  mode 'float': residual of the explicit polynomial J~ ;
    mode 'exact': exact formal integral (degrees<=k cancel identically)."""
    n = bl.alg.n; w = np.array(w, dtype=float); Rs = np.asarray(Rs, dtype=float)
    lam = Rs / sc * (1 + 1e-12); aw = np.abs(w); rows = []
    Jw = w[0] * J[0, 0] + w[1] * J[1, 0]
    nJ = out[-1]['k']
    cj = np.zeros(nJ + 1)
    for k in range(3, nJ + 1):
        cj[k] = bl.ball_norm(Jw, k) + 1e-14 * sum(aw) * np.abs(J[:, 0]).sum() + (aw @ eJ[:, k] if mode == 'exact' else 0)
    for o in out:
        k = o['k']
        if k < 4:
            continue
        e = aw @ (o['ec'] if mode == 'exact' else o['ef'])
        a = w[0] * o['acc'][0] + w[1] * o['acc'][1]
        res = lam ** (n + 1) * e[-1]
        for d in range(k + 1, n + 1):
            res = res + lam ** d * (bl.ball_norm(a, d) + e[d])
        if mode == 'float':
            for d in range(3, k + 1):
                res = res + lam ** d * (aw @ o['low'][:, d])
        cor = sum(lam ** j * cj[j] * (1 + ratio ** j) for j in range(3, k + 1))
        gap = lam ** 2 * (w.min() - w.max() * ratio ** 2) - cor
        if gbar is not None:
            # an iterate that leaves |x|<=R lands in |x|<=lam1 (scaled); the lower bound w.min rho^2 - sum c_j rho^j of J
            # must be increasing up to there, so that J there is at least the lower bound on |x|=R
            lam1 = lam * (1 + 2 * sum(gbar[d] * lam ** (d - 1) for d in range(2, len(gbar)))) * (1 + 1e-9)
            gap = np.where(2 * w.min() - sum(j * cj[j] * lam1 ** (j - 2) for j in range(3, k + 1)) > 0, gap, -1.)
        rows.append((k, gap * (1 - 1e-9) / (res * (1 + 1e-9))))
    return rows
