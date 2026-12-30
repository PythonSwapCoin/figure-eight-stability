"""Composition of GPs:  f_k o g  for several f_k and one 4-vector g with ||g_i||<=1 (scaled radius 1)."""
import numpy as np
from rigor import *
from apint import level_mul, level_bounds, level_norms, accumulate, real_levels

_LEV = {}


def levels(alg, k):
    key = (alg.nv, alg.n, k)
    if key not in _LEV:
        _LEV[key] = real_levels(alg, k)
    return _LEV[key]


def rescale(g, s):
    """g(s x) for s a power of two (exact)"""
    alg = g.alg; p = s ** alg.deg.astype(float); q = s ** np.arange(alg.n + 2.0)
    return GP(alg, g.h * p, g.l * p, up(g.er * q))


def compose(fs, g):
    alg = g[0].alg; n = alg.n; D0 = alg.D0
    N = alg.maxpairs + 4; d = np.arange(n + 1)
    rnd = np.where(d <= D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U)
    Gh = np.array([x.h for x in g]); Gl = np.array([x.l for x in g])
    NG = np.array([x.nu for x in g]); EG = np.array([x.er for x in g])
    G1 = max(x.norm() for x in g)
    assert G1 <= 1.0, 'inner map leaves the unit polydisc: %g' % G1
    g0 = float(max(x.bar()[0] for x in g))
    m = len(fs)
    acc = [(np.zeros(alg.size), np.zeros(alg.size)) for _ in range(m)]
    E = np.zeros((m, n + 2))
    for q, f in enumerate(fs):
        acc[q][0][0] = f.h[0]; acc[q][1][0] = f.l[0]; E[q, 0] = f.er[0]
    lev = [i for i in range(alg.size) if alg.deg[i] == 1]
    od = [int(np.argmax(alg.exps[i])) for i in lev]
    Ph, Pl, NP, EP = Gh[od], Gl[od], NG[od], EG[od]
    for k in range(1, n + 1):
        if k > 1:
            lev, par, var = levels(alg, k)
            En = up(level_bounds(NP, EP, NG, EG, par, var, rnd, n))
            Ph, Pl = level_mul(Ph, Pl, Gh, Gl, par, var, D0, *alg.T)
            NP = up(level_norms(Ph, Pl, alg.deg, n)); EP = En
        mx = (NP + EP[:, :-1]).max(axis=0); mxt = EP[:, -1].max()
        for q, f in enumerate(fs):
            jh, jl = f.h[lev], f.l[lev]; ab = np.abs(jh) + np.abs(jl)
            accumulate(acc[q][0], acc[q][1], jh, jl, Ph, Pl)
            E[q, :-1] = up(E[q, :-1] + up(ab @ EP[:, :-1]) + (len(lev) + 6) ** 2 * U * U * up(ab @ NP) + f.er[k] * mx)
            E[q, -1] = up(E[q, -1] + up(ab @ EP[:, -1]) + f.er[k] * mxt)
    out = []
    for q, f in enumerate(fs):
        t = f.er[-1]
        E[q, :-1] = up(E[q, :-1] + 4 * (n + 2) * g0 * t)      # low-degree part of the tail (g(0)!=0)
        E[q, -1] = up(E[q, -1] + t * G1 ** (n + 1))
        assert (n + 2) * g0 < 1e-3
        h, l = acc[q]
        renorm(h, l)
        out.append(GP(alg, h, l, up(E[q])))
    return out
