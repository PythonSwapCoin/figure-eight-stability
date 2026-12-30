"""Rigorous return map of an orbit in approximate canonical coordinates: driver with adaptive steps."""
import sys, time
from fractions import Fraction as Fr
import numpy as np
from flowr import *

UNIT = [tuple(int(a == i) for a in range(4)) for i in range(4)]


def ddsum(pairs):
    """exact sum of doubles as Fraction"""
    return sum((Fr(float(p)) for p in pairs), Fr(0))


def affine(alg, c, row, sc):
    """c + sum row_i * sc * xi_i, c and row given as (hi,lo); exact when sc is a power of two"""
    g = GP(alg)
    g.h[0], g.l[0] = c
    for i in range(4):
        j = alg.index[UNIT[i]]
        g.h[j], g.l[j] = row[i][0] * sc, row[i][1] * sc
    return GP(alg, g.h, g.l)


def start(alg, x, T, E, sc, m3=Fr(1), sgn=1):
    return section_start(alg, *[affine(alg, x[i], T[i], sc) for i in range(4)], E, m3, sgn)


def choose_steps(x, T, E, sc, tend, K, target, m3=Fr(1), n=6, sgn=1, hmax=.25, log=lambda *a: None):
    """cheap low-order run that picks step sizes (multiples of 2^-14) with a-priori tail <= target;
    the last step is placed so that the crossing at tend lies near its middle.
    (Truncation errors of the low-order run are dropped: this is only a heuristic choice of steps,
    every step is validated again in the real run.)"""
    alg = RAlg(4, n, n)

    def clean(S):
        for g in S:
            g.er[:] = 0
        return S
    S = clean(start(alg, x, T, E, sc, m3, sgn))
    t = 0.0; hs = []; h = .08; Q = 2 ** 14
    while tend - t > .5 / Q:
        while True:
            h = max(1 / Q, round(min(h, hmax) * Q) / Q)
            left = max(1 / Q, round((tend - t) * Q) / Q)
            if h > left:
                h = left
            elif 2 * h > left > h:
                h = max(1 / Q, round(left / 2 * Q) / Q)
            X = series(alg, S, h, K, m3)
            try:
                th, Ev, val = tails(X, h, m3)
            except AssertionError:
                h *= .7
                continue
            if val > target and h > 1 / Q:
                h *= max(.6, (target / val) ** (1 / (K + 1)) * .98)
                continue
            break
        S = clean(at_one(X, th, Ev)); t += h; hs.append(h)
        log(len(hs), t, h, val)
        h *= min(1.6, (target / val) ** (1 / (K + 1)) * .98) if val > 0 else 1.6
    # width of the crossing-time variation over the polydisc
    c = S[AX] * S[BY] - S[AY] * S[BX]
    vA = [S[P2X + d] + S[P2X + d] + S[P3X + d] for d in range(2)]
    vB = [S[P2X + d] + S[P3X + d] + S[P3X + d].scale(float(1 / m3)) for d in range(2)]
    cd = S[AX] * vB[1] + vA[0] * S[BY] - S[AY] * vB[0] - vA[1] * S[BX]
    tau = c * inverse(cd)
    hs.append(max(1 / Q, np.ceil(1.25 * tau.norm() * Q) / Q))
    return hs


def to_canonical(out, x, T, sc):
    """T^-1 (out - x) / sc  as GPs in the scaled variables; T^-1 = -J T^t J for symplectic T; the matrix used is
    exactly this dd matrix (its product with T is computed separately)."""
    Ti = tinv(T)
    res = []
    d = [out[i] - GP.const(out[i].alg, x[i][0], x[i][1]) for i in range(4)]
    for i in range(4):
        ts = [d[j].scale(Ti[i][j][0] / sc, Ti[i][j][1] / sc) for j in range(4)]
        res.append(lincomb([(1, t) for t in ts]))
    return res


def tinv(T):
    # J = [[0,I],[-I,0]],  T^-1 = -J T^t J
    n = 4
    J = [[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]]
    out = [[None] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            # (-J T^t J)_{ij} = - sum J_{ia} T_{ba} J_{bj}
            for a in range(4):
                for b in range(4):
                    s = -J[i][a] * J[b][j]
                    if s:
                        out[i][j] = (s * T[b][a][0], s * T[b][a][1])
    return out
