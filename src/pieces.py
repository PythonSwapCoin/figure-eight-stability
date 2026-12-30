"""Rigorous return map of any of the nine orbits, as a composition of collinear-to-collinear pieces.

Section coordinates at every collinear configuration (labels fixed: masses 1,1,m; bodies 1,2,3):
   e = unit vector from body 1 to body 2,  Q1=|x2-x1|>0, Q2=(x3-x1).e, P1=p2.e, P2=p3.e ;
   L=0 and the energy E determine the transverse momenta up to the sign sgn of p3.e^perp.
Piece i maps local coordinates xi_i (point X_i+T_i sc xi_i) to local coordinates xi_{i+1}.
"""
import os, sys, math
from fractions import Fraction as Fr
import numpy as np
from mpmath import mp, mpf, matrix
from flowr import *
from flowl import collinear_map_l
from orbmap import affine, UNIT, tinv

mp.prec = 220
Jm = matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])


def split(x):
    hi = float(x)
    return hi, float(x - mpf(hi))


def tomp(p):
    return mpf(float(p[0])) + mpf(float(p[1]))


def start_general(alg, Q, E, m3, sgn):
    """collinear start for any ordering of the three bodies on the line (Q1>0)"""
    Q1, Q2, P1, P2 = Q
    one = GP.const(alg, 1.0)
    s2 = 1 if Q2.h[0] > 0 else -1
    q = Q1 - Q2
    s3 = 1 if q.h[0] > 0 else -1
    assert Q1.h[0] > 0
    j1 = inverse(Q1)
    i1 = j1; i2 = inverse(Q2) if s2 > 0 else -inverse(Q2); i3 = inverse(q) if s3 > 0 else -inverse(q)
    rat = Q2 * j1; r1 = rat - one
    hm = dd_of(m3); im = dd_of(1 / m3); REL = 2.0 ** -104
    D = GP.const(alg, *im, 2.0 ** -104) + rat * rat + r1 * r1
    V = i1 + (i2 + i3).scale(*hm, REL)
    p1 = P1 + P2
    N = lincomb([(2, V + GP.const(alg, E)), (-1, p1 * p1), (-1, P1 * P1), (-1, (P2 * P2).scale(*im, REL))])
    w = sqrt_pos(N * inverse(D))
    if sgn < 0:
        w = -w
    z = GP(alg)
    return [Q1, z, Q2, z, P1, -(rat * w), P2, w, i1, i2, i3]


def to_section(S):
    """from the lab state (at a collinear instant) to (Q1,Q2,P1,P2)"""
    u = S[UA]
    d = lambda a, b: dot([(1, S[a], S[AX]), (1, S[b], S[AY])]) * u
    return [d(AX, AY), d(BX, BY), d(P2X, P2Y), d(P3X, P3Y)]


def cross_sign(X, sgn, m):
    """sign of d/dt (A x B) at the section"""
    Q1, Q2 = X[0], X[1]
    # v2y-v1y = 2p2y+p3y, v3y-v1y = p2y+(1+1/m)p3y with p2y=-(Q2/Q1) w, p3y=w
    r = Q2 / Q1
    return 1 if (Q1 * (-r + 1 + 1 / m) - Q2 * (-2 * r + 1)) * sgn > 0 else -1


def piece_steps(X, T, E, sgn, m3, sc, tend, K, target, hmax=.25, n=6):
    alg = RAlg(4, n, n)

    def clean(S):
        for g in S:
            g.er[:] = 0
        return S
    S = clean(start_general(alg, [affine(alg, X[i], T[i], sc) for i in range(4)], E, m3, sgn))
    t = 0.0; hs = []; Q = 2 ** 20; h = min(.05, tend / 2)
    while tend - t > .5 / Q:
        while True:
            h = max(1 / Q, round(min(h, hmax) * Q) / Q)
            left = max(1 / Q, round((tend - t) * Q) / Q)
            if h > left:
                h = left
            elif 2 * h > left > h:
                h = max(1 / Q, round(left / 2 * Q) / Q)
            X_ = series(alg, S, h, K, m3)
            try:
                th, Ev, val = tails(X_, h, m3)
            except AssertionError:
                h *= .6
                continue
            if val > target and h > 1 / Q:
                h *= max(.6, (target / val) ** (1 / (K + 1)) * .98)
                continue
            break
        S = clean(at_one(X_, th, Ev)); t += h; hs.append(h)
        h *= min(2., (target / val) ** (1 / (K + 1)) * .98) if val > 0 else 2.
        if len(hs) > 400:
            raise RuntimeError('too many steps')
    c = S[AX] * S[BY] - S[AY] * S[BX]
    vA = [S[P2X + d] + S[P2X + d] + S[P3X + d] for d in range(2)]
    vB = [S[P2X + d] + S[P3X + d] + S[P3X + d].scale(float(1 / m3)) for d in range(2)]
    cd = S[AX] * vB[1] + vA[0] * S[BY] - S[AY] * vB[0] - vA[1] * S[BX]
    tau = c * inverse(cd)
    # exact-in-double steps that sum close to tend; the first crossing lies near the end of the last regular step
    hs.append(max(1 / Q, np.ceil(1.25 * tau.norm() * Q) / Q))
    return hs


def canon_defect(T, M=None):
    """bound of ||(M T)^-1 - 1||_inf for M=-J T^t J as stored in dd"""
    Tm = matrix(4, 4); Mm = matrix(4, 4); Mi = tinv(T)
    for i in range(4):
        for j in range(4):
            Tm[i, j] = tomp(T[i][j]); Mm[i, j] = tomp(Mi[i][j])
    D = Mm * Tm - mp.eye(4)
    d = float(max(sum(abs(D[i, j]) for j in range(4)) for i in range(4))) * (1 + 1e-12)
    assert d < .1
    return up(d / (1 - d)), Mi


def run_piece(args):
    """one rigorous piece; returns plain arrays"""
    X, T, sgn, X1, T1, E, m3, sc, tend, K, target, n, D0, hs = args
    m3 = Fr(*m3)
    if hs is None:
        hs = piece_steps(X, T, E, sgn, m3, sc, tend, K, target)
    alg = RAlg(4, n, min(n, D0))
    S = start_general(alg, [affine(alg, X[i], T[i], sc) for i in range(4)], E, m3, sgn)
    logs = []
    Xf = [x[0] for x in X]
    cs = cross_sign(Xf, sgn, float(m3))
    out, t, lam = collinear_map_l(alg, S, hs, K, (0, 1, 2), m3, log=lambda *a: logs.append(' '.join(map(str, a))), sgn=cs)
    # transverse momentum sign of the arrival
    df, Mi = canon_defect(T1)
    d = [out[i] - GP.const(alg, *X1[i]) for i in range(4)]
    res = []
    for i in range(4):
        res.append(lincomb([(1, d[j].scale(Mi[i][j][0] / sc, Mi[i][j][1] / sc)) for j in range(4)]))
    b = np.max([g.bar() for g in res], axis=0)
    for g in res:
        g.er = up(g.er + df * b)
    return dict(h=np.array([g.h for g in res]), l=np.array([g.l for g in res]), er=np.array([g.er for g in res]),
                t=t, lam=lam, hs=hs, log=logs)
