"""Rigorous Taylor integration of the planar three-body problem (masses 1,1,m3; L=0; barycentric)
for polynomial families of initial data, and the rigorous collinear-to-collinear map.

Unknowns: A=x2-x1, B=x3-x1, C=B-A, momenta p2,p3 (p1=-p2-p3), uA=1/|A|, uB=1/|B|, uC=1/|C|.
     A'=2p2+p3,  B'=p2+(1+1/m3)p3,  p2'=-A uA^3 + m3 C uC^3,  p3'=-m3 B uB^3 - m3 C uC^3,
     u'=-u^3 (r.r')
"""
import os
from fractions import Fraction as Fr
import numpy as np
from rigor import *
from rigor import conv_bounds, degnorm
from tkernel import pair_lists, plain_part, dd_part

AX, AY, BX, BY, P2X, P2Y, P3X, P3Y, UA, UB, UC = range(11)
CX, CY, VAX, VAY, VBX, VBY, VCX, VCY = range(11, 19)
W, U2, U3, Z, F = 19, 22, 25, 28, 31
DX = 37
NV = 38
RX = [(AX, AY), (BX, BY), (CX, CY)]
VX = [(VAX, VAY), (VBX, VBY), (VCX, VCY)]


def dd_of(fr):
    hi = float(fr); lo = float(fr - Fr(hi))
    return hi, lo


class Series:
    """time-Taylor coefficients (scaled: t = h s) of all variables"""

    def __init__(self, alg, K):
        self.alg, self.K = alg, K
        self.H = np.zeros((NV, K + 1, alg.size)); self.L = np.zeros_like(self.H)
        self.NU = np.zeros((NV, K + 1, alg.n + 1)); self.ER = np.zeros((NV, K + 1, alg.n + 2))
        # time-contiguous copies (forward and reversed) for the vectorised convolutions
        self.pairs = pair_lists(alg)
        self.n0 = int((alg.deg <= alg.D0).sum())
        self.HF = np.zeros((NV, alg.size, K + 1)); self.HR = np.zeros((NV, alg.size, K + 1))
        self.LF = np.zeros((NV, alg.size, K + 1)); self.LR = np.zeros((NV, alg.size, K + 1))

    def _mirror(self, v, k):
        self.HF[v, :, k] = self.H[v, k]; self.HR[v, :, self.K - k] = self.H[v, k]
        self.LF[v, :, k] = self.L[v, k]; self.LR[v, :, self.K - k] = self.L[v, k]

    def put(self, v, k, g):
        self.H[v, k] = g.h; self.L[v, k] = g.l; self.NU[v, k] = g.nu; self.ER[v, k] = g.er
        self._mirror(v, k)

    def tprod(self, specs, targets, k):
        """targets[g] at order k  =  sum over specs (va,vb,w,g) of  w * sum_{i<=k} va_i vb_{k-i}"""
        alg = self.alg; K = self.K; m = len(targets)
        pd = self.pairs
        I = np.arange(k + 1)
        va = np.repeat([s[0] for s in specs], k + 1); vb = np.repeat([s[1] for s in specs], k + 1)
        wt = np.repeat([float(s[2]) for s in specs], k + 1); tg = np.repeat([s[3] for s in specs], k + 1)
        ka = np.tile(I, len(specs)); kb = k - ka
        S, E, c = conv_bounds(self.NU, self.ER, va, ka, vb, kb, wt, tg, m, alg.n)
        ns = np.bincount([s[3] for s in specs], minlength=m)
        d = np.arange(alg.n + 1)[None, :]
        N = (c + 2 * ns)[:, None] * alg.maxpairs[None, :] + 8
        E[:, :-1] += np.where(d <= alg.D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U) * S
        E = up(E)
        for g, v in enumerate(targets):
            h = np.zeros(alg.size); l = np.zeros(alg.size)
            for a, b, w, t in specs:
                if t == g:
                    dd_part(h, l, self.HF[a], self.LF[a], self.HR[b], self.LR[b], pd[0], pd[1], pd[2], k, K, float(w))
                    if alg.D0 < alg.n:
                        plain_part(h, self.HF[a], self.HR[b], pd[3], pd[4], pd[5], k, K, float(w))
            renorm(h, l)
            self.H[v, k] = h; self.L[v, k] = l; self.NU[v, k] = up(degnorm(h, l, alg.deg, alg.n)); self.ER[v, k] = E[g]
            self._mirror(v, k)

    def get(self, v, k):
        return GP(self.alg, self.H[v, k], self.L[v, k], self.ER[v, k], self.NU[v, k])

    def products(self, terms, targets, k):
        ch, cl, nu, er = self.alg.products(self.H, self.L, self.NU, self.ER, terms, len(targets))
        for g, v in enumerate(targets):
            self.H[v, k] = ch[g]; self.L[v, k] = cl[g]; self.NU[v, k] = nu[g]; self.ER[v, k] = er[g]


T1 = [(RX[c][d], VX[c][d], 1, c) for c in range(3) for d in range(2)] + [(UA + c, UA + c, 1, 3 + c) for c in range(3)]
T2 = [(U2 + c, UA + c, 1, c) for c in range(3)]
T3 = [(U3 + c, W + c, 1, c) for c in range(3)] + [(U3 + c, RX[c][d], 1, 3 + 2 * c + d) for c in range(3) for d in range(2)]


def series(alg, S, h, K, m3=Fr(1)):
    X = Series(alg, K)
    for v in range(11):
        X.put(v, 0, S[v])
    mh = dd_of(m3); im = dd_of(1 / m3); one = m3 == 1
    REL = 2.0 ** -104
    sm = lambda g: g if one else g.scale(*mh, REL)
    for k in range(K + 1):
        g = lambda v: X.get(v, k)
        for d in range(2):
            X.put(CX + d, k, g(BX + d) - g(AX + d))
            p2, p3 = g(P2X + d), g(P3X + d)
            q3 = p3 if one else p3.scale(*im, REL)
            X.put(VAX + d, k, lincomb([(2, p2), (1, p3)]))
            X.put(VBX + d, k, lincomb([(1, p2), (1, p3), (1, q3)]))
            X.put(VCX + d, k, lincomb([(1, q3), (-1, p2)]))
        X.tprod(T1, [W, W + 1, W + 2, U2, U2 + 1, U2 + 2], k)
        X.tprod(T2, [U3, U3 + 1, U3 + 2], k)
        if k == K:
            break
        X.tprod(T3, [Z, Z + 1, Z + 2] + [F + i for i in range(6)], k)
        c0 = dd_of(Fr(h) / (k + 1))
        nxt = lambda v, e: X.put(v, k + 1, e.scale(*c0, REL))
        for d in range(2):
            nxt(AX + d, g(VAX + d)); nxt(BX + d, g(VBX + d))
            fC = sm(g(F + 4 + d))
            nxt(P2X + d, fC - g(F + d))
            nxt(P3X + d, -(sm(g(F + 2 + d)) + fC))
        for c in range(3):
            nxt(UA + c, -g(Z + c))
    return X


def _tconv(a, b):
    """product of two time-graded bound sequences a_0..a_K, a_tail (Banach algebra in time)"""
    K = len(a) - 2
    full = np.convolve(a[:-1], b[:-1])
    c = np.empty(K + 2)
    c[:-1] = full[:K + 1]
    c[-1] = full[K + 1:].sum() + a[-1] * b.sum() + a[:-1].sum() * b[-1]
    return c * UP


def tails(X, h, m3=Fr(1), thetas=np.arange(1.5, 9.01, .25)):
    """Bounds E[v] (v<11) with  sum_{k>K} ||x_{v,k}|| theta^k <= E[v];  returns best (theta, E, damped max).

    If y'=F(y), then x_{k+1}=h F_k/(k+1); summing over k>=K and using sub-multiplicativity of
    ||.||, any E with  (theta h/(K+1)) * [Fhat(sequence with tail E)]_{orders>=K} <= E  is a bound
    (induction on the order).  Fhat is the majorant polynomial evaluated on norm sequences."""
    K = X.K
    tot = up(X.NU.sum(axis=2) + X.ER.sum(axis=2))            # [v,k]
    m = float(m3) * UP; im = float(1 / m3) * UP
    best = None
    for th in thetas:
        th = float(th)
        pw = np.array([float(Fr(th) ** k) for k in range(K + 1)]) * UP
        Y = up(tot[:19] * pw)
        E = np.zeros(11)
        fac = up(th * h / (K + 1))
        ok = False
        for it in range(60):
            e = E
            q = lambda v, t: np.append(Y[v], t)
            yr = [[q(AX + d, e[AX + d]) for d in range(2)], [q(BX + d, e[BX + d]) for d in range(2)],
                  [q(CX + d, e[AX + d] + e[BX + d]) for d in range(2)]]
            yv = [[q(VAX + d, 2 * e[P2X + d] + e[P3X + d]) for d in range(2)],
                  [q(VBX + d, e[P2X + d] + (1 + im) * e[P3X + d]) for d in range(2)],
                  [q(VCX + d, e[P2X + d] + im * e[P3X + d]) for d in range(2)]]
            u3 = []
            for c in range(3):
                uu = q(UA + c, e[UA + c]); u3.append(_tconv(_tconv(uu, uu), uu))
            hi = lambda a: a[-1] + a[-2]                     # orders >= K
            f = [[hi(_tconv(u3[c], yr[c][d])) for d in range(2)] for c in range(3)]
            R = np.zeros(11)
            for d in range(2):
                R[AX + d] = hi(yv[0][d]); R[BX + d] = hi(yv[1][d])
                R[P2X + d] = f[0][d] + m * f[2][d]
                R[P3X + d] = m * (f[1][d] + f[2][d])
            for c in range(3):
                R[UA + c] = hi(_tconv(u3[c], _tconv(yr[c][0], yv[c][0]) + _tconv(yr[c][1], yv[c][1])))
            new = up(up(R) * fac)
            if not np.all(np.isfinite(new)) or new.max() > 1e6:
                break
            if np.all(new <= E):
                ok = True
                break
            E = np.maximum(E, new * 1.1)
        if ok:
            val = E.max() * th ** -(K + 1)
            if best is None or val < best[2]:
                best = (th, E, val)
    assert best is not None, 'no a-priori tail bound: reduce the step'
    return best


def at_one(X, th, E):
    """state at s=1"""
    K = X.K; out = []
    damp = up(float(Fr(th) ** -(K + 1)))
    for v in range(11):
        g = lincomb([(1, X.get(v, k)) for k in range(K, -1, -1)])
        g.er = up(g.er + E[v] * damp)
        out.append(g)
    return out


def section_start(alg, Q1, Q2, P1, P2, E, m3=Fr(1), sgn=1):
    """collinear start: bodies 1,2 outer, 3 in the middle (Q1>Q2>0), L=0, energy E (exact double)"""
    one = GP.const(alg, 1.0)
    i1 = inverse(Q1); i2 = inverse(Q2); q = Q1 - Q2; i3 = inverse(q)
    rat = Q2 * i1; r1 = rat - one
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


def cross_series(X):
    for k in range(X.K + 1):
        X.tprod([(AX, BY, 1, 0), (AY, BX, -1, 0)], [DX], k)
    return [X.get(DX, k) for k in range(X.K + 1)]


def horner(cs, tau):
    r = cs[-1]
    for c in cs[-2::-1]:
        r = r * tau + c
    return r


def strip(g):
    return GP(g.alg, g.h.copy(), g.l.copy())


def add_err(g, e):
    return GP(g.alg, g.h, g.l, up(g.er + e), g.nu)


LAMS = (1., .75, .5, .375, .25, .1875, .125, .0625)


def rest(g, lam=1.):
    """bound of |g - g(0)| on the polydisc of scaled radius lam (plus the error of the constant term)"""
    p = lam ** np.arange(g.alg.n + 2)
    return float(up((g.nu[1:] * p[1:-1]).sum() + (g.er * p).sum()))


def min_cross(D, tailD, first, lam=1.):
    """lower bound of D(s,xi) (of D/s when first) for s in [0,1], |xi_i|<=lam"""
    if first:
        assert abs(D[0].h[0]) == 0 and D[0].norm() < 1e-200
        D = D[1:]
    c = np.array([g.h[0] for g in D]); r = np.array([rest(g, lam) for g in D])
    m = 64; lo = np.inf
    for i in range(m):
        s = (i + .5) / m; hw = .5 / m; s1 = (i + 1) / m
        val = float(np.polyval(c[::-1], s))
        der = float((np.abs(c[1:]) * np.arange(1, len(c)) * s1 ** np.arange(len(c) - 1)).sum())
        spread = float((r * s1 ** np.arange(len(c))).sum())
        lo = min(lo, val - (der * hw + spread) * UP - tailD - 1e-12)
    return lo


def best_lam(fun):
    for lam in LAMS:
        if fun(lam):
            return lam
    return 0.


def collinear_map(alg, S, hs, K, lab, m3=Fr(1), log=print, sgn=1, ckpt=None):
    """integrate from the collinear start S through steps hs; the next collinear crossing must
    happen inside the last step.  Returns GPs (Q1,Q2,P1,P2) for labels lab, the crossing time and the
    scaled radius lam on which this is certified to be the FIRST crossing (for real initial data)."""
    t = Fr(0); lam = 1.; i0 = 0
    if ckpt and os.path.exists(ckpt):
        S, d = load_gps(ckpt, alg)
        i0 = int(d['i']); lam = float(d['lam'])
        t = sum((Fr(h) for h in hs[:i0]), Fr(0))
        log('resumed after step', i0 - 1)
    for i, h in enumerate(hs):
        if i < i0:
            continue
        X = series(alg, S, h, K, m3)
        th, E, val = tails(X, h, m3)
        D = cross_series(X)
        pw = np.array([float(Fr(th) ** k) for k in range(K + 1)]) * UP
        q = lambda v: np.append(up((X.NU[v].sum(axis=1) + X.ER[v].sum(axis=1)) * pw), E[v])
        Dt = _tconv(q(AX), q(BY)) + _tconv(q(AY), q(BX))
        damp = up(float(Fr(th) ** -(K + 1)))
        tailD = up(Dt[-1] * damp)
        if i < len(hs) - 1:
            Ds = [g if sgn > 0 else -g for g in D]
            if i < len(hs) - 2:
                lam = min(lam, best_lam(lambda l: min_cross(Ds, tailD, i == 0, l) > 0))
            else:                   # D>0 on [0,s1], D'<0 on [s1,1]
                lam = min(lam, best_lam(lambda l: last_ok(D, tailD, sgn, l)))
            log('step %2d t=%.4f theta=%.2f tail=%.1e lam=%.3f  err0=%.1e errn=%.1e tail_n=%.1e' % (
                i, float(t), th, val, lam, max(g.er[0] for g in S), max(g.er[-2] for g in S), max(g.er[-1] for g in S)))
            assert lam > 0
            S = at_one(X, th, E)
            t += Fr(h)
            if ckpt:
                save_gps(ckpt, S, i=i + 1, t=float(t), lam=lam)
    # crossing in the last step
    c = np.array([g.h[0] for g in D]); s = 0.
    for _ in range(100):
        s -= np.polyval(c[::-1], s) / np.polyval((c[1:] * np.arange(1, K + 1))[::-1], s)
    assert -.5 < s < .5
    dD = [D[k + 1].scale(float(k + 1), 0.0, 0.0) for k in range(K)]
    tau = GP.const(alg, s)
    sD = [strip(g) for g in D]; sdD = [strip(g) for g in dD]
    for it in range(int(np.ceil(np.log2(alg.n + 1))) + 3):
        f = strip(horner(sD, tau)); fp = strip(horner(sdD, tau))
        tau = strip(tau - f * strip(inverse(fp)))
    from rigor import _approx_inv
    f = add_err(horner(D, tau), tailD)
    k2 = np.arange(K + 1)
    normD = np.array([g.norm() for g in D])
    d1tail = up(Dt[-1] * damp * (K + 1)); d2tail = up(Dt[-1] * damp * (K + 1) ** 2)
    fp = add_err(horner(dD, tau), d1tail)
    v = _approx_inv(alg, fp)
    M2 = up((k2 * (k2 - 1) / 2 * normD).sum()) + d2tail
    # tau* = tau+delta solves delta = -(v f) + (1 - v f') delta - v delta^2 q,  ||q|| <= M2 when ||tau||+||delta||<=1.
    # G is a graded bound with T(G) <= G and T is a contraction, hence delta is bounded by G degree by degree.
    b0 = (v * f).bar(); b1 = (GP.const(alg, 1.0) - v * fp).bar(); bv = v.bar()

    def TT(g):
        return up(b0 + gconv(b1, g) + gconv(bv, up(M2 * np.cumsum(gconv(g, g)))))
    G = b0 * 1.5
    for _ in range(60):
        N = TT(G)
        if np.all(N <= G):
            break
        G = np.maximum(G, N * 1.05)
    else:
        raise AssertionError('crossing not validated')
    gt = up(G.sum()); kap = up(b1.sum() + 2 * bv.sum() * M2 * gt)
    assert kap < .9, kap
    assert tau.norm() + gt < 1, (tau.norm(), gt)
    cumG = up(np.cumsum(G))
    log('crossing: s=%.6f ||tau||=%.4f contraction=%.1e shift=%.1e..%.1e  time=%.12f' % (s, tau.norm(), kap, G[0], G[-1], float(t) + s * hs[-1]))
    lam = min(lam, best_lam(lambda l: decreasing(D, up(d1tail), sgn, l, up(abs(s) + rest(tau, l) + float(np.sum(G * l ** np.arange(alg.n + 2)))))))
    log('first crossing certified for scaled radius', lam)
    assert lam > 0
    # evaluate the variables at tau
    Pw = Series(alg, K)
    H = np.zeros((13, K + 1, alg.size)); L = np.zeros_like(H); NU = np.zeros((13, K + 1, alg.n + 1)); ER = np.zeros((13, K + 1, alg.n + 2))
    vs = [AX, AY, BX, BY, P2X, P2Y, P3X, P3Y, UA, UB, UC]
    H[:11] = X.H[vs]; L[:11] = X.L[vs]; NU[:11] = X.NU[vs]; ER[:11] = X.ER[vs]
    pwk = GP.const(alg, 1.0)
    for k in range(K + 1):
        H[11, k] = pwk.h; L[11, k] = pwk.l; NU[11, k] = pwk.nu; ER[11, k] = pwk.er
        if k < K:
            pwk = pwk * tau
    ch, cl, nu, er = alg.products(H, L, NU, ER, [(v, k, 11, k, 1, v) for v in range(11) for k in range(K + 1)], 11)
    out = []
    for v in range(11):
        nk = up(X.NU[v].sum(axis=1) + X.ER[v].sum(axis=1))
        lip = up((np.arange(K + 1) * nk).sum()) + up(E[v] * damp * (K + 1))
        e = up(er[v] + up(E[v] * damp) + up(lip * cumG))
        out.append(GP(alg, ch[v], cl[v], e, nu[v]))
    return to_labels(out, lab), float(t) + s * hs[-1], lam


def to_labels(S, lab):
    alg = S[0].alg
    z = GP(alg)
    x = [(z, z), (S[AX], S[AY]), (S[BX], S[BY])]
    p = [(-(S[P2X] + S[P3X]), -(S[P2Y] + S[P3Y])), (S[P2X], S[P2Y]), (S[P3X], S[P3Y])]
    a, b, c = lab
    u = S[{(0, 1): UA, (0, 2): UB, (1, 2): UC}[tuple(sorted((a, b)))]]
    e = (x[b][0] - x[a][0], x[b][1] - x[a][1]); r = (x[c][0] - x[a][0], x[c][1] - x[a][1])
    d = lambda q: dot([(1, q[0], e[0]), (1, q[1], e[1])]) * u
    return [d(e), d(r), d(p[b]), d(p[c])]


def last_ok(D, tailD, sgn=1, lam=1., tailP=None):
    """checks that inside the last step D does not vanish before the computed crossing:
    sgn*D>0 on [0,s1] and sgn*D'<0 on [s1,1] for some s1"""
    if sgn < 0:
        D = [-g for g in D]
    c = np.array([g.h[0] for g in D]); r = np.array([rest(g, lam) for g in D]); K = len(c) - 1; k = np.arange(K + 1)
    dc = c[1:] * k[1:]; dr = r[1:] * k[1:]
    m = 200
    good = []
    for i in range(m):
        x = (i + .5) / m; hw = .5 / m; x1 = (i + 1) / m
        lo = np.polyval(c[::-1], x) - UP * ((np.abs(dc) * x1 ** k[:-1]).sum() * hw + (r * x1 ** k).sum()) - tailD - 1e-12
        hi = np.polyval(dc[::-1], x) + UP * ((np.abs(dc[1:] * k[1:-1]) * x1 ** k[:-2]).sum() * hw + (dr * x1 ** k[:-1]).sum()) + (tailD * (K + 1) if tailP is None else tailP + tailD * (K + 1)) + 1e-12
        good.append((lo > 0, hi < 0))
    j = 0
    while j < m and good[j][0]:
        j += 1
    return j > 0 and all(g[1] for g in good[j:])


def decreasing(D, d1tail, sgn, lam, s2):
    """sgn*D' < 0 for |s|<=s2, |xi_i|<=lam"""
    if s2 > 1:
        return False
    k = np.arange(len(D)); pw = up(s2 ** np.maximum(k - 1, 0))
    c1 = sgn * D[1].h[0]
    var = up((k[2:] * pw[2:] * np.array([abs(g.h[0]) for g in D[2:]])).sum()) + up((k * pw * np.array([rest(g, lam) for g in D])).sum())
    return c1 + var + d1tail < 0


def save_gps(path, gps, **meta):
    np.savez(path, h=np.array([g.h for g in gps]), l=np.array([g.l for g in gps]), er=np.array([g.er for g in gps]),
             n=gps[0].alg.n, nv=gps[0].alg.nv, **meta)


def load_gps(path, alg=None):
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    if alg is None:
        alg = RAlg(int(d['nv']), int(d['n']))
    return [GP(alg, d['h'][i], d['l'][i], d['er'][i]) for i in range(len(d['h']))], d
