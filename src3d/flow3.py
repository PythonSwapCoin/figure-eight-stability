"""Rigorous Taylor integration of the equal-mass three-body problem in space (G=m=1, centre of mass at rest) for families of initial
data that are power series in 7 scaled variables (class GP: polynomial + graded error bounds), see talg.py.

Unknowns: A=x2-x1, B=x3-x1, C=B-A, p2, p3 (p1=-p2-p3).  A'=2p2+p3, B'=p2+2p3, p2'=-A wA+C wC, p3'=-B wB-C wC, w=|r|^-3.
Time series of one step (t = h s):  D=r.r ,  w_k = -(1/(k D_0)) sum_{j=1..k} (k+j/2) D_j w_{k-j}   (from D w' = -3/2 D' w)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from fractions import Fraction as Fr
import numpy as np
from numba import get_num_threads
from talg import *
from rigor import GP, lincomb, dot, gconv, inverse, sqrt_pos, _approx_inv, U, up
import rigor, flowl
from flowl import invsqrt_pos


def neumann(g):
    """graded bound for sum_{j>=1} eta^j when eta has graded bound g (many terms, so that a large tail does not leak into low degrees)"""
    tot = up(g.sum()); assert tot < 0.5, tot
    s = g.copy(); p = g.copy()
    for _ in range(400):
        p = gconv(p, g); s = up(s + p)
        if p.sum() < 1e-60: break
    return up(s + up(p.sum()) * tot / (1 - tot) * 2)


rigor.neumann = flowl.neumann = neumann                                                   # used by inverse, sqrt_pos, invsqrt_pos

ODD = np.array([0, 0, 1] * 4)                     # parity of the components of A,B,p2,p3
REL = 2.0 ** -104


def dd_of(fr): hi = float(fr); return hi, float(fr - Fr(hi))


def strip(g): return GP(g.alg, g.h.copy(), g.l.copy())


class Lite:
    """a GP of known parity stored without its zero parts (saves memory)"""
    __slots__ = ('a', 'par', 'h', 'l', 'nu', 'er')

    def __init__(self, g, par): a = g.alg; s = slice(a.N0, a.size) if par else slice(0, a.N0); self.a, self.par, self.h, self.l, self.nu, self.er = a, par, g.h[s].copy(), g.l[a.low].copy(), g.nu, g.er

    def gp(self, err=True):
        a = self.a; h = np.zeros(a.size); l = np.zeros(a.size); h[slice(a.N0, a.size) if self.par else slice(0, a.N0)] = self.h; l[a.low] = self.l; e = self.er.copy() if err else np.zeros(a.n + 2)
        if err: e[:-1] += 2 * U * self.nu * (np.arange(a.n + 1) > a.D0)                            # the low parts of degree > D0 were dropped
        return GP(a, h, l, up(e) if err else e, self.nu.copy())


class Ser:
    """work space for the time series of one step: F[row, time order, position]; rows 0-8 the vectors A,B,C, 9-11 D=r.r, 12-14 w=|r|^-3"""

    def __init__(self, alg, K, nt=None):
        self.alg, self.K = alg, K; nt = nt or get_num_threads(); self.nt = nt; self.N = N = max(alg.N0, alg.size - alg.N0); nl = len(alg.low)
        self.F = np.zeros((15, K + 1, N)); self.L = np.zeros((15, K + 1, nl)); p = lambda v: 1 if v < 9 and v % 3 == 2 else 0; self.par = [p(v) for v in range(15)]
        self.PD = Plan(alg, [(3 * c + i, p(i), 3 * c + i, p(i), c, 1., True) for c in range(3) for i in range(3)])
        self.PW = Plan(alg, [(9 + c, 0, 12 + c, 0, c, 1., False) for c in range(3)])
        self.PF = Plan(alg, [(3 * c + i, p(i), 12 + c, 0, 3 * c + i, 1., False) for c in range(3) for i in range(3)]); self.work = Work(nt, K, 9, N)
        self.nu = np.zeros((15, K + 1, alg.n + 1)); self.er = np.zeros((15, K + 1, alg.n + 2))

    def put(self, v, k, g, par):
        a = self.alg; s = slice(a.N0, a.size) if par else slice(0, a.N0); m = s.stop - s.start; self.F[v, k, :m] = g.h[s]; self.L[v, k] = g.l[a.low]; self.nu[v, k] = g.nu; self.er[v, k] = g.er


def _conv(ser, P, k, j0=0, half=False):
    """target GPs of one pass at time order k, with error bounds"""
    a = ser.alg; o = ser.work.run(ser.F, P, a, k, j0, half); ol = np.zeros((P.ntg, len(a.low)))
    J = np.arange(j0, k + 1); m = len(J); ns = len(P.specs); va = np.repeat([s[0] for s in P.specs], m); vb = np.repeat([s[2] for s in P.specs], m); tg = np.repeat([s[4] for s in P.specs], m); ka = np.tile(J, ns); wt = (k + .5 * ka) if half else np.ones(len(ka))
    for (ia, pa, ib, pb, g, w, sym), low in zip(P.specs, P.low): tlow(o[g], ol[g], ser.F[ia], ser.L[ia], ser.F[ib], ser.L[ib], low, a.pos, a.lowof, k, j0, half, w)
    S, E, c = conv_bounds(ser.nu, ser.er, va, ka, vb, k - ka, wt, tg, P.ntg, a.n); N = (c + 4)[:, None] * a.maxpairs[None, :] + 32; d = np.arange(a.n + 1)[None, :]
    E[:, :-1] += np.where(d <= a.D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U) * S; E = up(E); out = []
    for g in range(P.ntg):
        h = np.zeros(a.size); l = np.zeros(a.size)
        if P.pt[g]: h[a.N0:] = o[g][:a.size - a.N0]
        else: h[:a.N0] = o[g][:a.N0]
        l[a.low] = ol[g]; fixlow(h, l, a.low); out.append(GP(a, h, l, E[g]))
    return out


def series(ser, X, h, keep=0, log=None):
    """time series from the state X (12 GPs).  Returns dict with the sum at s=1, norms per order, scalar parts and (keep>0) the
    coefficients of order < keep of the 12 components"""
    alg, K = ser.alg, ser.K; n = alg.n; A, B, p2, p3 = X[0:3], X[3:6], X[6:9], X[9:12]; r = list(A) + list(B) + [B[i] - A[i] for i in range(3)]; p = list(p2) + list(p3)
    D0 = [dot([(1, r[3 * c + i], r[3 * c + i]) for i in range(3)]) for c in range(3)]; u0 = [invsqrt_pos(d) for d in D0]; q0 = [u * u for u in u0]; w = [q * u for q, u in zip(q0, u0)]
    nr = np.zeros((9, K + 1)); np_ = np.zeros((6, K + 1)); nD = np.zeros((3, K + 1)); nw = np.zeros((3, K + 1)); xr = np.zeros((9, n + 2)); c0 = np.zeros((9, K + 1)); d0 = np.zeros((3, K + 1)); tot = lambda g: float(up(g.nu.sum() + g.er.sum())); xi = lambda g: up(g.er + np.append(np.append(0., g.nu[1:]), 0.))
    S = [g.copy() for g in list(r[:6]) + p]; kept = [[Lite(g, ODD[v])] for v, g in enumerate(list(r[:6]) + p)] if keep else None
    for k in range(K + 1):
        for v in range(9):
            ser.put(v, k, r[v], ser.par[v]); nr[v, k] = tot(r[v]); xr[v] += xi(r[v]); c0[v, k] = r[v].h[0] + r[v].l[0]
        for v in range(6): np_[v, k] = tot(p[v])
        if k:
            D = _conv(ser, ser.PD, k)
            for c in range(3): ser.put(9 + c, k, D[c], 0); nD[c, k] = tot(D[c]); d0[c, k] = D[c].h[0]
            Z = _conv(ser, ser.PW, k, 1, True); w = [(q0[c] * Z[c]).scale(*dd_of(Fr(-1, k)), REL) for c in range(3)]
        else:
            for c in range(3): nD[c, 0] = tot(D0[c]); d0[c, 0] = D0[c].h[0]
        for c in range(3): ser.put(12 + c, k, w[c], 0); nw[c, k] = tot(w[c])
        if k == K: break
        F = _conv(ser, ser.PF, k); c1 = dd_of(Fr(h) / (k + 1)); sc = lambda e: e.scale(*c1, REL)
        a2 = [sc(lincomb([(2, p[i]), (1, p[3 + i])])) for i in range(3)]; b2 = [sc(lincomb([(1, p[i]), (2, p[3 + i])])) for i in range(3)]
        p = [sc(F[6 + i] - F[i]) for i in range(3)] + [sc(lincomb([(-1, F[3 + i]), (-1, F[6 + i])])) for i in range(3)]; r = a2 + b2 + [b2[i] - a2[i] for i in range(3)]
        for v, g in enumerate(a2 + b2 + p):
            S[v] = S[v] + g
            if keep and k + 1 < keep: kept[v].append(Lite(g, ODD[v]))
    return dict(S=S, nr=nr, np=np_, nD=nD, nw=nw, xr=xr, c0=c0, d0=d0, q0=[g.norm() for g in q0], u0=[g.norm() for g in u0], kept=kept, h=h, K=K, X=X)


def _tc(a, b):
    """orders >K of the product of two sequences a_0..a_K,a_tail (norms)"""
    K = len(a) - 2; cb = np.cumsum(b[:-1][::-1])                                   # sum of the last m entries
    return up((sum(a[i] * cb[i - 1] for i in range(1, K + 1)) + a[-1] * b.sum() + a[:-1].sum() * b[-1]) * (1 + 1e-12))


def tails(Y, thetas=(1.1, 1.2, 1.35, 1.5, 1.75, 2., 2.5, 3., 4., 5.)):
    """(theta, E, damp): sum_{k>K} |v_k| theta^k <= E[v] for v = A,B (6), p2,p3 (6); induction on the order (see the paper)"""
    K = Y['K']; h = Y['h']; best = None
    for th in thetas:
        pw = np.array([float(Fr(float(th)) ** k) for k in range(K + 1)]) * UP; R = up(Y['nr'] * pw); P = up(Y['np'] * pw); D = up(Y['nD'] * pw); W = up(Y['nw'] * pw); j = np.arange(K + 1); fac = up(th * h / (K + 1)); ok = False
        lin = [Y['q0'][c] * float((D[c, 1:] * (1 + j[1:] / (2. * (K + 1)))).sum()) for c in range(3)]
        if max(lin) > .97: break
        # explicit part of the tail of D*w with the weights 1+j/(2(i+j)), i+j>K, j>=1
        ex = [sum(D[c, a] * (W[c, max(0, K + 1 - a):] * (1 + a / (2. * (a + np.arange(max(0, K + 1 - a), K + 1))))).sum() for a in range(1, K + 1)) * (1 + 1e-12) for c in range(3)]
        eR = np.zeros(6); eP = np.zeros(6)
        for it in range(200):
            eC = eR[:3] + eR[3:]; er = np.concatenate([eR, eC]); eD = [sum(_tc(np.append(R[3 * c + i], er[3 * c + i]), np.append(R[3 * c + i], er[3 * c + i])) for i in range(3)) for c in range(3)]; eW = []
            for c in range(3):
                a0 = Y['q0'][c] * (ex[c] + 1.5 * eD[c] * W[c].sum()); a1 = lin[c] + 1.5 * Y['q0'][c] * eD[c]
                eW.append(up(a0 / (1 - a1) * (1 + 1e-9)) if a1 < .98 else np.inf)
            if not np.all(np.isfinite(eW)): break
            fK = np.array([(R[v] * W[v // 3][::-1]).sum() + _tc(np.append(R[v], er[v]), np.append(W[v // 3], eW[v // 3])) for v in range(9)]) * (1 + 1e-12)          # orders >= K of r*w
            pK = P[:, K] + eP; nR = np.concatenate([2 * pK[:3] + pK[3:], pK[:3] + 2 * pK[3:]]) * fac; nP = np.concatenate([fK[:3] + fK[6:9], fK[3:6] + fK[6:9]]) * fac; nR = up(nR); nP = up(nP)
            if not (np.isfinite(nR).all() and np.isfinite(nP).all()) or max(nR.max(), nP.max()) > 1e8: break
            if np.all(nR <= eR) and np.all(nP <= eP): ok = True; break
            eR = np.maximum(eR, nR * 1.05); eP = np.maximum(eP, nP * 1.05)
        if ok:
            E = np.concatenate([eR, eP]); val = E.max() * float(th) ** -(K + 1)
            if best is None or val < best[3]: best = (float(th), E, up(float(Fr(float(th)) ** -(K + 1))), val)
    assert best is not None, 'no tail bound: reduce the step'
    return best


def at_one(Y, E, damp):
    out = []
    for v in range(12): g = Y['S'][v]; out.append(GP(g.alg, g.h, g.l, up(g.er + E[v] * damp), g.nu))
    return out


def variational(Y, E, damp, ebar):
    """M0 (12x12) and Eb with |DPhi - M0| <= Eb (entrywise, algebra norm) on the tube of deviations with initial size ebar"""
    K, h = Y['K'], Y['h']; tail = E * damp; r0 = Y['c0']; N = 12; I = np.eye(3)
    # reference Jacobian along the centre polynomial r0(s): u~ = truncated series of (r0.r0)^(-1/2); all truncations are measured in the l1 norm in s
    cv = lambda a, b: np.convolve(a, b); l1 = lambda a: float(np.abs(a).sum()); d = [sum(cv(r0[3 * c + i], r0[3 * c + i]) for i in range(3)) for c in range(3)]; u = np.zeros((3, K + 1)); G = []; dG = []; U0 = []; S1 = np.arange(K + 1)
    m = 400; s = (np.arange(m) + .5) / m; val = np.array([np.polyval(r0[v][::-1], s) for v in range(9)]); lip = np.abs(r0) @ S1 / (2 * m); R0 = (np.abs(val).max(axis=1) + lip) * (1 + 1e-9)
    for c in range(3):
        dm = float((val[3 * c:3 * c + 3] ** 2).sum(axis=0).min()) - 2 * float((R0[3 * c:3 * c + 3] * lip[3 * c:3 * c + 3]).sum()); assert dm > 0; U0.append(dm ** -.5 * (1 + 1e-9))
        u[c, 0] = d[c][0] ** -.5
        for k in range(1, K + 1): u[c, k] = -sum((k - j / 2) * d[c][j] * u[c, k - j] for j in range(1, k + 1)) / (k * d[c][0])
        eta = -cv(cv(u[c], u[c]), d[c]); eta[0] += 1; e = l1(eta) + 1e-14 * l1(u[c]) ** 2 * l1(d[c]); assert e < .1; du = l1(u[c]) * e; un = l1(u[c]) + du                    # |u - u~| <= |u~| ((1-e)^(-1/2)-1) <= |u~| e
        u2 = cv(u[c], u[c]); u3 = cv(u2, u[c]); u5 = cv(u3, u2); g = np.zeros((K + 1, 3, 3)); dg = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                f = -3 * cv(u5, cv(r0[3 * c + a], r0[3 * c + b]))
                if a == b: f[:len(u3)] += u3
                g[:, a, b] = f[:K + 1]; dg[a, b] = l1(f[K + 1:]) + 3 * un ** 2 * du + 15 * un ** 4 * du * l1(r0[3 * c + a]) * l1(r0[3 * c + b]) + 1e-13 * (un ** 3 + 3 * un ** 5 * l1(r0[3 * c + a]) * l1(r0[3 * c + b]))
        G.append(g); dG.append(dg)
    A0 = np.zeros((K + 1, N, N)); A0[0, 0:3, 6:9] = 2 * I; A0[0, 0:3, 9:12] = I; A0[0, 3:6, 6:9] = I; A0[0, 3:6, 9:12] = 2 * I
    A0[:, 6:9, 0:3] = -G[0] - G[2]; A0[:, 6:9, 3:6] = G[2]; A0[:, 9:12, 0:3] = G[2]; A0[:, 9:12, 3:6] = -G[1] - G[2]
    Z = np.zeros((K + 1, N, N)); Z[0] = np.eye(N)
    for k in range(K): Z[k + 1] = h / (k + 1) * np.einsum('iab,ibc->ac', A0[:k + 1], Z[k::-1])
    absY = np.abs(Z).sum(axis=0); hA = h * np.abs(A0).sum(axis=0) * (1 + 1e-9); aA = np.abs(A0); cum = np.cumsum(np.abs(Z)[::-1], axis=0)[::-1]; tr = np.zeros((N, N))
    for i in range(K + 1): tr += aA[i] @ cum[K - i]                                    # defect of the truncated series Z: orders >= K of A0 Z
    tr = h * tr / (K + 1) + 1e-12 * hA @ absY; M0 = Z.sum(axis=0)
    n = ebar.shape[1] - 2; dev = up(absY @ ebar) * 2 + 1e-300; xr = Y['xr'].copy(); xr[:, 0] += 1e-15 * np.abs(r0).sum(axis=1); tl = np.repeat(tail[:6, None], n + 2, 1); ex0 = np.zeros((n + 2, N, N)); ex0[0] = np.eye(N)
    for it in range(60):
        rho = np.concatenate([xr[:6] + tl + dev[:6], xr[6:] + tl[:3] + tl[3:] + dev[:3] + dev[3:6]]) * (1 + 1e-9); Dm = np.zeros((n + 2, N, N))
        for c in range(3):
            om = sum(2 * R0[3 * c + i] * rho[3 * c + i] + gconv(rho[3 * c + i], rho[3 * c + i]) for i in range(3)); z = up(U0[c] ** 2 * om * (1 + 1e-9))
            if z.sum() >= .7: return None
            d3 = up(U0[c] ** 3 * gbinom(z, 1.5) * (1 + 1e-9)); d5 = up(U0[c] ** 5 * gbinom(z, 2.5) * (1 + 1e-9)); dl = np.zeros((n + 2, 3, 3)); dl[0] += dG[c]
            for a in range(3):
                for b in range(3):
                    ra, rb = rho[3 * c + a], rho[3 * c + b]; Ra, Rb = R0[3 * c + a], R0[3 * c + b]; m2 = Ra * rb + ra * Rb + gconv(ra, rb); full = m2.copy(); full[0] += Ra * Rb
                    dl[:, a, b] += 3 * (gconv(d5, full) + U0[c] ** 5 * m2) + (d3 if a == b else 0)
            i, j = [(0, 0), (3, 3), (0, 0)][c]
            if c < 2: Dm[:, 6 + i:9 + i, j:j + 3] += dl
            else:
                for i in (0, 3):
                    for j in (0, 3): Dm[:, 6 + i:9 + i, j:j + 3] += dl
        Dm = up(Dm * (1 + 1e-9)); Q = h * Dm; Q[0] += hA; ex = ex0.copy(); term = ex0.copy(); qn = Q.sum(axis=0).sum(axis=1).max()
        for j in range(1, 200):
            term = gmat(term, Q) / j; ex = ex + term
            if term.max() < 1e-40 and j > 2 * qn: break
        ex = ex * (1 + 1e-9) + 1e-38; R_ = h * (Dm @ absY); R_[0] += tr; Eb = up(gmat(ex, R_) * (1 + 1e-9)); F_ = Eb.copy(); F_[0] += absY; new = up(gvec(F_, ebar) * (1 + 1e-9))
        if np.all(new <= dev): return M0, Eb, dev
        dev = np.maximum(dev, new * 1.1)
        if not np.all(np.isfinite(dev)) or dev.max() > 1e2: return None
    return None


def gbinom(z, p):
    """graded bound of (1-z)^(-p) - 1 (all Taylor coefficients are positive)"""
    t = z.copy(); c = p; s = c * t; zt = float(z.sum()); m = 1
    while m < 400:
        t = gconv(t, z); m += 1; c *= (p + m - 1) / m; s = s + c * t
        if c * zt ** m < 1e-45: break
    return up(s + 4 * c * zt ** m * m / (1 - zt)) * (1 + 1e-9)


def gmat(A, B):
    """product of graded matrices (first index = degree, last = everything above n)"""
    m = len(A); C = np.zeros((m,) + (A.shape[1], B.shape[2])); cb = np.cumsum(B[::-1], axis=0)[::-1]                    # cb[i] = sum_{j>=i} B[j]
    for i in range(m - 1):
        C[i:m - 1] += A[i] @ B[:m - 1 - i]; C[m - 1] += A[i] @ cb[m - 1 - i]
    C[m - 1] += A[m - 1] @ cb[0]; return up(C * (1 + 1e-13))


def gvec(A, e):
    return gmat(A, e.T[:, :, None])[:, :, 0].T


def propagate(ser, S, hs, log=print):
    """Lohner's method: state = x + B eps, B orthogonal, eps in the algebra with graded bounds"""
    alg = ser.alg; n = alg.n; x = [strip(g) for g in S]; eps = np.array([g.er for g in S]); B = np.eye(12); t = Fr(0)
    for i, h in enumerate(hs):
        t0 = time.time(); Y = series(ser, x, h); th, E, damp, val = tails(Y); ebar = up(np.abs(B) @ eps * (1 + 1e-12)); V = variational(Y, E, damp, ebar); assert V is not None, 'variational bound failed'
        M0, Eb, dev = V; X1 = at_one(Y, E, damp); loc = np.array([g.er for g in X1]); A = M0 @ B; w = eps[:, -1] + 1e-300; w = w / w.max(); As = A * w; o = np.argsort(-np.linalg.norm(As, axis=0)); B1 = np.linalg.qr(As[:, o])[0]; Nn = B1.T
        res = np.abs(Nn @ B1 - np.eye(12)).sum(axis=1).max() + 1e-13; assert res < 1e-6; fix = np.eye(12) + 2 * res * np.ones((12, 12)); aN = fix @ np.abs(Nn) * (1 + 1e-14)
        Rm = fix @ (np.abs(Nn @ A) + 1e-14 * (np.abs(Nn) @ (np.abs(M0) @ np.abs(B)))) * (1 + 1e-14); eps = up(Rm @ eps * (1 + 1e-12) + aN @ gvec(Eb, ebar) * (1 + 1e-12) + aN @ loc)
        x = [strip(g) for g in X1]; B = B1; t += Fr(h); aB = np.abs(B)
        log('step %2d t=%.4f h=%.4f theta=%.1f tail=%.1e  err1=%.1e err3=%.1e err_n=%.1e tail_n=%.1e  Eb=%.1e  loc_n=%.1e  [%.1f s]' % (i, float(t), h, th, val, (aB @ eps[:, 1]).max(), (aB @ eps[:, min(3, eps.shape[1] - 1)]).max(), (aB @ eps[:, -2]).max(), (aB @ eps[:, -1]).max(), Eb.sum(axis=0).sum(axis=1).max(), loc[:, -1].max(), time.time() - t0))
    er = up(np.abs(B) @ eps * (1 + 1e-12)); return [GP(alg, g.h, g.l, up(g.er + er[j])) for j, g in enumerate(x)], t


def choose_steps(X, T, K, target, hmax=.12, n=2):
    """step sizes from a cheap low-order run (only a heuristic; every step is validated in the real run)"""
    alg = X[0].alg; ser = Ser(alg, K, 2); S = [strip(g) for g in X]; t = Fr(0); hs = []; h = .04; Q = 2 ** 20
    while True:
        left = float(Fr(T) - t)
        if left < 2e-3: break
        h = min(h, hmax, left); h = round(h * Q) / Q if h < left else left
        if left > h > left / 2: h = round(left / 2 * Q) / Q
        try: Y = series(ser, S, h); th, E, damp, val = tails(Y)
        except AssertionError: h *= .8; continue
        if val > target: h *= max(.7, (target / val) ** (1 / (K + 1)) * .98); continue
        S = [strip(g) for g in at_one(Y, E, damp)]; t += Fr(h); hs.append(h); h *= min(1.4, (target / val) ** (1 / (K + 1)) * .98)
    return hs


# ------------------------------------------------ section coordinates
def powers(t, m):
    out = [GP.const(t.alg, 1.0), t]
    while len(out) <= m: out.append(out[-1] * t)
    return out


def crossing(ser, S, h=.125, log=print):
    """state at the zero of sigma = (A x B).(C x p1), C=B-A, p1=-p2-p3, near the start time, as functions of the parameters; (S has error bounds)"""
    alg, K = ser.alg, ser.K; n = alg.n; assert K >= n + 2; Y = series(ser, S, h, keep=n + 1); th, E, damp, val = tails(Y); kept = Y['kept']; REL_ = 2.0 ** -104
    V = lambda x: (x[0:3], x[3:6], x[6:9], x[9:12])

    def cr(a, b): return [dot([(1, a[1], b[2]), (-1, a[2], b[1])]), dot([(1, a[2], b[0]), (-1, a[0], b[2])]), dot([(1, a[0], b[1]), (-1, a[1], b[0])])]

    def sig(x, dx=None):
        A, B, p, q = V(x); C = [B[i] - A[i] for i in range(3)]; p1 = [-(p[i] + q[i]) for i in range(3)]; N_ = cr(A, B); M = cr(C, p1); s = dot([(1, N_[i], M[i]) for i in range(3)])
        if dx is None: return s
        a, b, u, v = V(dx); c = [b[i] - a[i] for i in range(3)]; w1 = [-(u[i] + v[i]) for i in range(3)]; dN = [f + g for f, g in zip(cr(a, B), cr(A, b))]; dM = [f + g for f, g in zip(cr(c, p1), cr(C, w1))]
        return s, dot([(1, dN[i], M[i]) for i in range(3)] + [(1, N_[i], dM[i]) for i in range(3)])

    def comb(T, co, err, wk=None): return dot([(1, (co[k].gp(err) if wk is None else co[k].gp(err).scale(float(k), 0., 0.)), T[k - (wk is not None)]) for k in range(wk is not None, len(co))])
    # derivative with respect to the scaled time: A',B' from p (times h), p' from the series
    hh = dd_of(Fr(h))

    def ev(tau, err):
        T = powers(tau, n); x = [comb(T, kept[v], err) for v in range(12)]
        p = x[6:]; return x, [lincomb([(2, p[i]), (1, p[3 + i])]).scale(*hh, REL_) for i in range(3)] + [lincomb([(1, p[i]), (2, p[3 + i])]).scale(*hh, REL_) for i in range(3)] + [comb(T, kept[v], err, 1) for v in range(6, 12)]
    tau = GP(alg); it = 0; d1 = None
    while True:                                                                        # Newton (approximate)
        x, dx = ev(tau, False); s, ds = sig(x, dx)
        if d1 is None: d1 = strip(_approx_inv(alg, ds))
        new = strip(tau - strip(s) * d1); d = float(np.abs(new.h - tau.h).sum()); tau = new; it += 1
        if it % 3 == 0: d1 = strip(_approx_inv(alg, ds))
        if d < 1e-17 * max(tau.norm(), 1e-3) or it > n + 6: break
    x, dx = ev(tau, True); tb = tau.bar(); tn = float(up(tb.sum())); nk = np.concatenate([Y['nr'][:6], Y['np']]); g = tb.copy()
    for _ in range(n): gn = g; g = gconv(g, tb)                                        # graded bounds of tau^n and tau^(n+1)
    assert th >= (K + 2) / K and K > 20                                                # then j(j-1) th^-j decreases for j>K: the tails may be counted at order K+1
    low = float(g[:-1].sum()); k = np.arange(K + 1); hi = k > n; assert tn < .9
    for v in range(12):
        a = float((nk[v, hi] * tn ** (k[hi] - n - 1)).sum() + E[v] * damp); x[v].er = up(x[v].er + np.append(np.full(n + 1, low * a), a * tn ** (n + 1)))
        b = float((nk[v, hi] * k[hi] * tn ** (k[hi] - n - 1.)).sum() + E[v] * damp * (K + 1)); dx[v].er = up(dx[v].er + b * np.append(np.cumsum(gn[:-1]), tn ** n))
    f, fp = sig(x, dx); vi = _approx_inv(alg, fp)
    # second derivative bound from norm series (tails counted at order K+1)
    ns = np.c_[nk, E * damp]; ab = [ns[i] for i in range(12)]; cN = [np.append(Y['nr'][6 + i], E[i] * damp + E[3 + i] * damp) for i in range(3)]; p1 = [ab[6 + i] + ab[9 + i] for i in range(3)]; cv = np.convolve
    Nn = [cv(ab[(i + 1) % 3], ab[3 + (i + 2) % 3]) + cv(ab[(i + 2) % 3], ab[3 + (i + 1) % 3]) for i in range(3)]; Mn = [cv(cN[(i + 1) % 3], p1[(i + 2) % 3]) + cv(cN[(i + 2) % 3], p1[(i + 1) % 3]) for i in range(3)]; ph = sum(cv(a, b) for a, b in zip(Nn, Mn)); j = np.arange(len(ph)); M2 = up((j * (j - 1) / 2 * ph).sum() * (1 + 1e-9))
    b0 = (vi * f).bar(); b1 = (GP.const(alg, 1.0) - vi * fp).bar(); bv = vi.bar(); TT = lambda g: up(b0 + gconv(b1, g) + gconv(bv, up(M2 * np.cumsum(gconv(g, g))))); G = b0 * 1.5
    for _ in range(60):
        N_ = TT(G)
        if np.all(N_ <= G): break
        G = np.maximum(G, N_ * 1.05)
    else: raise AssertionError('crossing not validated')
    gt = up(G.sum()); kap = up(b1.sum() + 2 * bv.sum() * M2 * gt); assert kap < .9 and tn + gt < 1, (kap, tn, gt); cg = up(np.cumsum(G)); out = []
    for v in range(12):
        lip = float((k * nk[v]).sum() + E[v] * damp * (K + 1)); out.append(GP(alg, x[v].h, x[v].l, up(x[v].er + lip * cg * (1 + 1e-9)), x[v].nu))
    log('crossing: |tau|=%.3f (h=%.3f) tau(0)=%.1e contraction %.1e shift %.1e..%.1e  newton steps %d' % (tn, h, tau.h[0], kap, G[0], G[-1], it))
    crossing.time = (tau, up(G))                                                       # scaled crossing time and graded bounds of its error (used by step_time.py)
    return out, float(tau.h[0]) * h


class Frame:
    """numbers that define the coordinates: X0, T (planar frame), c (shift with the vertical spin), V (axes of the horizontal spin), scales"""

    def __init__(self, X0, T, E, c=None, V=None, sc=2. ** -8, scl=2. ** -9):
        from mpmath import mp, mpf, matrix; mp.prec = 220; self.mp = mp; m = lambda p: mpf(float(p[0])) + mpf(float(p[1])); self.E = float(E); self.sc, self.scl = sc, scl
        sp = lambda x: (float(x), float(x - mpf(float(x)))); self.sp = sp; self.X = [m(X0[i]) for i in range(4)]; self.T = matrix([[m(T[i][j]) for j in range(4)] for i in range(4)]); c = [mpf(0)] * 4 if c is None else c; self.c = [mpf(sp(x)[0]) + mpf(sp(x)[1]) for x in c]
        V = matrix([[1, 0], [0, 1]]) if V is None else V; Q1, Q2, P1, P2 = self.X; r = Q2 / Q1; a = 1 - r + r * r; self.s0 = mp.sqrt(-(P1 * P1 + P2 * P2 + P1 * P2 - (mpf(self.E) + 1 / Q1 + 1 / Q2 + 1 / (Q1 - Q2))) / a); s0 = self.s0; self.V = V
        W = matrix([[-V[0, j] / s0 for j in range(2)], [(-V[0, j] / s0 * P2 - V[1, j]) / Q1 for j in range(2)]]); rd = lambda A: matrix([[mpf(sp(A[i, j])[0]) + mpf(sp(A[i, j])[1]) for j in range(A.cols)] for i in range(A.rows)]); self.W = rd(W); self.Ti = rd(self.T ** -1); self.Wi = rd(self.W ** -1)
        self.dT = float(max(sum(abs(x) for x in (self.Ti * self.T - mp.eye(4))[i, :]) for i in range(4))) * 1.01 + 1e-60; self.dW = float(max(sum(abs(x) for x in (self.Wi * self.W - mp.eye(2))[i, :]) for i in range(2))) * 1.01 + 1e-60

    def lin(self, alg, const, coef, err=0.):
        """const + sum coef_i * (scaled variable i), coef: 7 mpf"""
        g = GP(alg); g.h[0], g.l[0] = self.sp(const)
        for i in range(7):
            if alg.n and coef[i] != 0: j = alg.unit(i); g.h[j], g.l[j] = self.sp(coef[i])
        g = GP(alg, g.h, g.l); g.er = up(g.er + 2.0 ** -106 * np.append(g.nu, 0)); return g


def start(alg, fr):
    """the state on the section as function of the scaled variables (e1,e2,e3; x1,x2,y1,y2); also the angular momentum"""
    from mpmath import mpf; sc, sl = mpf(fr.sc), mpf(fr.scl); z = mpf(0); Tc = [sum(fr.T[i, j] * fr.c[j] for j in range(4)) for i in range(4)]
    Q = [fr.lin(alg, fr.X[i], [z, z, Tc[i] * sl] + [fr.T[i, j] * sc for j in range(4)]) for i in range(4)]; b3, q3 = [fr.lin(alg, z, [fr.W[i, 0] * sl, fr.W[i, 1] * sl, z] + [z] * 4) for i in range(2)]; l3 = fr.lin(alg, z, [z, z, sl] + [z] * 4)
    Q1, Q2, P1, P2 = Q; one = GP.const(alg, 1.); i1 = inverse(Q1); rho = Q2 * i1; be = l3 * i1; q12 = Q2 - Q1; uB = invsqrt_pos(dot([(1, Q2, Q2), (1, b3, b3)])); uC = invsqrt_pos(dot([(1, q12, q12), (1, b3, b3)]))
    a = one - rho + rho * rho; bh = lincomb([(.5, be), (-1, be * rho)]); c = dot([(1, be, be), (1, P1, P1), (1, P2, P2), (1, P1, P2), (1, q3, q3)]) - (GP.const(alg, fr.E) + i1 + uB + uC); s = (sqrt_pos(dot([(1, bh, bh), (-1, a, c)])) - bh) * inverse(a)
    q2 = be - rho * s; o = GP(alg); L = [-(b3 * s), dot([(1, b3, P2), (-1, Q1, q3)]), l3]; return [Q1, o, o.copy(), Q2, o.copy(), b3, P1, q2, q3, P2, s, o.copy()], L


def finish(S, L, fr, lam=None):
    """scaled section coordinates (order e1,e2,e3,x1,x2,y1,y2) of the state S at the crossing, bodies relabelled (1,2,3)->(2,3,1)"""
    from mpmath import mpf; alg = S[0].alg; A, B, p, q = S[0:3], S[3:6], S[6:9], S[9:12]; An = [B[i] - A[i] for i in range(3)]; Bn = [-x for x in A]; p2n = q; p3n = [-(p[i] + q[i]) for i in range(3)]; d = lambda a, b: dot([(1, a[i], b[i]) for i in range(3)])
    M = [dot([(1, An[(i + 1) % 3], p3n[(i + 2) % 3]), (-1, An[(i + 2) % 3], p3n[(i + 1) % 3])]) for i in range(3)]; aa = d(An, An); iA = invsqrt_pos(aa); iM = invsqrt_pos(d(M, M)); Y = [aa * iA, d(Bn, An) * iA, d(p2n, An) * iA, d(p3n, An) * iA]; b3, q3, l3 = d(Bn, M) * iM, d(p2n, M) * iM, d(L, M) * iM
    if lam is not None: si = invsqrt_pos(lam); Y = [Y[0] * lam, Y[1] * lam, Y[2] * si, Y[3] * si]; b3, q3, l3 = b3 * lam, q3 * si, l3 * (lam * si)              # rescaling to the energy fr.E
    sp = fr.sp; sc, sl = mpf(fr.sc), mpf(fr.scl); Y = [Y[i] - GP.const(alg, *sp(fr.X[i]), 2.0 ** -106 * abs(float(fr.X[i]))) for i in range(4)]; R_ = 2.0 ** -100
    z = [lincomb([(1, Y[j].scale(*sp(fr.Ti[i, j] / sc), R_)) for j in range(4)] + [(-1, l3.scale(*sp(fr.c[i] / sc), R_))]) for i in range(4)]; e = [lincomb([(1, b3.scale(*sp(fr.Wi[i, 0] / sl), R_)), (1, q3.scale(*sp(fr.Wi[i, 1] / sl), R_))]) for i in range(2)] + [l3.scale(*sp(1 / sl), R_)]
    cl = float(max(abs(x) for x in fr.c) / sc) * 1.01 * l3.bar()                           # Ti (Y - X0) = sc (z + c l3 / sc)
    for v, dd, add in ((z, fr.dT, cl), (e[:2], fr.dW, 0.)):                                # Ti T is not exactly 1
        b = np.max([g.bar() for g in v], axis=0) + add
        for g in v: g.er = up(g.er + 2 * dd * b)
    return e + z


def gmap(alg, fr, hs, K, log=print, ser=None, hc=.125):
    t0 = time.time(); S, L = start(alg, fr); log('start: norm %.3f  err %.1e tail %.1e' % (max(g.norm() for g in S), max(g.er[0] for g in S), max(g.er[-1] for g in S))); ser = ser or Ser(alg, K); S, t = propagate(ser, S, hs, log); S, dt = crossing(ser, S, hc, log); G = finish(S, L, fr); log('map ready, time %.1f s; crossing time %.15f' % (time.time() - t0, float(t) + dt)); return G, float(t) + dt
