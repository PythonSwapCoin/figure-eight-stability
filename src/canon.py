"""From enclosures of a return map in approximate local coordinates to an enclosure of the EXACT map in EXACT canonical
coordinates (fixed point 0, linear part an exact rotation).  Replaces exactify.py.

Input  p   : 4 GPs (dd polynomial + graded errors + tail) for the map in the frame T~ centred at X0 (scaled radius 1 = sc)
       jet : optional result of jets.py (5-jet at the exact fixed point in the same frame T~), replaces degrees 1..5
Lemma (exact coordinates): if the exact linear part M satisfies |M-R(alpha~)|<=eta/2 (max row sum), eta<=g/8,
|T~^t J T~ - J|<=eps_T, then there is a real S with S^-1 M S = R(alpha), T~S symplectic, |S-1|<=25(eta/g+eps_T),
|alpha-alpha~|<=eta/4.   g = min distance of the four multipliers.
New variable: x = x* + s S xi ,  s=1-2^-7 : the shrinking keeps x in the unit polydisc, so that the tail stays controlled."""
import math
import numpy as np
from mpmath import mp, mpf, matrix
from rigor import *

mp.prec = 220
SHRINK = 1 - 2.0 ** -7
J4 = matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
rows = lambda A: float(max(sum(abs(A[i, j]) for j in range(A.cols)) for i in range(A.rows))) * (1 + 1e-12)


def canonical(p, T, sc, jet=None, log=print):
    alg = p[0].alg; n = alg.n
    ix = [alg.index[tuple(int(a == i) for a in range(4))] for i in range(4)]
    H = [q.h.copy() for q in p]; L = [q.l.copy() for q in p]; er = [q.er.copy() for q in p]
    Tm = matrix(4, 4)
    for i in range(4):
        for j in range(4):
            Tm[i, j] = mpf(T[i][j][0]) + mpf(T[i][j][1])
    info = {}
    if jet is not None:
        from jets import EXPS, DEG
        assert np.array_equal(np.array(jet['T0'], float), np.array(T, float)), 'different frames'
        r = mpf(sc) * mpf(2) ** jet['se']; worst = 0.
        shift = max(abs(mpf(x)) for x in jet['shift']) + mpf(jet['delta'])
        xs = float(rows(Tm ** -1) * shift / sc) * (1 + 1e-9); b = np.max([q.bar() for q in p], axis=0)
        for i in range(4):
            d5 = np.zeros(6)
            for j, e in enumerate(EXPS):
                k = DEG[j]; t = alg.index[e]
                a = mpf(jet['c'][i][j]) * mpf(2) ** -jet['P'] * r ** (k - 1) if k else mpf(0)
                d5[k] += float(abs(a - mpf(float(H[i][t])) - mpf(float(L[i][t]))))
                H[i][t] = float(a); L[i][t] = float(a - mpf(float(a)))
            for k in range(1, 6):
                # consistency of the two independent computations (the dd map is centred at X0, shift xs)
                worst = max(worst, d5[k] / (er[i][k] + 4 * (n + 2) * xs * b[k + 1:].max()))
                nu = float(sum(abs(H[i][alg.deg == k])))
                er[i][k] = up(float(mpf(jet['e'][i]) * r ** (k - 1)) * (1 + 1e-9) + 2.0 ** -100 * nu)
            er[i][0] = 0.0
        info['agreement'] = worst; assert worst <= 1, 'the two integrators disagree: %g' % worst
    q = [GP(alg, H[i], L[i], er[i]) for i in range(4)]
    A = matrix(4, 4)
    for i in range(4):
        for j in range(4):
            A[i, j] = mpf(float(H[i][ix[j]])) + mpf(float(L[i][ix[j]]))
    al = [mp.atan2((A[2 + j, j] - A[j, 2 + j]) / 2, (A[j, j] + A[2 + j, 2 + j]) / 2) / (2 * mp.pi) for j in range(2)]
    c = [mp.cospi(2 * a) for a in al]; s = [mp.sinpi(2 * a) for a in al]; R = matrix(4, 4)
    for j in range(2):
        R[j, j] = c[j]; R[j, 2 + j] = -s[j]; R[2 + j, j] = s[j]; R[2 + j, 2 + j] = c[j]
    lam = [mp.expjpi(2 * a) for a in al]; lam += [mp.conj(x) for x in lam]
    g = float(min(abs(lam[i] - lam[j]) for i in range(4) for j in range(i))) * (1 - 1e-12)
    g1 = float(min(abs(x - 1) for x in lam)) * (1 - 1e-12)
    b = np.max([x.bar() for x in q], axis=0); e1 = max(x.er[1] for x in q); dA = rows(A - R)
    k = np.arange(n + 2.0)
    if jet is None:                                       # fixed point near 0
        xs = up(8 * float(b[0]) / g1)
        assert xs * (k * b).sum() * 4 < g1 / 100 and dA + e1 < g1 / 100
        lin = dA + e1 + 4 * xs * (k * b).sum()
    else:
        lin = dA + e1
    eta = up(2 * lin); eT = up(4 * float(max(abs(x) for x in Tm.T * J4 * Tm - J4)) * (1 + 1e-12))
    assert eta < g / 8 and eT < 1e-6
    sig = up(25 * (eta / g + eT)); dal = up(eta / 4); s = SHRINK
    assert sig < 1e-3 and xs < 1e-6 and s * (1 + sig) + xs < 1
    out = []
    for i in range(4):
        e = np.zeros(n + 2); f = s * (1 + sig); bb = b; t = b[n + 1]
        for d in range(1, n + 1):
            ch = f ** d * bb[d] - s ** d * bb[d] + sum(math.comb(m, d) * xs ** (m - d) * f ** d * bb[m] for m in range(d + 1, n + 1)) + math.comb(n + 1, d) * xs ** (n + 1 - d) * f ** d * t
            e[d] = (s ** d * q[i].er[d] + ch * (1 + 1e-9) + 4 * sig * (s ** d * bb[d] + ch)) / s
        e[n + 1] = (1 + 4 * sig) * t * (f + xs) ** (n + 1) / s
        pw = np.append(s ** alg.deg.astype(float), 0)[:-1] / s
        gi = q[i]; h = gi.h * pw; l = gi.l * pw           # s^d/s : relative rounding 2^-50 on plain products
        e[:n + 1] += 2.0 ** -48 * np.bincount(alg.deg, weights=np.abs(h), minlength=n + 1)
        # low degrees in full precision
        for t_ in np.nonzero(alg.deg <= 6)[0]:
            v = (mpf(float(gi.h[t_])) + mpf(float(gi.l[t_]))) * mpf(s) ** (int(alg.deg[t_]) - 1)
            h[t_] = float(v); l[t_] = float(v - mpf(float(v)))
        for d in range(1, 7):
            if d <= n:
                e[d] -= 2.0 ** -48 * np.abs(h[alg.deg == d]).sum() * (1 - 1e-9) - 2.0 ** -100 * np.abs(h[alg.deg == d]).sum(); e[d] = max(e[d], 0) + 1e-32 * np.abs(h[alg.deg == d]).sum()
        h[0] = l[0] = 0.0
        for j in range(4):
            v = R[i, j]; h[ix[j]] = float(v); l[ix[j]] = float(v - mpf(float(v)))
        e[1] = 4 * math.pi * dal + 1e-30; e[0] = 0.0
        out.append(GP(alg, h, l, up(e))); out[-1].er[0] = 0.0
    info.update(xs=xs, sig=sig, eT=eT, eta=eta)
    log('rotation numbers', [mp.nstr(a, 25) for a in al], '+- %.1e' % dal, '| shift %.1e | |S-1| %.1e | sympl. defect %.1e' % (xs, sig, eT), '| agreement of the two integrators (<=1): %.2e' % info['agreement'] if jet else '')
    return out, al, dal, sc * s, info
