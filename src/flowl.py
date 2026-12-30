"""Lohner-type version of the rigorous flow: the accumulated error is stored as  e = B eps  with B an
orthogonal matrix adapted to the flow, so that it is not amplified by absolute values at every step.

The frames are re-orthogonalised at every step (Lohner's QR method).
exact state  x = x~ + B eps,   x~: 8 polynomials (A,B,p2,p3), eps_j: elements of the Banach algebra with
graded bounds eps[j,d].  One step:  x(h; x~) in y~ +- loc  (series + a-priori tails), and
    x(h; x~+e) - x(h; x~) = Dphi(tube) e ,   |Dphi - M0| <= Eb  (entrywise, algebra norm).
"""
import numpy as np
from flowr import *
from rigor import _approx_inv

ST = [AX, AY, BX, BY, P2X, P2Y, P3X, P3Y]


def invsqrt_pos(q):
    alg = q.alg
    q0 = GP(alg, q.h, q.l)
    x = GP.const(alg, q.h[0] ** -0.5)
    three = GP.const(alg, 3.0)
    for _ in range(int(np.ceil(np.log2(alg.n + 1))) + 3):
        x = x * (three - q0 * (x * x))
        x = GP(alg, x.h * .5, x.l * .5)
    eta = GP.const(alg, 1.0) - q * (x * x)
    d = gconv(x.bar(), neumann(eta.bar()))
    return GP(alg, x.h, x.l, up(x.er + d))


def with_u(s8):
    A, B = (s8[0], s8[1]), (s8[2], s8[3]); C = (B[0] - A[0], B[1] - A[1])
    u = [invsqrt_pos(dot([(1, r[0], r[0]), (1, r[1], r[1])])) for r in (A, B, C)]
    return list(s8) + u


def _dg0(x, y, u):
    """time series (float arrays) of u^3(1-3u^2 r r^t) and l1 norms, for constant terms"""
    c = lambda a, b: np.convolve(a, b)[:len(x)]
    u2 = c(u, u); u3 = c(u2, u); u5 = c(u3, u2)
    xx, xy, yy = c(x, x), c(x, y), c(y, y)
    return np.array([[u3 - 3 * c(u5, xx), -3 * c(u5, xy)], [-3 * c(u5, xy), u3 - 3 * c(u5, yy)]])


def variational(X, h, m3, E, damp, ebar):
    """M0 (8x8 float) and Eb with |Dphi_h - M0| <= Eb on the tube {x~(t)+delta}, |delta| from initial errors ebar (8)"""
    K = X.K; m = float(m3)
    c0 = lambda v: X.H[v, :, 0] + X.L[v, :, 0]
    tail = E * damp                                             # bound of the omitted time orders at s=1 (all variables)
    xi = lambda v: float(up((X.NU[v, :, 1:].sum() + X.ER[v].sum()) + (tail[v] if v < 11 else 0)))
    full = lambda v: float(up(X.NU[v].sum() + X.ER[v].sum() + (tail[v] if v < 11 else 0)))
    rs = [(AX, AY), (BX, BY), (CX, CY)]
    G0 = [_dg0(c0(rs[c][0]), c0(rs[c][1]), c0(UA + c)) for c in range(3)]
    # A0(t) blocks
    A0 = np.zeros((K + 1, 8, 8)); I = np.eye(2)
    A0[0, 0:2, 4:6] = 2 * I; A0[0, 0:2, 6:8] = I; A0[0, 2:4, 4:6] = I; A0[0, 2:4, 6:8] = (1 + 1 / m) * I
    g = [np.moveaxis(x, 2, 0) for x in G0]
    A0[:, 4:6, 0:2] = -g[0] - m * g[2]; A0[:, 4:6, 2:4] = m * g[2]
    A0[:, 6:8, 0:2] = m * g[2]; A0[:, 6:8, 2:4] = -m * g[1] - m * g[2]
    Y = np.zeros((K + 1, 8, 8)); Y[0] = np.eye(8)
    for k in range(K):
        Y[k + 1] = h / (k + 1) * np.einsum('iab,ibc->ac', A0[:k + 1], Y[k::-1])
    absY = np.abs(Y).sum(axis=0); hA = h * np.abs(A0).sum(axis=0) * (1 + 1e-9)
    # truncation of A0*Y beyond order K, plus float rounding slack
    tr = np.zeros((8, 8)); aA = np.abs(A0); aY = np.abs(Y)
    cumY = np.cumsum(aY[::-1], axis=0)[::-1]                    # sum_{k>=j} |Y_k|
    for i in range(1, K + 1):
        tr += aA[i] @ cumY[K + 1 - i]
    tr = h * tr / (K + 1) + 1e-12 * hA @ absY
    M0 = Y.sum(axis=0)
    dev = up(absY * 1.0) @ ebar * 2 + 1e-300                    # first guess of |delta(t)|
    ex = np.eye(8); term = np.eye(8)
    for it in range(40):
        D = np.zeros((8, 8))
        dl = []
        for c in range(3):
            iv = rs[c]
            dr = [dev[2 * c + q] if c < 2 else dev[q] + dev[2 + q] for q in range(2)]
            Xn = [full(iv[q]) + dr[q] for q in range(2)]; rho = [xi(iv[q]) + dr[q] for q in range(2)]
            Un = full(UA + c); w = 2 * sum(full(iv[q]) * dr[q] for q in range(2)) + sum(x * x for x in dr)
            z = Un * Un * w * 1.0001
            if z >= .5:
                return None
            du = Un * ((1 - z) ** -.5 - 1) + 1e-300
            ups = xi(UA + c) + du; Un = Un + du
            d3 = 3 * ups * Un ** 2; d5 = 5 * ups * Un ** 4
            f = lambda p, q: 3 * (d5 * Xn[p] * Xn[q] + Un ** 5 * (rho[p] * Xn[q] + Xn[p] * rho[q])) + (d3 if p == q else 0)
            dl.append(up(np.array([[f(0, 0), f(0, 1)], [f(1, 0), f(1, 1)]])))
        D[4:6, 0:2] = dl[0] + m * dl[2]; D[4:6, 2:4] = m * dl[2]; D[6:8, 0:2] = m * dl[2]; D[6:8, 2:4] = m * (dl[1] + dl[2])
        D = up(D * (1 + 1e-12))
        Z = hA + h * D
        # exp(Z) by scaling: sum with remainder
        nrm = Z.sum(axis=1).max(); ex = np.eye(8); term = np.eye(8)
        for j in range(1, 200):
            term = term @ Z / j; ex = ex + term
            if term.max() < 1e-18 * ex.max() and j > 2 * nrm:
                break
        ex = ex * (1 + 1e-9)
        Eb = up(ex @ (h * D @ absY + tr) * (1 + 1e-9))
        new = up((absY + Eb) @ ebar * (1 + 1e-9))
        if np.all(new <= dev):
            return M0, Eb, dev
        dev = np.maximum(dev, new * 1.1)
        if not np.all(np.isfinite(dev)) or dev.max() > 1e3:
            return None
    return None


def dD_margin(X, dev, h, m):
    """bounds for the change of D=AxB and of dD/ds caused by the state deviation dev"""
    n = lambda v: float(up(X.NU[v].sum() + X.ER[v].sum()))
    a, b, p, q = dev[0:2], dev[2:4], dev[4:6], dev[6:8]
    dD = n(AX) * b[1] + a[0] * n(BY) + a[0] * b[1] + n(AY) * b[0] + a[1] * n(BX) + a[1] * b[0]
    va = [2 * p[i] + q[i] for i in range(2)]; vb = [p[i] + (1 + 1 / m) * q[i] for i in range(2)]
    dP = (n(VAX) + va[0]) * b[1] + va[0] * n(BY) + (n(VAY) + va[1]) * b[0] + va[1] * n(BX) \
        + (n(VBY) + vb[1]) * a[0] + vb[1] * n(AX) + (n(VBX) + vb[0]) * a[1] + vb[0] * n(AY)
    return float(up(1.01 * dD)), float(up(1.01 * h * dP))


def propagate(alg, S, hs, K, m3=Fr(1), sgn=1, log=print):
    """integrate through hs[:-1] with frames; returns full enclosures of the state at the end and lam"""
    m = float(m3); n = alg.n
    x = [strip(S[v]) for v in ST]
    eps = np.array([S[v].er for v in ST]); B = np.eye(8)
    lam = 1.; t = Fr(0)
    for i, h in enumerate(hs[:-1]):
        Su = with_u(x)
        X = series(alg, Su, h, K, m3)
        th, E, val = tails(X, h, m3)
        damp = up(float(Fr(th) ** -(K + 1)))
        ebar = up(np.abs(B) @ up(eps.sum(axis=1)) * (1 + 1e-12))
        V = variational(X, h, m3, E, damp, ebar)
        if V is None:
            raise AssertionError('variational bound failed at step %d t=%.4f ebar=%.1e' % (i, float(t), ebar.max()))
        M0, Eb, dev = V
        # sign of D = A x B
        D = cross_series(X); Ds = [g if sgn > 0 else -g for g in D]
        pw = np.array([float(Fr(th) ** k) for k in range(K + 1)]) * UP
        q = lambda v: np.append(up((X.NU[v].sum(axis=1) + X.ER[v].sum(axis=1)) * pw), E[v])
        Dt = _tconv_(q(AX), q(BY)) + _tconv_(q(AY), q(BX)); tailD = up(Dt[-1] * damp)
        mD, mP = dD_margin(X, dev, h, m)
        if i == 0:
            # D(0)=0 exactly also for the perturbed data: use dD/ds>0 near 0 through D/s
            lam = min(lam, best_lam(lambda l: min_cross(Ds, tailD + mP, True, l) > 0))
        elif i < len(hs) - 2:
            lam = min(lam, best_lam(lambda l: min_cross(Ds, tailD + mD, False, l) > 0))
        else:
            lam = min(lam, best_lam(lambda l: last_ok(D, tailD + mD, sgn, l, mP)))
        log('step %2d t=%.4f h=%.5f tail=%.1e lam=%.3f eps0=%.1e epsn=%.1e tail_n=%.1e |B|=%.1f Eb=%.1e' % (
            i, float(t), h, val, lam, ebar.max() if i == 0 else (np.abs(B) @ eps[:, 0]).max(), (np.abs(B) @ eps[:, -2]).max(), (np.abs(B) @ eps[:, -1]).max(), np.abs(B).max(), Eb.max()))
        assert lam > 0, 'sign check failed at step %d' % i
        Y = at_one(X, th, E)
        loc = np.array([Y[v].er for v in ST])
        # new frame: QR of M0 B diag(eps), columns sorted by size (Lohner); only a float choice, nothing to prove
        # positions are weighted by omega ~ r_min^(-3/2) (local time scale), so B1 = W Q
        A = M0 @ B; w = eps[:, -1] + 1e-300; w = w / w.max()
        c0 = [float(Y[v].h[0]) for v in ST]
        om = max((c0[0] ** 2 + c0[1] ** 2) ** -.75, (c0[2] ** 2 + c0[3] ** 2) ** -.75, ((c0[0] - c0[2]) ** 2 + (c0[1] - c0[3]) ** 2) ** -.75, 1.)
        om = 2.0 ** round(np.log2(om)); W = np.array([1 / om] * 4 + [1.] * 4)
        As = A * w / W[:, None]
        order = np.argsort(-np.linalg.norm(As, axis=0))
        Qr = np.linalg.qr(As[:, order])[0]; B1 = W[:, None] * Qr; N = Qr.T / W
        res = np.abs(N @ B1 - np.eye(8)).sum(axis=1).max() + 1e-13
        assert res < 1e-6
        # B1^-1 = (1+D)^-1 N with |D|<=res (max row sum):  |B1^-1 y| <= (1 + 2 res 1 1^t)|N y|
        fix = np.eye(8) + 2 * res * np.ones((8, 8))
        aN = fix @ np.abs(N) * (1 + 1e-14)
        Rm = fix @ (np.abs(N @ A) + 1e-14 * (np.abs(N) @ (np.abs(M0) @ np.abs(B)))) * (1 + 1e-14)
        cum = np.cumsum(eps, axis=1)
        eps = up(Rm @ eps * (1 + 1e-12) + aN @ (Eb @ (np.abs(B) @ cum)) * (1 + 1e-12) + aN @ loc)
        x = [strip(Y[v]) for v in ST]; B = B1; t += Fr(h)
    er = up(np.abs(B) @ eps * (1 + 1e-12))
    s8 = [GP(alg, g.h, g.l, up(g.er + er[j])) for j, g in enumerate(x)]
    return with_u(s8), lam, t


from flowr import _tconv as _tconv_


def collinear_map_l(alg, S, hs, K, lab, m3=Fr(1), log=print, sgn=1):
    S1, lam, t = propagate(alg, S, hs, K, m3, sgn, log)
    out, tc, lam2 = collinear_map(alg, S1, [hs[-1]], K, lab, m3, log=log, sgn=sgn)
    return out, float(t) + tc, min(lam, lam2)
