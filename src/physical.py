"""What the radius means for the three stars (figure-eight, equal masses): certified constants.
IN : at any phase, positions and velocities of the three bodies are changed by at most eps (Euclidean, in the plane; units: the outer
     bodies are 2 apart at a collinear instant, G=m=1), the angular momentum about the centre of mass stays 0.  Then the orbit crosses
     the section, at the nearest collinear instant of the unperturbed motion, at a point with |z| <= c_in eps (after rescaling to the
     energy of the reference orbit; |E'/E-1| <= c_E eps).
OUT: a motion that crosses the section with |z|<=R stays, until its next crossing, within c_out R (positions) and v_out R (velocities)
     of the figure-eight started at the section at the same time (frame: centre of mass at rest, axis of the crossing).
     python physical.py eps R"""
import sys, os, json, math
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
from fractions import Fraction as Fr
import numpy as np
from mpmath import mp, mpf, matrix
from scipy.optimize import minimize
from rigor import *
from flowr import *
from flowl import with_u, invsqrt_pos
HERE = os.path.dirname(os.path.abspath(__file__)); K = 36; REL = 2.0 ** -104
F8 = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); X0, T = F8['x'], F8['T']; E0 = float(F8['E']); T6 = 1.0543189971543656
q0 = lambda *a: None
dy = lambda x, k=30: math.floor(x * 2 ** k) / 2 ** k
Tm = matrix(4, 4)
for i in range(4):
    for j in range(4): Tm[i, j] = mpf(float(T[i, j, 0])) + mpf(float(T[i, j, 1]))
TI = Tm ** -1


def local(alg, Q, E1):
    """section coordinates of a motion of energy E1 -> canonical coordinates z after rescaling to energy E0"""
    lam = E1.scale(*dd_of(1 / Fr(E0)), REL); si = invsqrt_pos(lam); Y = [Q[0] * lam, Q[1] * lam, Q[2] * si, Q[3] * si]
    Y = [y - GP.const(alg, float(X0[i, 0]), float(X0[i, 1])) for i, y in enumerate(Y)]; out = []
    for i in range(4):
        s = GP(alg)
        for j in range(4):
            v = TI[i, j]; s = s + Y[j].scale(float(v), float(v - mpf(float(v))), 2.0 ** -100)
        out.append(s)
    return out, lam


def energy(S):
    p1 = [-(S[P2X + d] + S[P3X + d]) for d in range(2)]
    k = dot([(1, x, x) for x in p1 + [S[v] for v in (P2X, P2Y, P3X, P3Y)]]); k = GP(k.alg, k.h * .5, k.l * .5, k.er * .5)
    return k - S[UA] - S[UB] - S[UC]


def discs(A, g, log=False):
    """min over weights w>0 and a vector m of  sqrt(sum 1/w) sqrt(lmax(sum w_i A~_i A~_i^T)),  A~=A-m g^T:  bounds |A d| for d in the
    product of six unit discs with g.d=0"""
    def f(x):
        w = np.exp(x[:6]); B = (A - np.outer(x[6:], g)).reshape(4, 6, 2); S = np.einsum('i,aid,bid->ab', w, B, B)
        return math.sqrt((1 / w).sum() * np.linalg.eigvalsh(S)[-1])
    x = np.zeros(10); best = None
    for _ in range(3):
        r = minimize(f, x, method='BFGS', options=dict(maxiter=300)); r = minimize(f, r.x, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=1e-7)); x = r.x
    return f(x) * (1 + 1e-9), x[6:]


_ALG = {}


def inbound_part(job):
    """part ip of the phase interval: returns (bound of |z|/eps, bound of |E'/E-1|, text)"""
    eps, n, pieces, sub, ip = job; al0 = RAlg(1, 1, 1); c = lambda i: GP.const(al0, float(X0[i, 0]), float(X0[i, 1]), 1e-30)
    if n not in _ALG: _ALG[n] = RAlg(9, n, n)
    alg = _ALG[n]
    S = section_start(al0, c(0), c(1), c(2), c(3), E0); a0 = dy(T6 / 2 - 1e-6); hp = (math.ceil((T6 + 2e-6 - a0) / (2 * pieces) * 2 ** 30)) / 2 ** 30; t = 0.0
    C = np.zeros((8, 12))                                     # relative coordinates from body nudges
    for d in range(2):
        C[d, 2 + d] = 1; C[d, d] = -1; C[2 + d, 4 + d] = 1; C[2 + d, d] = -1
        for b in range(3):
            C[4 + d, 6 + 2 * b + d] = (2 if b == 1 else -1) / 3; C[6 + d, 6 + 2 * b + d] = (2 if b == 2 else -1) / 3
    ev = np.array([2 * eps] * 4 + [4 * eps / 3 * (1 + 1e-12)] * 4); ex = alg.exps; xd = ex[:, 1:].sum(axis=1)
    tc = a0 + (2 * ip + 1) * hp
    while t < tc:                                              # reference orbit
        h = min(.0625, tc - t); X = series(al0, S, h, K); th, Et, val = tails(X, h); S = at_one(X, th, Et); t += h
    X = series(al0, S, hp, K); th, Et, val = tails(X, hp); s8 = []; base = np.zeros((8, n + 1)); cut = 0.
    for v in range(8):
        g = GP(alg); er = np.zeros(n + 2)
        for k in range(K + 1):
            q = X.get(v, k); e = float(q.er.sum())
            if k <= n:
                j = alg.index[(k,) + (0,) * 8]; g.h[j] = q.h[0]; g.l[j] = q.l[0]; er[k] += e; base[v, k] = q.h[0]
            else:
                er[n + 1] += abs(q.h[0]) + abs(q.l[0]) + e
        er[n + 1] += Et[v] * float(Fr(th) ** -(K + 1)) * UP; cut = max(cut, float(er.sum()))
        g.h[alg.index[tuple(int(a == v + 1) for a in range(9))]] = ev[v]
        s8.append(GP(alg, g.h, g.l, up(er)))
    Y = with_u(s8); E1 = energy(Y); t1 = dy(T6 - .02); hl = .0625
    if tc < t1:
        m = math.ceil((t1 - tc) / .0625); hs = [dy((t1 - tc) / m)] * (m - 1); hs.append(t1 - tc - sum(hs))
        for h in hs:
            Z = series(alg, Y, h, K); th, Et, val = tails(Z, h); Y = at_one(Z, th, Et)
    out, tt, lam = collinear_map(alg, Y, [hl], K, (1, 2, 0), log=q0); z, lm = local(alg, out, E1); assert lam >= 1
    cE = float(up(lm.nu[1:].sum() + lm.er.sum() + abs(lm.h[0] - 1)))
    M = np.zeros((n + 1, 4, 8)); rest_ = np.zeros(4); pure = 0
    for i in range(4):
        for j, e in enumerate(ex):
            if xd[j] == 1: M[e[0], i, int(np.argmax(e[1:]))] = z[i].h[j]; rest_[i] += abs(z[i].l[j])
            else:
                rest_[i] += abs(z[i].h[j]) + abs(z[i].l[j])
                if xd[j] == 0: pure = max(pure, abs(z[i].h[j]))
        rest_[i] += z[i].er.sum()
    A = np.einsum('kij,j,jl->kil', M, 1 / ev, C)                # z = eps * sum tau^k A_k d
    # gradient of L = A x p2 + B x p3 along the reference orbit, as polynomial in tau (12 body components); its error is below 24 cut
    a, b, p, r = base[0:2], base[2:4], base[4:6], base[6:8]; G = np.array([[p[1], -p[0]], [r[1], -r[0]], [-a[1], a[0]], [-b[1], b[0]]]).reshape(8, n + 1).T @ C
    nb = lambda B: np.linalg.norm(B.reshape(-1, 6, 2), axis=(0, 2)).sum(); worst = 0; assert cut < 1e-6
    for q in range(sub):
        tq = -1 + (2 * q + 1) / sub; eta = 1 / sub; pw = tq ** np.arange(n + 1); f, m = discs(np.tensordot(pw, A, 1), pw @ G)
        var = sum(eta * k * nb(A[k] - np.outer(m, G[k])) for k in range(1, n + 1)); worst = max(worst, f + var + np.linalg.norm(m) * (5.34 * eps + 24 * cut))
    tot = (worst + np.linalg.norm(rest_) / eps) * (1 + 1e-9)
    return tot, cE, '  phase %.4f..%.4f of T/6: linear part %.3f  with second order and errors %.3f   (pure tau terms %.0e, errors %.0e)' % ((tc - hp) / T6, (tc + hp) / T6, worst, tot, pure, max(g.er.sum() for g in z))


def inbound(eps, n=3, pieces=80, sub=2, procs=5, log=print):
    import multiprocessing as mpc
    res = []; cE = 0
    with mpc.get_context('spawn').Pool(procs) as pool:
        for tot, e, txt in pool.imap(inbound_part, [(eps, n, pieces, sub, ip) for ip in range(pieces)]): res.append(tot); cE = max(cE, e); log(txt)
    assert len(res) == pieces
    return max(res), cE / eps


def outbound(R, n=4, sub=16, log=print):
    alg = RAlg(4, n, n); Q = []
    for i in range(4):
        g = GP.const(alg, float(X0[i, 0]), float(X0[i, 1]), 1e-30)
        for j in range(4):
            k = alg.index[tuple(int(a == j) for a in range(4))]; v = Tm[i, j] * mpf(R); g.h[k] = float(v); g.l[k] = float(v - mpf(float(v)))
        Q.append(GP(alg, g.h, g.l, g.er + 1e-28))
    S = section_start(alg, *Q, E0); hs = [.0625] * 18; bp = bv = 0; t = 0.; lin = [alg.index[tuple(int(a == j) for a in range(4))] for j in range(4)]
    comb = [((AX, -1 / 3), (BX, -1 / 3)), ((AX, 2 / 3), (BX, -1 / 3)), ((AX, -1 / 3), (BX, 2 / 3))]; vel = [((P2X, -1), (P3X, -1)), ((P2X, 1),), ((P3X, 1),)]
    for h in hs:
        X = series(alg, S, h, K); th, Et, val = tails(X, h); damp = float(Fr(th) ** -(K + 1)) * UP
        for kind, cs in (('p', comb), ('v', vel)):
            for c in cs:
                L = np.zeros((K + 1, 2, 4)); non = np.zeros(2)
                for d in range(2):
                    H = sum(w * X.H[v + d] for v, w in c)
                    L[:, d] = H[:, lin]; non[d] = np.abs(H[:, alg.deg >= 2]).sum() + sum(abs(w) * (X.ER[v + d].sum() + np.abs(X.L[v + d]).sum() + Et[v + d] * damp) for v, w in c)
                fr = np.linalg.norm(L, axis=(1, 2)); top = 0
                for q in range(sub):
                    s = (q + .5) / sub; top = max(top, np.linalg.norm(np.tensordot(s ** np.arange(K + 1.), L, 1), 2) + (.5 / sub * np.arange(K + 1) * fr).sum())
                y = (top + np.linalg.norm(non)) * (1 + 1e-9) / R
                if kind == 'p': bp = max(bp, y)
                else: bv = max(bv, y)
        S = at_one(X, th, Et); t += h
    D = dot([(1, S[AX], S[BY]), (-1, S[AY], S[BX])]); assert D.h[0] + D.nu[1:].sum() + D.er.sum() < 0, 'next crossing not reached'
    log('  next crossing happens before t=%.4f (unperturbed: %.4f)' % (t, T6))
    return bp, bv


if __name__ == '__main__':
    eps, R = float(sys.argv[1]), float(sys.argv[2])
    o = outbound(R); print('c_out %.4f  v_out %.4f  (R=%g)' % (*o, R), flush=True)
    i = inbound(eps, procs=int(sys.argv[3]) if len(sys.argv) > 3 else 5, log=lambda *a: print(*a, flush=True)); print('c_in %.4f  c_E %.3f (eps=%g):  |z| <= %.4e' % (*i, eps, i[0] * eps), flush=True)
    json.dump(dict(eps=eps, R=R, c_in=i[0], c_E=i[1], c_out=o[0], v_out=o[1]), open(os.path.join(HERE, '..', 'results', 'physical.json'), 'w', newline='\n'), indent=1)
