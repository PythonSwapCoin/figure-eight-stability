"""What the radii mean for the three stars, nudges in any direction (figure-eight, equal masses): certified constants.
IN : at any phase, positions and velocities of the three bodies are changed by vectors of length <= eps in space.  Then the orbit
     crosses the section, at the nearest crossing of the unperturbed motion, at a point with |z1|<=r1, |z2|<=r2, |lambda|<=s
     (after rescaling to the energy of the figure-eight).
OUT: a motion that crosses the section with |z1|<=R1, |z2|<=R2, |lambda|<=s stays until its next crossing close to a rotated figure-eight.
     python phys3.py in eps pieces procs   |   python phys3.py out R1 R2 s"""
import sys, os, json, math, time
os.environ.setdefault('NUMBA_NUM_THREADS', '1'); os.environ['OPENBLAS_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from flow3 import *
from map3 import frame
from mpmath import mpf
from scipy.optimize import minimize
T6 = 1.0543189971543656; dy = lambda x, k=30: math.floor(x * 2 ** k) / 2 ** k


def balls(A):
    """bound of |A d| for d in the product of six unit balls of R^3: min over weights of sqrt(sum 1/w) sqrt(lmax(sum w_i A_i A_i^T))"""
    B = A.reshape(len(A), 6, 3); nb = np.linalg.norm(B, axis=(0, 2)); B = B[:, nb > 0]; m = B.shape[1]
    if m == 0: return 0.

    def f(x): w = np.exp(x); return math.sqrt((1 / w).sum() * np.linalg.eigvalsh(np.einsum('i,aid,bid->ab', w, B, B))[-1])
    x = -np.log(nb[nb > 0])
    for _ in range(3): r = minimize(f, x, method='Nelder-Mead', options=dict(maxiter=1200, xatol=1e-4, fatol=1e-8)); x = r.x
    return f(x) * (1 + 1e-9)


_G = {}


def reference(al0, fr, t1, K):
    """the figure-eight at time t1 after the section (no parameters)"""
    S, L = start(al0, fr); ser = _G.setdefault('ser0', Ser(al0, K, 1)); hs = []; t = 0.
    while t1 - t > 1e-12: h = min(.0625, t1 - t); hs.append(h); t += h
    return propagate(ser, S, hs, log=lambda *a: None)[0] if hs else S


def nudged(eps, n, pieces, ip, K, ev):
    """section coordinates of the nudged motion as series in the phase and the nudge: linear part u = sum tau^k A_k d (d: nudges of the bodies, 18 numbers), bound of the rest.  ev: largest value of the twelve relative nudges"""
    fr = _G.setdefault('fr', frame(2. ** -24, 2. ** -24)); al0 = _G.setdefault('al0', TAlg(1, 1)); alg = _G.get('alg')
    if alg is None: alg = _G['alg'] = TAlg(n, n, odd=(1, 1, 1, 1), nz=9); _G['ser'] = Ser(alg, K, 1)
    # variables: A3,B3,p23,p33 (odd) ; tau, A1,A2,B1,B2,p21,p22,p31,p32 (even)
    a0 = dy(T6 / 2 - 1e-6); hp = math.ceil((T6 + 2e-6 - a0) / (2 * pieces) * 2 ** 30) / 2 ** 30; tc = a0 + (2 * ip + 1) * hp
    S0 = reference(al0, fr, tc, K); Y = series(_G['ser0'], S0, hp, keep=n + 1); th, E, damp, val = tails(Y); vi = {0: 5, 1: 6, 2: 0, 3: 7, 4: 8, 5: 1, 6: 9, 7: 10, 8: 2, 9: 11, 10: 12, 11: 3}; S = []; cut = 0.
    nk = np.concatenate([Y['nr'][:6], Y['np']]); taui = lambda k: alg.index([0] * 4 + [k] + [0] * 8); base = np.zeros((12, n + 1))
    for v in range(12):
        g = GP(alg); er = np.zeros(n + 2)
        for k in range(n + 1): q = Y['kept'][v][k].gp(); j = taui(k); g.h[j] = q.h[0]; g.l[j] = q.l[0]; er[k] += q.er[0]; base[v, k] = q.h[0]
        er[n + 1] += nk[v, n + 1:].sum() + E[v] * damp; cut = max(cut, float(er.sum())); g.h[alg.unit(vi[v])] = ev[v]; S.append(GP(alg, g.h, g.l, up(er)))
    A, B, p, q = S[0:3], S[3:6], S[6:9], S[9:12]; d = lambda a, b: dot([(1, a[i], b[i]) for i in range(3)]); cr = lambda a, b, c, e: [dot([(1, a[(i + 1) % 3], b[(i + 2) % 3]), (-1, a[(i + 2) % 3], b[(i + 1) % 3]), (1, c[(i + 1) % 3], e[(i + 2) % 3]), (-1, c[(i + 2) % 3], e[(i + 1) % 3])]) for i in range(3)]
    L = cr(A, p, B, q); C = [B[i] - A[i] for i in range(3)]; one = GP.const(alg, 1.); U_ = [invsqrt_pos(d(x, x)) for x in (A, B, C)]; E1 = dot([(1, p[i], p[i]) for i in range(3)] + [(1, q[i], q[i]) for i in range(3)] + [(1, p[i], q[i]) for i in range(3)] + [(-1, one, u) for u in U_])          # kinetic energy (p1^2+p2^2+p3^2)/2 = p2^2+p3^2+p2.p3
    lam = E1.scale(*dd_of(1 / Fr(fr.E)), REL); cE = float(up(lam.nu[1:].sum() + lam.er.sum() + abs(lam.h[0] - 1) + abs(lam.l[0])))
    t2 = dy(T6); ser = _G['ser']
    if tc < t2: m = math.ceil((t2 - tc) / .0625); hs = [dy((t2 - tc) / m)] * (m - 1); hs.append(t2 - tc - sum(hs)); S = propagate(ser, S, hs, log=lambda *a: None)[0]
    S, dt = crossing(ser, S, .0625, log=lambda *a: None); u = finish(S, L, fr, lam)                       # scaled variables e1,e2,e3,x1,x2,y1,y2
    # relative coordinates from the nudges of the bodies (each component): 12 x 18, columns (q1,q2,q3,p1,p2,p3) x 3
    Cm = np.zeros((12, 18))
    for i in range(3):
        Cm[i, 3 + i] = 1; Cm[i, i] = -1; Cm[3 + i, 6 + i] = 1; Cm[3 + i, i] = -1
        for b in range(3): Cm[6 + i, 9 + 3 * b + i] = (2 if b == 1 else -1) / 3; Cm[9 + i, 9 + 3 * b + i] = (2 if b == 2 else -1) / 3
    ex = alg.exps; xd = alg.deg - ex[:, 4]; M = np.zeros((n + 1, 7, 12)); rest_ = np.zeros(7); pure = 0.; inv = {j: v for v, j in vi.items()}
    for i in range(7):
        g = u[i]; f = fr.scl if i < 3 else fr.sc
        for j in range(alg.size):
            if g.h[j] == 0. and g.l[j] == 0.: continue
            if xd[j] == 1: w = [a for a in range(13) if a != 4 and ex[j, a]][0]; M[ex[j, 4], i, inv[w]] = g.h[j] * f; rest_[i] += abs(g.l[j]) * f
            else:
                rest_[i] += (abs(g.h[j]) + abs(g.l[j])) * f
                if xd[j] == 0: pure = max(pure, abs(g.h[j]) * f)
        rest_[i] += g.er.sum() * f
    return np.einsum('kij,j,jl->kil', M, 1 / ev, Cm), rest_, cE, tc, hp, pure, max(g.er.sum() * f for g in u[3:])


def inbound_part(job):
    eps, n, pieces, sub, ip, K = job; A_, rest_, cE, tc, hp, pure, err = nudged(eps, n, pieces, ip, K, np.array([2 * eps] * 6 + [4 * eps / 3 * (1 + 1e-12)] * 6)); out = []                                          # u = eps * sum tau^k A_k d
    for rows in ([3, 5], [4, 6], [0, 1, 2]):
        w = 0.; X = A_[:, rows]; nrm = [np.linalg.norm(X[k].reshape(len(rows), 6, 3), axis=(0, 2)).sum() for k in range(n + 1)]
        for q_ in range(sub):
            tq = -1 + (2 * q_ + 1) / sub; w = max(w, balls(np.tensordot(tq ** np.arange(n + 1.), X, 1)) + sum(k / sub * nrm[k] for k in range(1, n + 1)))
        out.append(((w + np.linalg.norm(rest_[rows]) / eps) * (1 + 1e-9), w))
    return [o[0] for o in out], cE, '  phase %.4f..%.4f of T/6: |z1| %.3f (linear %.3f)  |z2| %.3f (%.3f)  |lam| %.3f (%.3f)   pure tau %.0e errors %.0e' % ((tc - hp) / T6, (tc + hp) / T6, *[x for o in out for x in o], pure, err)


def inbound(eps, n=3, pieces=80, sub=2, procs=5, K=28, log=print, only=None):
    import multiprocessing as mpc
    res = []; cE = 0; t = time.time(); ips = range(pieces) if only is None else only
    with mpc.get_context('spawn').Pool(procs) as pool:
        for i, (r, e, txt) in enumerate(pool.imap(inbound_part, [(eps, n, pieces, sub, ip, K) for ip in ips])):
            res.append(r); cE = max(cE, e)
            if i % max(1, len(ips) // 20) == 0: log(txt, ' [%.0f s]' % (time.time() - t), flush=True)
    r = np.max(res, axis=0); log('IN: eps=%.4e  |z1|<=%.4f eps  |z2|<=%.4f eps  |lam|<=%.4f eps  |E/E0-1|<=%.4f eps   (%d parts, %.0f s)' % (eps, *r, cE / eps, len(res), time.time() - t)); return r, cE / eps


def outbound(R1, R2, s, n=4, K=28, sub=16, log=print):
    """largest distance (positions, velocities) from the figure-eight that starts at the section at the same time, until t=1.125 (after the next crossing)"""
    fr = frame(R2, s); alg = TAlg(n, n); ser = Ser(alg, K, 1); S, L = start(alg, fr); hs = [.0625] * 18; bp = bv = 0.; t = 0.; N = lambda B: np.linalg.norm(B, 2, axis=(-2, -1))
    comb = [((0, -1 / 3), (3, -1 / 3)), ((0, 2 / 3), (3, -1 / 3)), ((0, -1 / 3), (3, 2 / 3))]; vel = [((6, -1), (9, -1)), ((6, 1),), ((9, 1),)]; groups = [([alg.unit(3), alg.unit(5)], R1 / R2), ([alg.unit(4), alg.unit(6)], 1.), ([alg.unit(i) for i in range(3)], 1.)]; rho = max(1., R1 / R2)
    for h in hs:
        Y = series(ser, S, h, keep=K + 1); th, E, damp, val = tails(Y); top_ = [0., 0.]
        for kind, cs in enumerate((comb, vel)):
            for c in cs:
                P = np.zeros((K + 1, 3, alg.size)); er = np.zeros(3)
                for d in range(3):
                    for v, w in c:
                        for k in range(K + 1): g = Y['kept'][v + d][k].gp(); P[k, d] += w * g.h; er[d] += abs(w) * (float((g.er * rho ** np.arange(n + 2.)).sum()) + np.abs(g.l).sum() * rho ** n)
                        er[d] += abs(w) * E[v + d] * damp
                hi = (np.abs(P).sum(axis=0) * np.where(alg.deg >= 2, rho ** alg.deg.astype(float), 0)).sum(axis=1) + er; top = 0.
                for q in range(sub):
                    x = (q + .5) / sub; pw = x ** np.arange(K + 1.); kk = np.arange(K + 1.); f = 0.
                    for ix, r in groups: X = P[:, :, ix]; f += r * (N(np.tensordot(pw, X, 1)) + (.5 / sub * kk * N(X)).sum())
                    top = max(top, f)
                top_[kind] = max(top_[kind], (top + np.linalg.norm(hi)) * (1 + 1e-9))
        bp = max(bp, top_[0]); bv = max(bv, top_[1]); S = propagate(ser, S, [h], log=lambda *a: None)[0]; t += h; log('  t=%.4f  positions %.5f  velocities %.5f' % (t, *top_), flush=True)
    log('OUT: R1=%.4e R2=%.4e s=%.4e : positions within %.5f, velocities within %.5f' % (R1, R2, s, bp, bv)); return bp, bv


if __name__ == '__main__':
    if sys.argv[1] == 'out': outbound(*map(float, sys.argv[2:5]))
    if sys.argv[1] == 'in':
        pieces = int(sys.argv[3]); only = range(0, pieces, pieces // int(sys.argv[5])) if len(sys.argv) > 5 else None; inbound(float(sys.argv[2]), pieces=pieces, procs=int(sys.argv[4]), only=only)
