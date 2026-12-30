"""High-precision data (multiple shooting) of the nine orbits: section points X_i, frames T_i, rotation numbers."""
import os, sys, time, pickle
from fractions import Fraction as Fr
import numpy as np
from mpmath import mp, mpf, matrix
from pieces import *

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'results')
ORB = {'eight': (0.347117, 0.532725, (1, 1), 3), 'moth1': (0.464445, 0.396060, (1, 1), 8), 'moth2': (0.439166, 0.452968, (1, 1), 14),
       'butterfly3': (0.405916, 0.230163, (1, 1), 12), 'bumblebee': (0.184278, 0.587188, (1, 1), 33), 'h9': (0.230257, 0.569655, (1, 1), 24),
       'h10': (0.423263, 0.566236, (1, 1), 24), 'm97_80': (0.354551, 0.586349, (97, 80), 8), 'm31_16': (0.669159, 0.793482, (31, 16), 7)}


def float_orbit(name):
    """float64 crossings: list of (X, sgn, t)"""
    import orb
    from scipy.optimize import least_squares
    u, w, m, K = ORB[name]; m = m[0] / m[1]

    def res(p):
        out = orb.run(p[0], p[1], m, 2 * K, 1e-13)
        a, sa = orb.section(out[0][1]); b, sb = orb.section(out[-1][1])
        return b - a, out
    p = np.array([u, w])
    for _ in range(4):                                       # Gauss-Newton with finite differences
        r, out = res(p); h = 1e-6
        J = np.array([(res(p + h * e)[0] - res(p - h * e)[0]) / (2 * h) for e in np.eye(2)]).T
        dp = np.linalg.lstsq(J, -r, rcond=None)[0]; p = p + dp
        if np.abs(dp).max() < 1e-12:
            break
    r, out = res(p)
    return p, [(orb.section(s)[0], int(np.sign(orb.section(s)[1])), t) for t, s in out], np.abs(r).max()


def linear_piece(args):
    """value and Jacobian of a piece in plain section coordinates (dd, n=1)"""
    X, sgn, E, m3, tend, K, target = args
    m3f = Fr(*m3); sc = 2.0 ** -40
    I = [[(1.0 if i == j else 0.0, 0.0) for j in range(4)] for i in range(4)]
    hs = piece_steps(X, I, E, sgn, m3f, sc, tend, K, target, n=1)
    alg = RAlg(4, 1, 1)
    S = start_general(alg, [affine(alg, X[i], I[i], sc) for i in range(4)], E, m3f, sgn)
    out, t, lam = collinear_map_l(alg, S, hs, K, (0, 1, 2), m3f, log=lambda *a: None, sgn=cross_sign([x[0] for x in X], sgn, float(m3f)))
    ix = [alg.index[u] for u in UNIT]
    val = [(o.h[0], o.l[0]) for o in out]
    J = [[(out[i].h[ix[j]] / sc, out[i].l[ix[j]] / sc) for j in range(4)] for i in range(4)]
    return val, J, max(o.er[0] for o in out), t, len(hs)


def mpm(J):
    M = matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = tomp(J[i][j])
    return M


def frame(M):
    """symplectic T with T^-1 M T = rotations, and rotation numbers in (-1/2,1/2)"""
    lam, V = mp.eig(M); cols = []
    for i in range(4):
        if mp.im(lam[i]) > 0:
            cols.append((mp.arg(lam[i]), V[:, i]))
    assert len(cols) == 2, 'not elliptic: %s' % [mp.nstr(x, 8) for x in lam]
    T = matrix(4, 4); rot = []
    for j, (ang, v) in enumerate(cols):
        k = max(range(4), key=lambda i: abs(v[i])); v = v * (abs(v[k]) / v[k])
        re = v.apply(mp.re); im = v.apply(mp.im); s = (re.T * Jm * im)[0]
        if s > 0:
            e, f, a = re, im, -ang
        else:
            e, f, a = re, -im, ang
        c = 1 / mp.sqrt(abs(s))
        for i in range(4):
            T[i, j] = e[i] * c; T[i, 2 + j] = f[i] * c
        rot.append(a / (2 * mp.pi))
    return T, rot


def setup(name, pool, K=44, target=1e-28, log=print):
    t0 = time.time()
    p, cr, clo = float_orbit(name)
    m3 = ORB[name][2]; M = 2 * ORB[name][3]; mf = m3[0] / m3[1]
    u, w = p
    # body 3 momentum is -2(u,w); energy from the float data, fixed from now on as a double
    E = float((u * u + w * w) + 2 * (u * u + w * w) / mf - (.5 + 2 * mf))
    X = [[mpf(float(v)) for v in c[0]] for c in cr[:-1]]; sg = [c[1] for c in cr[:-1]]; ts = np.diff([c[2] for c in cr])
    log('%s: float closure %.1e, %.1fs' % (name, clo, time.time() - t0))
    for it in range(5):
        r = pool.map(linear_piece, [([split(v) for v in X[i]], sg[i], E, m3, float(ts[i]), K, target) for i in range(M)], chunksize=1)
        Js = [mpm(a[1]) for a in r]; vals = [matrix([tomp(v) for v in a[0]]) for a in r]
        F = [vals[i] - matrix(X[(i + 1) % M]) for i in range(M)]
        A = mp.eye(4); b = matrix(4, 1)
        for i in range(M):
            b = Js[i] * b + F[i]; A = Js[i] * A
        d = mp.lu_solve(mp.eye(4) - A, b); nd = float(mp.norm(d))
        for i in range(M):
            X[i] = [X[i][k] + d[k] for k in range(4)]
            d = Js[i] * d + F[i]
            nd = max(nd, float(mp.norm(d)))
        ts = np.array([a[3] for a in r])
        log('  shooting step %d: correction %.1e, residual %.1e, claimed error %.1e, period %.13f, steps %d, %.1fs' % (
            it, nd, float(max(mp.norm(f) for f in F)), max(a[2] for a in r), ts.sum(), sum(a[4] for a in r), time.time() - t0))
        if nd < 1e-22:
            break
    T0, rot = frame(A)
    Ts = [T0]
    for i in range(M - 1):
        Ts.append(Js[i] * Ts[-1])
    spl = lambda T: [[split(T[i, j]) for j in range(4)] for i in range(4)]
    dat = dict(name=name, E=E, m3=m3, X=[[split(v) for v in x] for x in X], sgn=sg, ts=ts, T=[spl(T) for T in Ts], rot=[mp.nstr(r, 40) for r in rot], uw=p,
               defect=float(max(mp.norm(T.T * Jm * T - Jm) for T in Ts)), Tnorm=[float(max(sum(abs(T[i, j]) for j in range(4)) for i in range(4))) for T in Ts])
    log('  rotation numbers', [mp.nstr(r, 20) for r in rot], ' max frame norm %.1f  sympl. defect %.1e' % (max(dat['Tnorm']), dat['defect']))
    pickle.dump(dat, open(os.path.join(DATA, 'orbit_%s.pkl' % name), 'wb'))
    return dat


if __name__ == '__main__':
    import multiprocessing as mpc, numba, warnings
    warnings.simplefilter('ignore')
    names = sys.argv[2:]
    os.environ['NUMBA_NUM_THREADS'] = '1'
    with mpc.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for nm in names:
            setup(nm, pool, log=lambda *a: print(*a, flush=True))
