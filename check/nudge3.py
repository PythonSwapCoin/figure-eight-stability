"""Independent check of the constants of the way in, nudges in any direction (float64, DOP853, shares only the definition of the coordinates).
For phases over the whole sixth of the period: the nudges that maximise the linear response of |z1|, |z2|, |lambda| (positions and velocities of the three
bodies by vectors of length eps each), and for these and for random nudges the true, nonlinear values divided by eps.      python nudge3.py eps processes"""
import os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
g = np.load(os.path.join(RES, 'section_eight.npz')); fr = np.load(os.path.join(RES, 'frame3d.npz')); hl = lambda a: np.asarray(a)[..., 0] + np.asarray(a)[..., 1]
X0 = hl(g['x']); T = hl(g['T']); Ti = np.linalg.inv(T); c = hl(fr['c']); T6 = 1.0543189971543656


def rhs(t, y):
    q = y[:9].reshape(3, 3); a = np.zeros((3, 3))
    for i, j in ((0, 1), (0, 2), (1, 2)): d = q[j] - q[i]; h = d / (d @ d) ** 1.5; a[i] += h; a[j] -= h
    return np.r_[y[9:], a.ravel()]


def energy(q, v): return .5 * (v * v).sum() - sum(1 / np.linalg.norm(q[i] - q[j]) for i, j in ((0, 1), (0, 2), (1, 2)))


Q1, Q2, P1, P2 = X0; y00 = np.array([[-1., 0, 0], [1, 0, 0], [0, 0, 0]]); U, V = 0.3471168881, 0.5327249454; E0 = energy(y00, np.array([[U, V, 0], [U, V, 0], [-2 * U, -2 * V, 0]]))


def state(X, E):
    Q1, Q2, P1, P2 = X; K = E + 1 / Q1 + 1 / Q2 + 1 / (Q1 - Q2); r = Q2 / Q1; a = r * r + 1 - r; b = P1 * P1 + P2 * P2 + P1 * P2; s = np.sqrt((K - b) / a); q = np.array([[0, 0, 0], [Q1, 0, 0], [Q2, 0, 0]], float); q -= q.mean(axis=0); v2 = np.array([P1, -r * s, 0]); v3 = np.array([P2, s, 0]); return np.r_[q.ravel(), -(v2 + v3), v2, v3]


def section(y, lab):
    q = y[:9].reshape(3, 3)[list(lab)]; v = y[9:].reshape(3, 3)[list(lab)]; v = v - v.mean(axis=0); mu = energy(q, v) / E0; q = (q - q.mean(axis=0)) * mu; v = v / np.sqrt(mu); A = q[1] - q[0]; B = q[2] - q[0]; L = np.cross(q, v).sum(axis=0); e1 = A / np.linalg.norm(A); n = np.cross(A, v[2]); e3 = n / np.linalg.norm(n); e2 = np.cross(e3, e1)
    l = np.array([L @ e1, L @ e2, L @ e3]); return np.r_[Ti @ (np.array([np.linalg.norm(A), B @ e1, v[1] @ e1, v[2] @ e1]) - X0) - c * l[2], l, mu - 1]


def ev(y):
    q = y[:9].reshape(3, 3); v = y[9:].reshape(3, 3); v = v - v.mean(axis=0); A = q[2] - q[1]; B = q[0] - q[1]; return np.cross(A, B) @ np.cross(A, v[0])


def to_next(y, t):
    s = solve_ivp(rhs, (0, T6 - t + .06), y, method='DOP853', rtol=1e-12, atol=1e-13, dense_output=True); x = brentq(lambda u: ev(s.sol(u)), T6 - t - .04, T6 - t + .04, xtol=1e-14); return section(s.sol(x), (1, 2, 0))


unit = lambda d: (d.reshape(6, 3) / np.linalg.norm(d.reshape(6, 3), axis=1, keepdims=True)).ravel()
PARTS = [('z1', [0, 2]), ('z2', [1, 3]), ('spin', [4, 5, 6]), ('energy', [7])]


def job(a):
    t, eps = a; rng = np.random.default_rng(int(1e6 * t) + 1); y0 = state(X0, E0); y = y0 if t == 0 else solve_ivp(rhs, (0, t), y0, method='DOP853', rtol=1e-13, atol=1e-14).y[:, -1]; h = 1e-5; A = np.array([(to_next(y + h * e, t) - to_next(y - h * e, t)) / (2 * h) for e in np.eye(18)]).T; out = [t / T6]
    for n, ix in PARTS:
        best = 0
        for _ in range(12):
            d = unit(rng.normal(size=18))
            for _ in range(60): d = unit(A[ix].T @ (A[ix] @ d))
            v = np.linalg.norm(A[ix] @ d)
            if v > best: best = v; D = d
        out += [best, np.linalg.norm(to_next(y + eps * D, t)[ix]) / eps]
    r = np.array([[np.linalg.norm(w[ix]) / eps for _, ix in PARTS] for w in (to_next(y + eps * unit(rng.normal(size=18)), t) for _ in range(20))]); return out + list(r.max(axis=0)), np.abs(to_next(y, t)).max()


if __name__ == '__main__':
    eps = float(sys.argv[1]); ph = np.linspace(0, .96, 25)
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as p: R = p.map(job, [(x * T6, eps) for x in ph], chunksize=1)
    print('unperturbed orbit comes back to the fixed point within %.1e' % max(r[1] for r in R)); R = np.array([r[0] for r in R]); print('phase (T/6) | worst direction: linear, true value / eps for z1, z2, spin, energy | largest of 20 random nudges')
    for r in R: print('%.2f | ' % r[0] + '  '.join('%.3f %.3f' % (r[1 + 2 * i], r[2 + 2 * i]) for i in range(4)) + ' | ' + ' '.join('%.2f' % x for x in r[9:]))
    h = R[:, 0] >= .5 - 1e-9; print('largest true value for phases in the second half (used in the proof):', np.round(R[h][:, [2, 4, 6, 8]].max(axis=0), 4), ' in the first half (seen backwards in time):', np.round(R[~h][:, [2, 4, 6, 8]].max(axis=0), 4)); print('certified:                                                             [8.9235 7.0413 5.1062 10.8302]')
