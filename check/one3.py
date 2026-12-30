"""Independent check of the constants of src3d/one3.py (only one body moved, any direction in space): float64, DOP853; shares only the definition of the coordinates.
For phases over the whole sixth of the period and each body: the direction that maximises the linear response of |z1|, |z2|, |lambda|, and the true, nonlinear value there and for random directions, divided by eps.
python one3.py eps processes"""
from nudge3 import *


def job(a):
    t, eps = a; rng = np.random.default_rng(int(1e6 * t) + 5); y0 = state(X0, E0); y = y0 if t == 0 else solve_ivp(rhs, (0, t), y0, method='DOP853', rtol=1e-13, atol=1e-14).y[:, -1]; h = 1e-5; A = np.array([(to_next(y + h * e, t) - to_next(y - h * e, t)) / (2 * h) for e in np.eye(18)[:9]]).T; out = []
    for n, ix in PARTS[:3]:
        lin, b, d = max(((lambda u, s, w: (s[0], b, w[0]))(*np.linalg.svd(A[ix][:, 3 * b:3 * b + 3])) for b in range(3)), key=lambda r: r[0]); e = np.zeros(18); e[3 * b:3 * b + 3] = d; out += [lin, max(np.linalg.norm(to_next(y + s * eps * e, t)[ix]) / eps for s in (1, -1))]
    r = []
    for _ in range(12): b = rng.integers(3); e = np.zeros(18); d = rng.normal(size=3); e[3 * b:3 * b + 3] = d / np.linalg.norm(d); w = to_next(y + eps * e, t); r.append([np.linalg.norm(w[ix]) / eps for _, ix in PARTS[:3]] + [abs(w[7])])
    return [t / T6] + out + list(np.max(r, 0))


if __name__ == '__main__':
    eps = float(sys.argv[1])
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as p: R = np.array(p.map(job, [(x * T6, eps) for x in np.linspace(0, .96, 25)], chunksize=1))
    print('one body moved by %.3e.  phase (T/6) | worst direction: linear, true value / eps for z1, z2, spin | largest of 12 random ones' % eps)
    for r in R: print('%.2f | ' % r[0] + '  '.join('%.3f %.3f' % (r[1 + 2 * i], r[2 + 2 * i]) for i in range(3)) + ' | ' + ' '.join('%.2f' % x for x in r[7:10]))
    h = R[:, 0] >= .5 - 1e-9; print('largest true value, second half of the phases (used in the proof):', np.round(R[h][:, [2, 4, 6]].max(0), 4), ' first half (seen backwards in time):', np.round(R[~h][:, [2, 4, 6]].max(0), 4), ' energy changed by at most %.2e' % R[:, 10].max()); print('certified:                                                         [2.5067 1.9703 1.2742]')
