"""End-to-end simulation of the theorem for nudges in any direction (not part of the proof, shares nothing with it except the initial state of the
figure-eight).  All three bodies are nudged in space, positions and velocities by exactly eps each, no condition on the angular momentum.  Newton's
equations are integrated (symplectic, order 8) and at 8 times per lap the distance from the figure-eight is measured:
   max_i |q_i - mu Rot x_i(phase)| , Rot = best rotation in space, mu = E0/E, best phase.      python stay3.py processes laps runs eps"""
import sys, time, multiprocessing as mp
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
# Yoshida order 8, solution D
w = np.array([0.74167036435061295344822780, -0.40910082580003159399730010, 0.19075471029623837995387626, -0.57386247111608226665638773, 0.29906418130365592384446354, 0.33462491824529818378495798, 0.31529309239676659663205666]); w0 = 1 - 2 * w.sum(); WW = np.concatenate([w, [w0], w[::-1]])
U1, V1 = 0.3471168881, 0.5327249454; PER = 6.325913982


@njit(cache=True)
def acc(q, a):
    a[:] = 0.
    for i in range(3):
        for j in range(i + 1, 3):
            r2 = 0.
            for k in range(3): r2 += (q[j, k] - q[i, k]) ** 2
            f = 1 / (r2 * np.sqrt(r2))
            for k in range(3): d = (q[j, k] - q[i, k]) * f; a[i, k] += d; a[j, k] -= d


@njit(cache=True)
def run(q, v, h, nsub, nout, WW):
    """nout outputs, nsub steps between them"""
    Q = np.zeros((nout, 3, 3)); V = np.zeros((nout, 3, 3)); a = np.zeros((3, 3)); q = q.copy(); v = v.copy()
    for o in range(nout):
        for _ in range(nsub):
            for c in WW: q += .5 * c * h * v; acc(q, a); v += c * h * a; q += .5 * c * h * v
        Q[o] = q; V[o] = v
    return Q, V


def en(q, v): return (v ** 2).sum() / 2 - sum(1 / np.linalg.norm(q[i] - q[j]) for i, j in ((0, 1), (0, 2), (1, 2)))


Q0 = np.array([[-1., 0, 0], [1, 0, 0], [0, 0, 0]]); V0 = np.array([[U1, V1, 0], [U1, V1, 0], [-2 * U1, -2 * V1, 0]]); E0 = en(Q0, V0); NS = 125
_Q, _V = run(Q0, V0, PER / 8000, 1, 8000, WW); REF = CubicSpline(np.arange(8001) / 8000 * PER, np.concatenate([Q0[None], np.r_[_Q[:-1], Q0[None]]]).reshape(8001, 9), bc_type='periodic')


def fit(q, mu, p):
    """residual vectors after the best rotation"""
    X = REF(p % PER).reshape(3, 3) * mu; U, S, Vt = np.linalg.svd(X.T @ q); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return q - X @ (U @ D @ Vt)


def track(Q, mu, phase, dt):
    """largest distance at every output, following the phase"""
    out = np.zeros(len(Q)); res = np.zeros((len(Q), 9))
    for i, q in enumerate(Q):
        phase += dt; f = lambda p: (fit(q, mu, p) ** 2).sum(); m = minimize_scalar(f, bounds=(phase - .02, phase + .02), method='bounded', options=dict(xatol=1e-9)); phase = m.x; r = fit(q, mu, phase); out[i] = np.linalg.norm(r, axis=1).max(); res[i] = r.ravel()
    return out, res, phase


def job(a):
    seed, laps, eps = a; t0 = time.time(); rng = np.random.default_rng(seed); ph = rng.uniform(0, PER); n = 4000; q, v = run(Q0, V0, ph / n, n, 1, WW); q, v = q[0], v[0]; unit = lambda x: x / np.linalg.norm(x.reshape(6, 3), axis=1).repeat(3); d = unit(rng.normal(size=18))

    def go(d, m):
        x = q + d[:9].reshape(3, 3); y = v + d[9:].reshape(3, 3); x = x - x.mean(0); y = y - y.mean(0); return x, y, E0 / en(x, y)
    if seed % 2:                                                                               # worst direction: power iteration on the linear response of the first two laps
        H = 1e-5; R = []
        for e in np.eye(18): x, y, mu = go(H * e, 1); R.append(track(run(x, y, PER / 1000, NS, 16, WW)[0], mu, ph, PER / 8)[1].ravel() / H)
        M = np.array(R).T.reshape(16, 9, 18); best = 0
        for i in range(16):
            for b in range(3):
                for _ in range(4):
                    z = unit(rng.normal(size=18)); A = M[i, 3 * b:3 * b + 3]
                    for _ in range(100): z = unit(A.T @ (A @ z))
                    f = np.linalg.norm(A @ z)
                    if f > best: best = f; d = z
    x, y, mu = go(eps * d, 1); L = np.linalg.norm(np.cross(x, y).sum(0)); top = 0.; phase = ph; hist = []; done = 0
    for m in (1, 9, 90, 900, 9000, 90000):
        m = min(m, laps - done)
        if m <= 0: break
        left = m
        while left: k = min(left, 200); Q, V = run(x, y, PER / 1000, NS, 8 * k, WW); o, _, phase = track(Q, mu, phase, PER / 8); top = max(top, o.max()); x, y = Q[-1], V[-1]; left -= k
        done += m; hist.append((done, top))
    return seed, L / eps, mu - 1, hist, en(x, y) * mu / E0 - 1, time.time() - t0


if __name__ == '__main__':
    eps = float(sys.argv[4])
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(job, [(k, int(sys.argv[2]), eps) for k in range(int(sys.argv[3]))]): print('nudge %d (%s): spin %.2f eps, change of scale %+.5f, largest distance after laps: %s | energy error %.0e [%.0f s]' % (r[0], 'worst direction' if r[0] % 2 else 'random', r[1], r[2], ', '.join('%d: %.5f' % h for h in r[3]), r[4], r[5]), flush=True)
