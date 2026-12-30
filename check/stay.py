"""End-to-end simulation of Theorem 4 (not part of the proof; uses nothing from the proof except the initial state of the figure-eight).
Nudge all three bodies in position and velocity by exactly eps = 2.5e-4 in the plane with zero angular momentum about the centre of mass, integrate
Newton's equations, and at many times measure the distance from the figure-eight:
    min over phase and rotation of  max_i |q_i - mu Rot x_i(phase)| ,   mu = E0/E  the change of scale fixed by the energy.
    python stay.py processes laps runs"""
import sys, time, multiprocessing as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from nudge import rhs, start, en, ang, zval, E0, PER
EPS = 2.5e-4
cx = lambda s: s[..., 0:6:2] + 1j * s[..., 1:6:2]


def nudged(seed):
    """random phase and nudge; odd seeds: the nudge that moves the section point most (alternate maximisation), even seeds: random directions"""
    rng = np.random.default_rng(seed); ph = rng.uniform(0, PER); s0 = start(); s = solve_ivp(rhs, (0, ph), s0, method='DOP853', rtol=1e-13, atol=1e-13).y[:, -1] if ph else s0
    com = lambda y: (y.reshape(2, 3, 2) - y.reshape(2, 3, 2).mean(1, keepdims=True)).ravel(); L = lambda y: ang(com(y))
    unit = lambda x: (x.reshape(6, 2) / np.linalg.norm(x.reshape(6, 2), axis=1, keepdims=True)).ravel()
    d = unit(rng.normal(size=12))
    if seed % 2:
        H = 1e-5; lab = zval(s)[1]; A = np.array([(zval(s + H * e, lab) - zval(s - H * e, lab)) / (2 * H) for e in np.eye(12)]).T; gL = np.array([(ang(s + H * e) - ang(s - H * e)) / (2 * H) for e in np.eye(12)])
        for _ in range(60):
            g = A.T @ (A @ d); lo, hi = -300., 300.
            for _ in range(60):
                mu = (lo + hi) / 2; d = unit(g - mu * gL); lo, hi = (mu, hi) if gL @ d > 0 else (lo, mu)
    # make the angular momentum exactly zero by turning the last velocity nudge, all lengths stay equal to eps
    y = lambda a: s + EPS * np.concatenate([d[:10], [np.cos(a), np.sin(a)]]); a0 = np.arctan2(d[11], d[10]); f = lambda a: L(y(a)); G = np.linspace(0, 2 * np.pi, 721); v = np.array([f(a) for a in G]); c = [i for i in range(720) if v[i] * v[i + 1] <= 0]
    if not c: return nudged(seed + 1000)                                                    # this nudge cannot be balanced: take another one
    i = min(c, key=lambda i: abs(np.angle(np.exp(1j * (G[i] - a0))))); lo, hi = G[i], G[i + 1]
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) * f(lo) > 0 else (lo, m)
    y1 = y(lo); n = np.linalg.norm((y1 - s).reshape(6, 2), axis=1); return com(y1), ph, n


def job(a):
    seed, laps = a; t0 = time.time(); s, ph, n = nudged(seed); mu = E0 / en(s)
    ref = solve_ivp(rhs, (0, 1.2 * PER), start(), method='DOP853', rtol=1e-13, atol=1e-13, dense_output=True).sol
    x = lambda p: cx(ref(np.atleast_1d(np.mod(p, PER))).T)
    def dist(q, p):
        X = x(p) * mu; r = (q * X.conj()).sum(-1); return np.abs(q - X * (r / abs(r))[:, None]).max(-1)
    phase, top, per_sample, t, hist = ph, 0., 8, 0., []
    for k in range(laps):
        o = solve_ivp(rhs, (0, PER), s, method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
        for u in (np.arange(per_sample) + .5) / per_sample * PER:
            q = cx(o.sol(u)[None]); g = phase + u + np.linspace(-.05, .05, 41); D = np.array([dist(q, p)[0] for p in g]); j = int(D.argmin()); m = minimize_scalar(lambda p: dist(q, p)[0], bounds=(g[max(j - 1, 0)], g[min(j + 1, 40)]), method='bounded', options=dict(xatol=1e-7))
            top = max(top, m.fun); phase = m.x - u
        s = o.y[:, -1]
        if k + 1 in (1, 10, 100, 1000, 10000) or k + 1 == laps: hist.append((k + 1, top))
    return seed, n.min(), n.max(), mu - 1, hist, en(s) * mu / E0 - 1, ang(s), time.time() - t0


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(job, [(k, int(sys.argv[2])) for k in range(int(sys.argv[3]))]):
            print('nudge %d (%s): lengths %.6e..%.6e, change of scale %+.5f, largest distance after laps: %s  | energy error %.0e, angular momentum %.0e [%.0f s]' % (r[0], 'worst direction' if r[0] % 2 else 'random', r[1], r[2], r[3], ', '.join('%d: %.5f' % h for h in r[4]), r[5], r[6], r[7]), flush=True)
