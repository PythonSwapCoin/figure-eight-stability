"""What does radius r mean for the three stars?  Numerical (not rigorous) translation:
nudge positions/velocities of the figure-eight at any phase by at most eps (each body, position and velocity, units of
the orbit: outer bodies start 2 apart), planar, total angular momentum kept zero.  Returns |z| of the first section point."""
import os, sys, pickle, itertools
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
f = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); E0 = float(f['E']); X0 = f['x'][:, 0]; T = f['T'][:, :, 0]; Ti = np.linalg.inv(T)
PER = 6.325913982917769983656415


def rhs(t, s):
    q = s[:6].reshape(3, 2); a = np.zeros((3, 2))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = q[j] - q[i]; g = d / (d @ d) ** 1.5; a[i] += g; a[j] -= g
    return np.concatenate([s[6:], a.ravel()])


area = lambda t, s: (s[2] - s[0]) * (s[5] - s[1]) - (s[3] - s[1]) * (s[4] - s[0])
en = lambda s: .5 * (s[6:] @ s[6:]) - sum(1 / np.linalg.norm(s[2 * i:2 * i + 2] - s[2 * j:2 * j + 2]) for i, j in ((0, 1), (0, 2), (1, 2)))
ang = lambda s: sum(s[2 * i] * s[7 + 2 * i] - s[2 * i + 1] * s[6 + 2 * i] for i in range(3))


def start():
    Q1, Q2, P1, P2 = X0; w = np.sqrt(2 * (E0 + 1 / Q1 + 1 / Q2 + 1 / (Q1 - Q2) - ((P1 + P2) ** 2 + P1 ** 2 + P2 ** 2) / 2) / 1.5); r = -Q2 / Q1
    # transverse velocities (b2,b3) with L=0:  b2=r b3, |b1|=|b2+b3|
    b3 = w * np.sqrt(1.5 / ((1 + r) ** 2 + r * r + 1)); b2 = r * b3
    s = np.array([0, 0, Q1, 0, Q2, 0, -(P1 + P2), -(b2 + b3), P1, b2, P2, b3]); q = s[:6].reshape(3, 2); q -= q.mean(0)
    return s


def section(s, lab, flip):
    q = s[:6].reshape(3, 2)[list(lab)]; v = s[6:].reshape(3, 2)[list(lab)]; v = v - v.mean(0)
    e = en(np.concatenate([q.ravel(), v.ravel()])); lam = e / E0                     # rescale to the reference energy
    A = q[1] - q[0]; L = np.linalg.norm(A); u = A / L
    return np.array([L * lam, (q[2] - q[0]) @ u * lam, v[1] @ u / lam ** .5, v[2] @ u / lam ** .5])


def zval(s, info=None):
    """flow to the next collinear instant, find the labelling, return local coordinates"""
    s = s.copy(); v = s[6:].reshape(3, 2); v -= v.mean(0)
    ev = lambda t, y: area(t, y); ev.terminal = True
    o = solve_ivp(rhs, (0, 3), s, method='DOP853', rtol=1e-13, atol=1e-13, events=ev, first_step=1e-3) if abs(area(0, s)) > 1e-9 else None
    y = o.y_events[0][0] if o is not None else s
    if info is None:
        c = [(np.abs(section(y, lab, 0) - X0).max(), lab) for lab in itertools.permutations(range(3))]
        return min(c)
    return Ti @ (section(y, info, 0) - X0)


if __name__ == '__main__':
    s0 = start(); print('energy', en(s0) - E0, 'ang. momentum', ang(s0)); best = []; H = 1e-5
    for ph in np.linspace(.02, .98, 9):
        s = solve_ivp(rhs, (0, ph * PER / 6), s0, method='DOP853', rtol=1e-13, atol=1e-13).y[:, -1]
        err, lab = zval(s); gL = np.array([(ang(s + H * e) - ang(s - H * e)) / (2 * H) for e in np.eye(12)])
        A = np.array([(zval(s + H * e, lab) - zval(s - H * e, lab)) / (2 * H) for e in np.eye(12)]).T
        # sup of |A d| over |dx_i|<=1, |dv_i|<=1 with gL.d=0:  alternate maximisation from random starts
        rng = np.random.default_rng(0); top = 0
        for _ in range(10):
            d = rng.normal(size=12)
            for _ in range(20):
                g = A.T @ (A @ d)
                # maximise g.d over the product of discs with gL.d=0 by bisection on the multiplier
                def D(mu):
                    x = (g - mu * gL).reshape(6, 2); n = np.linalg.norm(x, axis=1, keepdims=True); return (x / np.maximum(n, 1e-300)).ravel()
                lo, hi = -300., 300.
                for _ in range(45):
                    mu = (lo + hi) / 2
                    if gL @ D(mu) > 0: lo = mu
                    else: hi = mu
                d = D(lo)
            top = max(top, np.linalg.norm(A @ d))
        best.append((top, ph, err, lab, [np.linalg.norm(A[:, 2 * i:2 * i + 2], 2) for i in range(6)]))
    for b in best:
        print('phase %.3f  worst |z|/eps = %.3f  (match %.1e, labels %s)  single body: position %s velocity %s' % (b[1], b[0], b[2], b[3], np.round(b[4][:3], 2), np.round(b[4][3:], 2)))
    w = max(b[0] for b in best); one = max(max(b[4]) for b in best)
    print('worst over phases: all bodies nudged by eps in position and velocity: |z| <= %.3f eps ; only one position or one velocity: <= %.3f eps' % (w, one))
    for r in (1.5e-3, 1e-3, 5e-4):
        print('r=%.1e: eps = %.3e (all), %.3e (one)' % (r, r / w, r / one))
