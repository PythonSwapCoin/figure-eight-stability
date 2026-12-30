"""Test of the approximate conserved quantity:  |J(G(z))-J(z)| at random points |z|=R, with G(z) from a direct integration
(points.py: Cartesian, 50 digits), against the certified bound of the main code.   python residual.py procs name n nJ R ..."""
import sys, os, pickle, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from points import *
import numpy as np


def one(a):
    name, seed, R, D = a; G = name == 'G'; d = D['d']; rnd = random.Random(seed)
    z = [mpf(rnd.gauss(0, 1)) for _ in range(4)]; nr = mp.sqrt(sum(x * x for x in z)); z = [x / nr * mpf(R) for x in z]
    Tm = matrix([[mpf(a_) + mpf(b_) for a_, b_ in r] for r in D['T']]); X0 = [mpf(a_) + mpf(b_) for a_, b_ in D['X0']]
    y = Tm * matrix(z); X = [X0[i] + y[i] for i in range(4)]; m3 = mpf(d['m3'][0]) / d['m3'][1]; E = mpf(D['E'])
    q, v, t = flow(X, E, m3, d['sgn'][0], 1 if G else 2 * KC[name]); S = section(q, v, m3, (1, 2, 0) if G else (0, 1, 2))
    z1 = Tm ** -1 * matrix([S[i] - X0[i] for i in range(4)]); sc = mpf(D['sc'])

    def J(w, k):
        pw = [[mpf(1)] for _ in range(4)]
        for i in range(4):
            for _ in range(k): pw[i].append(pw[i][-1] * w[i] / sc)
        return sum((mpf(float(h)) + mpf(float(l))) * pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]] * pw[3][e[3]] for h, l, e in zip(D['Jh'], D['Jl'], D['exps']) if sum(e) <= k)
    return seed, R, [(k, float(abs(J(list(z1), k) - J(z, k)))) for k in D['ks']], float(mp.sqrt(sum(x * x for x in z1)))


if __name__ == '__main__':
    procs, name, n, nJ = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); Rs = [float(x) for x in sys.argv[5:]]
    from certify import load, loadG
    from canon import canonical
    from apint import integrals, U, UP
    import numba; numba.set_num_threads(min(3, numba.config.NUMBA_NUM_THREADS))
    G = name == 'G'; p, T, sc = loadG(n) if G else load(name, n); RES = os.path.join(HERE, '..', 'results')
    jet = None if G else pickle.load(open(os.path.join(RES, 'jet_%s.pkl' % name), 'rb')); d = pickle.load(open(os.path.join(RES, 'orbit_%s.pkl' % ('eight' if G else name)), 'rb'))
    g, al, dal, sc1, info = canonical(p, T, sc, jet, log=lambda *a: None); J, eJ, out, bl = integrals(g, al, dal, nJ, log=None)
    pair = lambda x: (float(x[0]), float(x[1])); X0 = [pair(x) for x in d['X'][0]]; E = d['E']
    if G:
        f = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); X0 = [pair(x) for x in f['x']]; E = float(f['E'])
    if jet:                                                   # centre = exact fixed point (to 1e-50)
        X0 = [(float(mpf(x)), float(mpf(x) - mpf(float(mpf(x))))) for x in jet['X0']]
    Jw = J[0] + J[1]; ks = [o['k'] for o in out if o['k'] >= 6]
    D = dict(d=dict(m3=d['m3'], sgn=d['sgn']), T=[[pair(T[i][j]) for j in range(4)] for i in range(4)], X0=X0, E=float(E), sc=float(sc1), Jh=Jw[0].tolist(), Jl=Jw[1].tolist(), exps=[tuple(e) for e in bl.alg.exps.tolist()], ks=ks)

    def bound(k, R):                                          # certified bound of |J o G - J| on |z|<=R (as in apint.table, mode float)
        o = next(o for o in out if o['k'] == k); lam = R / sc1 * (1 + 1e-12); e = o['ef'].sum(axis=0); a = o['acc'][0] + o['acc'][1]
        r = lam ** (n + 1) * e[-1] + sum(lam ** q * (bl.ball_norm(a, q) + e[q]) for q in range(k + 1, n + 1)) + sum(lam ** q * o['low'][:, q].sum() for q in range(3, k + 1)); return r
    import multiprocessing as mpc
    worst = {}
    with mpc.get_context('spawn').Pool(procs) as pool:
        for seed, R, vals, r1 in pool.imap_unordered(one, [(name, 500 + i, R, D) for R in Rs for i in range(6)], chunksize=1):
            for k, v in vals: worst[R, k] = max(worst.get((R, k), 0), v)
    for R in Rs:
        print('%s R=%.2e  largest |J(G z)-J(z)| / certified bound (6 random points): ' % (name, R) + '  '.join('k=%d %.1e/%.1e%s' % (k, worst[R, k], bound(k, R) * 1, '' if worst[R, k] <= bound(k, R) else ' VIOLATED') for k in ks), flush=True)
