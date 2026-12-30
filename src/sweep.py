"""Largest starting radius r for which the figure-eight is certified to stay inside radius R for a wanted number of laps.
python sweep.py  -> results/sweep_G.pkl : N(r,R) on a grid of R and ratios r/R (same enclosures as laps.py)"""
import sys, os, time, pickle
import numba
from laps import *
if __name__ == '__main__':
    numba.set_num_threads(min(int(sys.argv[1]) if len(sys.argv) > 1 else 3, numba.config.NUMBA_NUM_THREADS)); t = time.time()
    p, T, sc = loadG(20); g, al, dal, sc, info = canonical(p, T, sc, None, log=print)
    J, eJ, out, bl = integrals(g, al, dal, 20, log=None); print('integrals', time.time() - t, flush=True)
    gb = np.max([x.bar() for x in g], axis=0); Rs = np.arange(20, 71) * 1e-4; ratios = np.array([.5, .6, .7, .75, .8, .85, .9, .92, .94, .96, .98]); N = np.zeros((len(ratios), len(Rs))); kb = N.copy()
    for a, q in enumerate(ratios):
        for k, v in table(J, eJ, out, bl, sc, Rs, (1., 1.), q, 'float', gb) + table(J, eJ, out, bl, sc, Rs, (1., 1.), q, 'exact', gb):
            v = np.array(v) / 6; w = v > N[a]; N[a][w] = v[w]; kb[a][w] = k
    pickle.dump(dict(Rs=Rs, ratios=ratios, N=N, k=kb), open(os.path.join(RES, 'sweep_G.pkl'), 'wb'))
    age = 13.8e9 / 1.0068
    for want in (1e8, age / 10, age, 3 * age, 10 * age, 30 * age, 100 * age, 1e13, 1e15):
        best = max(((ratios[a] * Rs[b], Rs[b], N[a, b], kb[a, b]) for a in range(len(ratios)) for b in range(len(Rs)) if N[a, b] >= want), default=None)
        if best is None: print('want %.2e laps: not reached for any R of this grid (largest N %.2e)' % (want, N.max())); continue
        print('want %.2e laps: r=%.4e  R=%.4e  N=%.3e  k=%d   eps=r/9.33=%.3e -> %.0f km, %.2f m/s' % ((want,) + best + (best[0] / 9.33, best[0] / 9.33 * 1.495978707e8, best[0] / 9.33 * 29784.7)))
