"""The certified map G of the figure-eight, from one crossing to the next (a sixth of the period), in approximate canonical coordinates:
python eightmap.py n K target threads -> results/G_n<n>.npz      The paper uses   python eightmap.py 20 48 1e-29 7   (about 5 minutes).
With a fifth argument 'compare' nothing is written; the result is compared with the stored map of degree 20."""
import sys, os, time
import numba, rigor
n, K, target, nt = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); numba.set_num_threads(min(nt, numba.config.NUMBA_NUM_THREADS)); rigor.NT = nt
from orbmap import *
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')

if __name__ == '__main__':
    d = np.load(os.path.join(RES, 'section_eight.npz')); E = float(d['E']); x = [tuple(map(float, a)) for a in d['x']]; T = [[tuple(map(float, a)) for a in r] for r in d['T']]
    sc = 2.0 ** -6; t = time.time(); log = lambda *a: print(round(time.time() - t, 1), *a, flush=True)
    hs = choose_steps(x, T, E, sc, 1.0543189971376990, K, target); log(len(hs), 'steps', [round(h, 4) for h in hs])
    alg = RAlg(4, n, min(n, 10)); out, T6, lam = collinear_map(alg, start(alg, x, T, E, sc), hs, K, (1, 2, 0), log=log); p = to_canonical(out, x, T, sc)
    log('error bounds per degree', ' '.join('%.1e' % e for e in np.max([g.er for g in p], axis=0))); f = os.path.join(RES, 'G_n%d.npz' % n)
    if sys.argv[5:] == ['compare']:
        from polyalg import Alg
        o = np.load(os.path.join(RES, 'G_n20.npz')); N = int(o['n']); m = min(n, N); big = Alg(4, N); I = np.nonzero(alg.deg <= m)[0]; B = np.array([big.index[tuple(q)] for q in alg.exps[I].tolist()]); dg_ = alg.deg[I]      # the same monomials in both lists
        a = np.array([g.h for g in p])[:, I]; b = np.array([g.l for g in p])[:, I]; e = np.array([g.er for g in p]); gap = np.abs((a - o['h'][:, B]) + (b - o['l'][:, B]))
        dg = np.array([gap[:, dg_ == k].sum(axis=1) for k in range(m + 1)]).T; ok = bool((dg <= e[:, :m + 1] + o['er'][:, :m + 1]).all())
        log('coefficients up to degree %d against the stored map of degree 20: largest difference %.1e, largest coefficient %.1e; differences below the sum of the two error bounds in every degree: %s' % (m, gap.max(), np.abs(a).max(), ok)); assert ok
    else: save_gps(f, p, lam=lam, sc=sc, hs=np.array(hs), K=K, T6=T6, E=E)
