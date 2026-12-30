"""Certified lap numbers N(r,R) from approximate integrals:  python laps.py name n nJ [threads]
name G: figure-eight, sixth of a period (6 iterations = 1 lap); otherwise P^K (1 iteration = 1 lap).
Writes results/laps_<name>.pkl:  sc, and per truncation order k the bounds in both modes on a grid of radii."""
import sys, os, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
sys.path.insert(0, HERE)
import numba
import numpy as np
from apint import *
from canon import canonical
from certify import load, loadG


def run(name, n, nJ, ratio=.5, log=print):
    t = time.time()
    if name == 'G':
        p, T, sc = loadG(n); jet = None; per = 6
    else:
        p, T, sc = load(name, n); f = os.path.join(RES, 'jet_%s.pkl' % name); per = 1
        jet = pickle.load(open(f, 'rb')) if os.path.exists(f) else None
    g, al, dal, sc, info = canonical(p, T, sc, jet, log=log)
    J, eJ, out, bl = integrals(g, al, dal, nJ, log=None)
    if name == 'G':
        Rs = np.array([1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 1.5e-3, 2e-3, 2.5e-3, 3e-3, 3.5e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3])
    else:
        Rs = sc * np.array([.01, .02, .05, .1, .2, .35, .5, .7, .85, 1.0]) * (1 - 1e-9)
    gb = np.max([x.bar() for x in g], axis=0)
    F = table(J, eJ, out, bl, sc, Rs, (1., 1.), ratio, 'float', gb); X = table(J, eJ, out, bl, sc, Rs, (1., 1.), ratio, 'exact', gb)
    res = dict(name=name, sc=sc, Rs=Rs, ratio=ratio, float={k: np.array(a) / per for k, a in F}, exact={k: np.array(a) / per for k, a in X}, al=[mp.nstr(a, 40) for a in al])
    pickle.dump(res, open(os.path.join(RES, 'laps_%s.pkl' % name), 'wb'))
    log('%s sc=%.4e time %.0f   laps for r = %.2g R' % (name, sc, time.time() - t, ratio))
    best = np.max([a for a in list(res['float'].values()) + list(res['exact'].values())], axis=0)
    log('   R    ' + ' '.join('%8.1e' % R for R in Rs)); log('   best ' + ' '.join('%8.1e' % x if x > 0 else '   -    ' for x in best))
    for k in sorted(res['exact']):
        log('   k=%2d exact ' % k + ' '.join('%8.1e' % x if x > 0 else '   -    ' for x in res['exact'][k]))
    return res


if __name__ == '__main__':
    numba.set_num_threads(min(int(sys.argv[4]) if len(sys.argv) > 4 else 4, numba.config.NUMBA_NUM_THREADS))
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), log=lambda *a: print(*a, flush=True))
