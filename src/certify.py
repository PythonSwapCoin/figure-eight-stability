"""Certified normal form + Theorem 2 for one orbit:  python certify.py name n n0 [threads]
reads results/P_<name>_n<n>.npz (return map P^K), writes results/nf_<name>.pkl"""
import sys, os, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
sys.path.insert(0, HERE)
import numba
import numpy as np
from normalize import *
from canon import canonical
from flowr import load_gps
from rigor import RAlg, GP
from compose import rescale


def load(name, n):
    f = np.load(os.path.join(RES, 'P_%s_n%d.npz' % (name, n)))
    alg = RAlg(4, int(f['n']), int(f['D0']))
    # the file stores  x -> P(sc s x)/sc  (s a power of two); divide the output by s to get equal units on both sides
    J = np.array([[f['h'][i][alg.index[tuple(int(a == j) for a in range(4))]] for j in range(4)] for i in range(4)])
    q = 2.0 ** -round(np.log2(abs(np.linalg.det(J))) / 4)
    if 'unit' in f.files and int(f['unit']) == 1:
        q = 1.0
    p = [GP(alg, f['h'][j] * q, f['l'][j] * q, f['er'][j] * q) for j in range(4)]
    T = [[tuple(map(float, a)) for a in r] for r in f['T']]
    return p, T, float(f['sc'])


def loadG(n):
    p, d = load_gps(os.path.join(RES, 'G_n%d.npz' % n)); f = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz'))
    return p, [[tuple(map(float, a)) for a in r] for r in f['T']], float(d['sc'])


def main(name, n, n0, log=print):
    t = time.time()
    if name.startswith('G'):                              # figure-eight, sixth of a period: results/G_n<n>.npz
        p, T, sc = loadG(n); jet = None
    else:
        p, T, sc = load(name, n); f = os.path.join(RES, 'jet_%s.pkl' % name)
        jet = pickle.load(open(f, 'rb')) if os.path.exists(f) else None
    g, al, dal, sc, info = canonical(p, T, sc, jet, log=log)
    k = [(abs(a * al[0] + b * al[1] - mp.nint(a * al[0] + b * al[1])), a, b) for a in range(-n0, n0 + 1) for b in range(-n0, n0 + 1) if 0 < abs(a) + abs(b) <= n0]
    m = min(k); log('closest resonance up to order %d: |%d a1 + %d a2 - integer| = %s' % (n0, m[1], m[2], mp.nstr(m[0], 6)))
    alg = CAlg(n0); G = embed(alg, from_real(CAlg(n), g))
    log('graded norms', ' '.join('%.1e' % x for x in np.max([x.bar() for x in G], axis=0)))
    r = normalize(alg, G, al, dal, n0, log=log)
    R = sc * r['rho']; Nc, Nr = r['Nc'], r['Nr']
    log('time %.1f  final radius %.3e  phi tail %.1e' % (time.time() - t, R, r['phi'][-1]))
    for d in (2, 3):
        log('  '.join('N[%d,%d]=%.12g+-%.0e' % (a, d - a, Nc[a, d - a] / R ** (2 * d - 2), Nr[a, d - a] / R ** (2 * d - 2)) for a in range(d, -1, -1)))
    A11, A12, A22 = 2 * Nc[2, 0] / R ** 2, Nc[1, 1] / R ** 2, 2 * Nc[0, 2] / R ** 2
    log('twist determinant', A11 * A22 - A12 ** 2)
    pickle.dump((r, sc, [mp.nstr(a, 40) for a in al], dal, info), open(os.path.join(RES, 'nf_%s_%d.pkl' % (name, n0)), 'wb'))


if __name__ == '__main__':
    numba.set_num_threads(min(int(sys.argv[4]) if len(sys.argv) > 4 else 4, numba.config.NUMBA_NUM_THREADS))
    np.set_printoptions(linewidth=180, precision=3)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), log=lambda *a: print(*a, flush=True))
