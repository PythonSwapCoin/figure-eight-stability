"""The certified 7-variable map: python map3.py n log2(1/sc) log2(1/scl) threads K [target] -> results/map3_n<n>.npz
The stored map:  python map3.py 16 8 9 9 30 1e-25     (a larger target gives longer steps and larger error bounds)"""
import sys, time, os
os.environ['OPENBLAS_NUM_THREADS'] = '1'                                              # the matrix products run inside our own threads
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, numba
from flow3 import *


def frame(sc, scl):
    from mpmath import mpf, matrix
    f = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); g = np.load(os.path.join(HERE, '..', 'results', 'frame3d.npz')); m = lambda p: mpf(float(p[0])) + mpf(float(p[1]))
    return Frame(f['x'], f['T'], float(f['E']), c=[m(x) for x in g['c']], V=matrix([[m(g['V'][i, j]) for j in range(2)] for i in range(2)]), sc=sc, scl=scl)


def main(n, a, b, threads, K, target=1e-21):
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS)); t = time.time(); T6 = 1.0543189971543656; f0 = frame(2. ** -24, 2. ** -24); a1 = TAlg(1, 1); S, L = start(a1, f0); hs = choose_steps(S, T6, K, target)
    print(len(hs), 'steps', np.round(hs, 3)); fr = frame(2. ** -a, 2. ** -b); alg = TAlg(n, min(4, n)); print('size', alg.size, 'setup %.1f s' % (time.time() - t), flush=True)
    G, tc = gmap(alg, fr, hs, K, log=lambda *s: print(*s, flush=True))
    for i in range(7): print(i, 'nu', ' '.join('%.1e' % x for x in G[i].nu), '\n  er', ' '.join('%.1e' % x for x in G[i].er))
    np.savez(os.path.join(HERE, '..', 'results', 'map3_n%d_%g_%g.npz' % (n, a, b)), h=np.array([g.h for g in G]), l=np.array([g.l for g in G]), er=np.array([g.er for g in G]), sc=fr.sc, scl=fr.scl, n=n, tc=tc); print('total %.1f s' % (time.time() - t))


if __name__ == '__main__': main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), *map(float, sys.argv[6:7]))
