"""Where the numbers in results/frame3d.npz come from: the shift c and the axes V that bring the linear part of the seven-variable map at the
figure-eight to (l1,l2,l3) -> (l1,-l2,-l3) and two rotations.  As in src/section.py nothing has to be proved about them; their errors are
enclosed with the map (map3.py).      python frame.py        compares with the stored file;      python frame.py write   writes it"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); FILE = os.path.join(HERE, '..', 'results', 'frame3d.npz')
import numpy as np
from flow3 import *
import mpmath as mp
from mpmath import mpf, matrix


def linear(fr, hs, K, alg):
    S, L = start(alg, fr); G, tc = gmap(alg, fr, hs, K, log=lambda *a: None); return matrix([[mpf(g.h[alg.unit(i)]) + mpf(g.l[alg.unit(i)]) for i in range(7)] for g in G])


def compute(log=print):
    f = np.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); X0, T, E = f['x'], f['T'], float(f['E']); T6 = 1.0543189971543656; K = 30; alg = TAlg(1, 1); sc = 2. ** -24
    fr = Frame(X0, T, E, sc=sc, scl=sc); S, L = start(alg, fr); hs = choose_steps(S, T6, K, 1e-23); M = linear(fr, hs, K, alg); mp.mp.prec = 220
    R = matrix([[M[3 + i, 3 + j] for j in range(4)] for i in range(4)]); c = -mp.lu_solve(R + mp.eye(4), matrix([M[3 + i, 2] for i in range(4)]))          # (R+1)c = -m
    th = mp.atan2(M[0, 1] + M[1, 0], M[0, 0] - M[1, 1]) / 2; V = matrix([[mp.cos(th), -mp.sin(th)], [mp.sin(th), mp.cos(th)]])
    fr = Frame(X0, T, E, c=list(c), V=V, sc=sc, scl=sc); M = linear(fr, hs, K, alg); W = mp.eye(7); W[1, 1] = W[2, 2] = -1
    for j in range(2):
        a = 2 * mp.pi * (mpf(float(f['rot'][j][0])) + mpf(float(f['rot'][j][1]))); W[3 + j, 3 + j] = W[5 + j, 5 + j] = mp.cos(a); W[3 + j, 5 + j] = -mp.sin(a); W[5 + j, 3 + j] = mp.sin(a)
    log('largest entry of (linear part of the map) - (normal form): %s' % mp.nstr(max(abs(x) for x in M - W), 3)); return fr, c, V, hs, T6


if __name__ == '__main__':
    fr, c, V, hs, T6 = compute(); new = dict(c=np.array([fr.sp(x) for x in c]), V=np.array([[fr.sp(V[i, j]) for j in range(2)] for i in range(2)]), hs=np.array(hs), T6=T6)
    if sys.argv[1:] == ['write']: np.savez(FILE, **new); print('written')
    else:
        old = np.load(FILE); D = lambda p: mpf(float(p[0])) + mpf(float(p[1])); dist = lambda a, b: max(abs(D(p) - D(q)) for p, q in zip(a.reshape(-1, 2), b.reshape(-1, 2)))
        print('largest differences to the stored numbers: c %s, V %s' % tuple(mp.nstr(dist(new[k], old[k]), 2) for k in ('c', 'V')))
