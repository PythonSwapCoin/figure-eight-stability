"""Where the numbers in results/section_eight.npz come from: energy E (a fixed floating-point number), fixed point X*, symplectic frame T and
rotation numbers of the map G of the figure-eight, all rounded to double-double (about 32 digits).  Newton's method from the starting
velocities in the problem statement, then the eigenvectors of DG.  Nothing here has to be proved: the proof treats these numbers as given
and encloses their errors (canon.py).      python section.py        compares with the stored file;      python section.py write   writes it"""
import os, sys
import numpy as np
from mpmath import mp, mpf, matrix
from flowr import *
mp.dps = 50; HERE = os.path.dirname(os.path.abspath(__file__)); FILE = os.path.join(HERE, '..', 'results', 'section_eight.npz')
E = -1.2871419956318602; alg = RAlg(4, 2); D = lambda a, b=0.: mpf(float(a)) + mpf(float(b)); ix = [alg.index[tuple(int(a == i) for a in range(4))] for i in range(4)]


def split(x): hi = float(x); return hi, float(x - mpf(hi))


def G(x, sc=2. ** -30):
    """value and derivative of the map from one crossing to the next, bodies relabelled (1,2,3)->(2,3,1)"""
    gs = []
    for i in range(4):
        g = GP.const(alg, *split(x[i])); g.h[ix[i]] = sc; gs.append(GP(alg, g.h, g.l))
    out, t6, _ = collinear_map(alg, section_start(alg, *gs, E), [.0703] * 15 + [.03], 56, (1, 2, 0), log=lambda *a: None)
    return [D(o.h[0], o.l[0]) for o in out], matrix([[D(o.h[j], o.l[j]) / mpf(sc) for j in ix] for o in out]), t6


def compute(log=print):
    x = [mpf(2), mpf(1), mpf('0.347117'), mpf('-0.694234')]                                   # u = 0.347117 from the statement of the problem
    for it in range(6):
        v, J, t6 = G(x); dx = mp.lu_solve(mp.eye(4) - J, matrix([v[i] - x[i] for i in range(4)])); x = [x[i] + dx[i] for i in range(4)]
        log('Newton step %d: %s' % (it + 1, mp.nstr(mp.norm(dx), 3)))
        if mp.norm(dx) < mpf(10) ** -30: break
    v, J, t6 = G(x); log('residual %s, period %.15g' % (mp.nstr(max(abs(v[i] - x[i]) for i in range(4)), 3), 6 * t6))
    S = matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]]); lam, V = mp.eig(J); T = matrix(4, 4); rot = []
    for j, (ang, w) in enumerate(sorted([(mp.arg(lam[i]), V[:, i]) for i in range(4) if mp.im(lam[i]) > 0], key=lambda c: c[0])):
        w = w * (abs(w[j]) / w[j]); re, im = w.apply(mp.re), w.apply(mp.im); s = (re.T * S * im)[0]; sg = 1 if s > 0 else -1; c = 1 / mp.sqrt(abs(s))
        for i in range(4): T[i, j] = re[i] * c; T[i, 2 + j] = sg * im[i] * c
        rot.append(-sg * ang / (2 * mp.pi))
    log('rotation numbers', *[mp.nstr(r, 25) for r in rot]); log('T is symplectic up to', mp.nstr(mp.norm(T.T * S * T - S), 3)); return x, T, rot


if __name__ == '__main__':
    x, T, rot = compute(); new = dict(E=E, x=np.array([split(a) for a in x]), T=np.array([[split(T[i, j]) for j in range(4)] for i in range(4)]), rot=np.array([split(r) for r in rot]))
    if sys.argv[1:] == ['write']: np.savez(FILE, **new); print('written')
    else:
        old = np.load(FILE); dist = lambda a, b: max(abs(D(*p) - D(*q)) for p, q in zip(a.reshape(-1, 2), b.reshape(-1, 2)))
        print('same energy:', float(old['E']) == E, '| largest differences to the stored numbers: x %s, T %s, rot %s' % tuple(mp.nstr(dist(new[k], old[k]), 2) for k in ('x', 'T', 'rot')))
