"""Theorem for nudges in any direction, n = order of the map file.
 python final3.py J map.npz threads            approximate integrals          -> results/J3_n<n>.npz
 python final3.py main map.npz threads k n2    [J o G - J] up to degree n2    -> results/main3_n<n>_<k>_<n2>.npz
 python final3.py laps map.npz k n2 eps ...    certified number of laps       -> results/laps3.json"""
import sys, time, json, os
mode, name = sys.argv[1:3]
import numba
if mode != 'laps': numba.set_num_threads(min(int(sys.argv[3]), numba.config.NUMBA_NUM_THREADS))
from bound3 import *
C1, C2, C3 = 8.93, 7.08, 5.115                                                           # constants of phys3.inbound: |z1|<=C1 eps, |z2|<=C2 eps, |lambda|<=C3 eps
RES = os.path.join(HERE, '..', 'results')


def spin_domain(D, R1, R2, s):
    """kappa on a domain that contains the image of |z1|<=R1, |z2|<=R2, |lambda|<=s"""
    f = 1.1; assert max(D.growth(R1, R2, s)) < f; return spin_ratio(f * R1, f * R2, f * s)


def certify(D, eps, fine=True):
    r1, r2, s0 = C1 * eps, C2 * eps, C3 * eps; kap = spin_ratio(1.7 * r1, 1.8 * r2, 1.15 * s0); s = s0 * (1 + kap) / (1 - kap); best = (0,)
    for g1, g2 in ((np.arange(1.04, 1.21, .04), np.arange(1.2, 1.7, .05)), (None, None)):
        if g1 is None:
            if not fine or best[0] == 0: break
            g1 = best[1] / r1 + np.arange(-.03, .031, .01); g2 = best[2] / r2 + np.arange(-.04, .041, .02)
        for a in g1:
            b = D.laps(r1, r2, s, [a], g2)
            if b[0] > best[0]: best = b
    if best[0] == 0: return None
    N, R1, R2 = best[:3]; k2 = spin_domain(D, R1, R2, s); assert k2 <= kap, (k2, kap); e = D.eval(R1, R2, s, True)
    return dict(eps=eps, r1=r1, r2=r2, s0=s0, R1=float(R1), R2=float(R2), s=float(s), kappa=float(kap), laps=float(N), gap1=float(best[3]), gap2=float(best[4]), step1=[float(x) for x in e[0]], step2=[float(x) for x in e[1]], growth=[float(x) for x in D.growth(R1, R2, s)])


if __name__ == '__main__':
    t = time.time(); alg, Gh, Gl, er, sc, scl = load(name); n = alg.n; jf = os.path.join(RES, 'J3_n%d.npz' % n)
    if mode == 'J': J = integrals(alg, Gh, n - 1)[0]; np.savez_compressed(jf, J=J); print('J ready %.0f s' % (time.time() - t))
    J = np.load(jf)['J']
    if mode == 'main':
        k, n2 = int(sys.argv[4]), int(sys.argv[5]); M, mp = main_tables(alg, Gh, J, k, n2); np.savez(os.path.join(RES, 'main3_n%d_%d_%d.npz' % (n, k, n2)), M=M, maxpairs=mp); print('main ready %.0f s' % (time.time() - t))
    if mode == 'laps':
        k, n2 = int(sys.argv[3]), int(sys.argv[4]); f = np.load(os.path.join(RES, 'main3_n%d_%d_%d.npz' % (n, k, n2))); bs = Basis(alg, light=True); D = Drift(alg, bs, Norms(bs), Gh, Gl, er, J, k, sc, scl, f['M'], f['maxpairs']); print('tables ready %.0f s' % (time.time() - t), flush=True); out = []
        for eps in map(float, sys.argv[5:]):
            c = certify(D, eps)
            if c is None: print('eps', eps, 'no domain'); continue
            c.update(n=n, k=k, n2=n2, map=name); out.append(c); f_ = lambda e: 'main %.1e tail %.1e rnd %.1e Gerr %.1e' % tuple(e[1:]); print('k %d n2 %d eps %.3e  laps %.2e  R/r %.2f %.2f kappa %.4f | q2 gap %.1e %s | q1 gap %.1e %s [%.0f s]' % (k, n2, eps, c['laps'], c['R1'] / c['r1'], c['R2'] / c['r2'], c['kappa'], c['gap2'], f_(c['step2']), c['gap1'], f_(c['step1']), time.time() - t), flush=True)
        json.dump(out, open(os.path.join(RES, 'laps3_n%d_%d_%d.json' % (n, k, n2)), 'w', newline='\n'), indent=1)
