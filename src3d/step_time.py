"""Certified bounds of the time between two crossings of the section, for all motions with the energy of the figure-eight that cross it with |z1|<=R1, |z2|<=R2, |lambda|<=s.
python step_time.py  -> results/step_time.json   (domain of Theorem "any direction", and the ball |z|<=0.0028 of the planar theorem)"""
import sys, os, json, math, time
os.environ.setdefault('NUMBA_NUM_THREADS', '4'); os.environ['OPENBLAS_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from flow3 import *
from map3 import frame
T6 = 1.0543189971543656


def bounds(R1, R2, s, n=4, K=28):
    """|time - T6| <= dev  on the domain; the scaled variables x_j,y_j are z_j/R2 (so |z1| <= rho = R1/R2 <= 1), e_i = lambda_i/s"""
    fr = frame(R2, s); alg = TAlg(n, n); ser = Ser(alg, K, 1); S, L = start(alg, fr); dy = lambda x: math.floor(x * 2 ** 30) / 2 ** 30; hs = [dy(T6 / 17)] * 17; S = propagate(ser, S, hs, log=lambda *a: None)[0]; t0 = sum(hs); h = .0625
    crossing(ser, S, h, log=lambda *a: None); tau, G = crossing.time; c = np.abs(tau.h) + np.abs(tau.l); rho = R1 / R2; assert rho <= 1
    lin = math.hypot(c[alg.unit(3)], c[alg.unit(5)]) * rho + math.hypot(c[alg.unit(4)], c[alg.unit(6)]) + math.sqrt(sum(c[alg.unit(i)] ** 2 for i in range(3))); high = float(c[alg.deg >= 2].sum()); err = float(G.sum())
    mid = t0 + h * float(tau.h[0]); dev = h * (lin + high + err) * (1 + 1e-9) + 1e-12; return mid, dev, h * lin, h * high, h * err


if __name__ == '__main__':
    t = time.time(); out = {}
    for name, dom in (('any', (.00159, .00169, .00089)), ('plane', (.0028, .0028, 1e-6))):
        mid, dev, lin, high, err = bounds(*dom); out[name] = dict(R1=dom[0], R2=dom[1], s=dom[2], tmin=mid - dev, tmax=mid + dev); print('%s: time between crossings %.6f +- %.6f  (linear part %.6f, higher %.6f, error %.1e), i.e. at least %.4f of the sixth of the period [%.0f s]' % (name, mid, dev, lin, high, err, (mid - dev) / T6, time.time() - t), flush=True)
    json.dump(out, open(os.path.join(HERE, '..', 'results', 'step_time.json'), 'w', newline='\n'), indent=1)
