"""Fixed, rounded parameters of the exponential theorem for each orbit -> results/final.json ;  main-code check of (C1)-(C12)."""
import json, pickle, os, sys
from theorem2 import *
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
SET = {
 'eight': ('nf_G_20.pkl', dict(lam=.576, g=.165, sig=.33, sf=.003, se=.003, vs=.022, t1=.5, Lam=13900, cube=.69, th=.021, ew=.015, b=.0644), 2.7e-4, 300),
 'm97_80': ('nf_m97_80_18.pkl', dict(lam=.69, g=.165, sig=.683, sf=.003, se=.003, vs=.02, t1=.5, Lam=1270, cube=.98, th=.02, ew=.049, b=.824), 3.0e-5, 200),
 'moth2': ('nf_moth2_18.pkl', dict(lam=1.25, g=.165, sig=1.15, sf=.003, se=.003, vs=.02, t1=.5, Lam=22900, cube=.967, th=.02, ew=.018, b=.9), 5.6e-7, 100),
 'moth1': ('nf_moth1_18.pkl', dict(lam=.937, g=.165, sig=.5, sf=.2, se=.003, vs=.02, t1=.5, Lam=242, cube=.0668, th=.5, ew=.1, b=.7), 1.29e-4, 100),
 'bumblebee': ('nf_bumblebee_18.pkl', dict(lam=.821, g=.165, sig=.5, sf=.1, se=.003, vs=.02, t1=.5, Lam=1250, cube=.0534, th=.5, ew=.1, b=.7), 4.88e-6, 100),
 'h9': ('nf_h9_18.pkl', dict(lam=.453, g=.165, sig=.41, sf=.0078, se=.0055, vs=.02, t1=.5, Lam=400, cube=.98, th=.02, ew=.0737, b=.12), 2.82e-6, 100),
 'h10': ('nf_h10_18.pkl', dict(lam=.65, g=.167, sig=.58, sf=.0031, se=.0045, vs=.021, t1=.5, Lam=14800, cube=.83, th=.0205, ew=.0183, b=.0724), 4.1e-6, 200),
 'butterfly3': ('nf_butterfly3_18.pkl', dict(lam=.914, g=.165, sig=.5, sf=.1, se=.003, vs=.02, t1=.5, Lam=1130, cube=.07, th=.5, ew=.1, b=.7), 1.94e-6, 100),
 'm31_16': ('nf_m31_16_18.pkl', dict(lam=.958, g=.165, sig=.548, sf=.476, se=.00307, vs=.0357, t1=.5, Lam=368, cube=.697, th=.921, ew=.363, b=.0946), 4.38e-5, 100),
}


def one(nf, par, kap, K0):
    d = pickle.load(open(os.path.join(RES, nf), 'rb')); tw = Twist(d[0], d[1])
    for i in range(12):                                      # back off kappa in steps of one per cent until all conditions hold
        k = float('%.3g' % (kap * .99 ** i))
        try:
            t = Thm2(tw, par, k, K0)
        except AssertionError as x:
            bad = x; continue
        if t.ok(): return t, k
        bad = t.bad
    raise AssertionError(bad)


if __name__ == '__main__':
    path = os.path.join(RES, 'final.json'); fin = json.load(open(path)) if os.path.exists(path) else {}
    for nm in sys.argv[1:] or SET:
        nf, par, kap, K0 = SET[nm]
        if par is None: continue
        t, k = one(nf, par, kap, K0); q = dict(par); q['bz'] = float('%.6g' % float(t.bz * mpf('.99999'))) if not t.definite else 0.01
        C = float(mp.sqrt(t.R2.at(K0)) / t.r0 ** (mpf(1) / 3) * mp.sqrt(1 + 1 / mpf(K0)))
        fin[nm] = dict(nf=nf, par=q, kap=k, K0=K0, definite=t.definite)
        json.dump(fin, open(path, 'w', newline='\n'), indent=1)
        print('%-9s kap %.4g  c=%.6e  r0=%.6e  C=%.6e  ' % (nm, k, float(t.p['lam'] * t.kap), float(t.r0), C),
              ', '.join('%s %.3f' % (a.split()[0], float(v.at(K0))) for a, v in sorted(t.Q.items(), key=lambda z: -z[1].at(K0))[:4]))
