"""Rigorous return map P^K of an orbit:  python maprun.py procs n D0 name[:scexp] ...
(degree n; double-double coefficients up to degree D0, plain doubles above; scale 2^-scexp, chosen automatically if not given)
The stored maps:  python maprun.py 10 12 6 eight:6 moth1 moth2 butterfly3 h9 h10 m97_80 m31_16     and     python maprun.py 10 8 5 bumblebee
pieces in parallel (step sizes chosen by a cheap linear run), then composition."""
import os, sys, time, pickle
os.environ['NUMBA_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
sys.path.insert(0, HERE)
import numpy as np
import rigor; rigor.NT = 1
from pieces import *
from compose import compose, rescale
from rigor import RAlg, GP


def one(job):
    i, args, tr = job
    X, T, sgn, X1, T1, E, m3, sc, tend, K, target, n, D0, hs = args
    for q in range(tr):
        try:
            hs = piece_steps(X, T, E, sgn, Fr(*m3), sc, tend, K, target * 1e-3 ** q, n=1)
            r = run_piece((X, T, sgn, X1, T1, E, m3, sc, tend, K, target, n, D0, hs)); r['i'] = i
            return r
        except AssertionError as e:
            err = e
    return dict(i=i, fail=str(err)[:200])


def dmin(name):
    return dict(eight=.69, moth1=.0795, moth2=.0497, butterfly3=.0083, bumblebee=.0119, h9=.0294, h10=.408, m97_80=.0792, m31_16=.0408)[name]


def run(name, pool, n, D0, se=None, K=44, log=print):
    d = pickle.load(open(os.path.join(RES, 'orbit_%s.pkl' % name), 'rb')); M = len(d['X']); t = time.time()
    if se is None:
        se = int(np.ceil(np.log2(max(d['Tnorm']) / dmin(name) / .015)))
    sc = 2.0 ** -se
    jobs = [(i, (d['X'][i], d['T'][i], d['sgn'][i], d['X'][(i + 1) % M], d['T'][(i + 1) % M], d['E'], d['m3'], sc, float(d['ts'][i]), K, 1e-27, n, D0, None), 2) for i in range(M)]
    jobs.sort(key=lambda j: -j[1][8])
    R = [None] * M
    for r in pool.imap_unordered(one, jobs, chunksize=1):
        R[r['i']] = r
    bad = [(r['i'], r['fail']) for r in R if 'fail' in r]
    if bad:
        log(name, 'sc=2^-%d' % se, 'FAILED pieces', bad[:4], len(bad), 'time', round(time.time() - t, 1)); return se
    log(name, 'sc=2^-%d' % se, 'pieces', M, 'steps', sum(len(r['hs']) for r in R), 'time', round(time.time() - t, 1), 'min lam', min(r['lam'] for r in R),
        'max er0 %.1e er(D0) %.1e tail %.1e' % (max(r['er'][:, 0].max() for r in R), max(r['er'][:, min(D0, n)].max() for r in R), max(r['er'][:, -1].max() for r in R)))
    alg = RAlg(4, n, min(n, D0)); nv = 4
    F = [[GP(alg, r['h'][j], r['l'][j], r['er'][j]) for j in range(4)] for r in R]
    lam = min(r['lam'] for r in R)
    s = 1.0
    while s > 2.0 ** -12:
        s /= 2
        try:
            g = [rescale(f, s) for f in F[0]]
            for f in F[1:]:
                assert max(q.norm() for q in g) <= lam
                g = compose(f, g)
            break
        except AssertionError:
            continue
    b = np.max([q.bar() for q in g], axis=0)
    log('  composed at radius 2^-%d*%g: graded norms' % (se, s), ' '.join('%.1e' % x for x in b), ' errors', ' '.join('%.0e' % x for x in np.max([q.er for q in g], axis=0)), 'time', round(time.time() - t, 1))
    np.savez(os.path.join(RES, 'P_%s_n%d.npz' % (name, n)), h=np.array([q.h for q in g]), l=np.array([q.l for q in g]), er=np.array([q.er for q in g]), n=n, D0=min(n, D0), sc=sc * s,
             T=np.array(d['T'][0]), lam=lam, steps=np.array([len(r['hs']) for r in R]), t=sum(r['t'] for r in R))
    pickle.dump([dict(hs=r['hs'], lam=r['lam'], log=r['log'], t=r['t']) for r in R], open(os.path.join(RES, 'P_%s_n%d_log.pkl' % (name, n)), 'wb'))


if __name__ == '__main__':
    import multiprocessing as mpc, warnings
    warnings.simplefilter('ignore')
    with mpc.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for a in sys.argv[4:]:
            nm, _, se = a.partition(':')
            se = int(se) if se else None
            for tries in range(4):
                try:
                    r = run(nm, pool, int(sys.argv[2]), int(sys.argv[3]), se, log=lambda *a: print(*a, flush=True))
                except Exception as e:
                    print(nm, 'ERROR', repr(e)[:300], flush=True); break
                if r is None:
                    break
                se = r + 1
