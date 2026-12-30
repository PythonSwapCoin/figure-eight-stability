"""Plain numerical experiment (not part of the proof): iterate the sixth-of-a-lap map in seven variables (nudges in any direction) in double precision.
python long_run3.py laps threads [degree]  -> results/long_run3.npz : 8 starts on |z1|=r1, |z2|=r2, |lambda|=s0 (the largest values that a nudge of 1.68e-4
can produce); (|z1|^2+|z2|^2)^(1/2) and its largest value so far at log-spaced times, used by the animation"""
import os, sys, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src3d')); sys.path.insert(0, os.path.join(HERE, '..', 'src')); RES = os.path.join(HERE, '..', 'results')
import numpy as np, numba
from numba import njit, prange


@njit(parallel=True, cache=True, fastmath=True)
def run(par, var, E, O, He, Ho, ide, ido, x0, steps, marks, r2max):
    nt = x0.shape[0]; out = np.zeros((nt, len(marks), 4)); m = len(par)
    for t in prange(nt):
        mono = np.zeros(m); x = x0[t].copy(); big = np.zeros(4); c = 0; y = np.zeros(7); me = np.zeros(len(E)); mo = np.zeros(len(O))
        for s in range(steps + 1):
            a = x[3] * x[3] + x[5] * x[5]; b = x[4] * x[4] + x[6] * x[6]; v = (a, b, a + b, x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            for i in range(4): big[i] = max(big[i], v[i])
            if c < len(marks) and s == marks[c]:
                out[t, c, 0] = np.sqrt(big[0]); out[t, c, 1] = np.sqrt(big[1]); out[t, c, 2] = np.sqrt(big[2]); out[t, c, 3] = np.sqrt(v[2]); c += 1
            mono[0] = 1.
            for i in range(1, m): mono[i] = mono[par[i]] * x[var[i]]
            for i in range(len(E)): me[i] = mono[E[i]]
            for i in range(len(O)): mo[i] = mono[O[i]]
            for k in range(len(ide)):
                q = 0.
                for i in range(len(E)): q += He[k, i] * me[i]
                y[ide[k]] = q
            for k in range(len(ido)):
                q = 0.
                for i in range(len(O)): q += Ho[k, i] * mo[i]
                y[ido[k]] = q
            for i in range(7): x[i] = y[i]
    return out


if __name__ == '__main__':
    from talg import TAlg
    laps, nd = int(float(sys.argv[1])), int(sys.argv[3]) if len(sys.argv) > 3 else 12; numba.set_num_threads(min(int(sys.argv[2]), numba.config.NUMBA_NUM_THREADS)); f = np.load(os.path.join(RES, 'map3_n16_8_9.npz')); n = int(f['n']); alg = TAlg(n, min(4, n)); sc, scl = float(f['sc']), float(f['scl']); deg = alg.exps.sum(axis=1); q = json.load(open(os.path.join(RES, 'laps3_n16_14_18.json')))[1]; assert abs(q['eps'] - 1.68e-4) < 1e-12
    keep = np.nonzero(deg <= nd)[0]; keep = keep[np.lexsort((keep, deg[keep]))]; ex = alg.exps[keep]; ix = {tuple(e): i for i, e in enumerate(ex.tolist())}; par = np.zeros(len(ex), np.int64); var = np.zeros(len(ex), np.int64)
    for i, e in enumerate(ex.tolist()):
        if i: v = max(j for j in range(7) if e[j]); e = list(e); e[v] -= 1; par[i] = ix[tuple(e)]; var[i] = v
    H = f['h'][:, keep] + f['l'][:, keep]; H[:, 0] = 0; odd = (ex[:, 0] + ex[:, 1]) % 2 == 1; E, O = np.nonzero(~odd)[0], np.nonzero(odd)[0]; ido = np.array([0, 1]); ide = np.array([2, 3, 4, 5, 6]); assert np.abs(H[ido][:, E]).max() == 0 and np.abs(H[ide][:, O]).max() == 0
    rng = np.random.default_rng(7); x0 = []
    for t in range(8): a, b = rng.uniform(0, 2 * np.pi, 2); l = rng.normal(size=3); l *= q['s0'] / np.linalg.norm(l) / scl; x0.append([*l, q['r1'] / sc * np.cos(a), q['r2'] / sc * np.cos(b), q['r1'] / sc * np.sin(a), q['r2'] / sc * np.sin(b)])
    x0 = np.array(x0); steps = 6 * laps; marks = np.unique(np.r_[0, np.round(6 * 10 ** np.linspace(-.5, np.log10(laps), 3000)).astype(np.int64), [6 * 10 ** k for k in range(0, 9) if 10 ** k <= laps], steps]); t = time.time()
    out = run(par, var, E, O, np.ascontiguousarray(H[ide][:, E]), np.ascontiguousarray(H[ido][:, O]), ide, ido, x0, steps, marks, 0.) * sc; np.savez(os.path.join(RES, 'long_run3.npz'), out=out, marks=marks, R1=q['R1'], R2=q['R2'], r1=q['r1'], r2=q['r2'])
    print('degree %d, %d laps, %.0f s; largest value relative to the certified bound, |z1|/R1, |z2|/R2, |z|/(R1^2+R2^2)^(1/2), after' % (nd, laps, time.time() - t)); R = [q['R1'], q['R2'], np.hypot(q['R1'], q['R2'])]
    for k in range(0, 9):
        if 10 ** k <= laps: print('  %8d laps: %.4f %.4f %.4f' % (10 ** k, *[out[:, marks == 6 * 10 ** k, i].max() / R[i] for i in range(3)]))
