"""Plain numerical experiment (not part of the proof): iterate the sixth-of-a-lap map of the figure-eight for many laps in double precision.
python long_run.py laps r threads  -> results/long_run.npz : 12 starts on |z|=r; |z| and the largest |z| so far at log-spaced times (used by the animation)"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np, numba
from numba import njit, prange
from certify import loadG


@njit(parallel=True, cache=True, fastmath=False)
def run(par, var, H, x0, steps, marks):
    nt = x0.shape[0]; out = np.zeros((nt, len(marks))); now = np.zeros((nt, len(marks))); m = len(par)
    for t in prange(nt):
        mono = np.zeros(m + 5); x = x0[t].copy(); big = 0.; c = 0
        for s in range(steps + 1):
            r = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]; big = max(big, r)
            if c < len(marks) and s == marks[c]: out[t, c] = np.sqrt(big); now[t, c] = np.sqrt(r); c += 1
            mono[0] = 1.; a = b = d = e = 0.
            for i in range(1, m): mono[i] = mono[par[i]] * x[var[i]]
            for i in range(1, m): a += H[0, i] * mono[i]; b += H[1, i] * mono[i]; d += H[2, i] * mono[i]; e += H[3, i] * mono[i]
            x[0], x[1], x[2], x[3] = a, b, d, e
    return out, now


if __name__ == '__main__':
    laps, r = int(float(sys.argv[1])), float(sys.argv[2]); numba.set_num_threads(min(int(sys.argv[3]) if len(sys.argv) > 3 else 6, numba.config.NUMBA_NUM_THREADS))
    p, T, sc = loadG(14); alg = p[0].alg; ex = [tuple(map(int, e)) for e in alg.exps]; par, var = [0], [0]
    for e in ex[1:]:
        v = max(i for i in range(4) if e[i]); f = list(e); f[v] -= 1; par.append(alg.index[tuple(f)]); var.append(v)
    assert all(q < i for i, q in enumerate(par) if i), 'order'
    H = np.array([g.h for g in p]); H[:, 0] = 0; rng = np.random.default_rng(5); d = rng.normal(size=(12, 4)); d[0] = (1, 1, 0, 0); d[1] = (1, 0, 0, 0); d[2] = (0, 1, 0, 0)
    x0 = d / np.linalg.norm(d, axis=1)[:, None] * r / sc; steps = 6 * laps; marks = np.unique(np.r_[0, np.round(6 * 10 ** np.linspace(-.5, np.log10(laps), 3000)).astype(np.int64), [6 * 10 ** k for k in range(0, 9) if 10 ** k <= laps], steps]); t = time.time()
    out, now = run(np.array(par), np.array(var), H, x0, steps, marks); out *= sc; now *= sc
    np.savez(os.path.join(HERE, '..', 'results', 'long_run.npz'), out=out, now=now, marks=marks, r=r, x0=x0 * sc)
    print('time %.0f s;  largest |z|/r after' % (time.time() - t), {10 ** k: round(float(out[:, marks == 6 * 10 ** k].max() / r), 4) for k in range(0, 9) if 10 ** k <= laps}); print('per start:', np.round(out[:, -1] / r, 4))
