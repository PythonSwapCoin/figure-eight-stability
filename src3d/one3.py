"""Only ONE of the three bodies is nudged (any body, any phase, any direction in space): certified constants and laps.
python one3.py in <kind> d pieces procs       kind = q: its position is changed by a vector of length <= d; p: its velocity
      -> |z1|<=c1 d, |z2|<=c2 d, |lambda|<=c3 d at the nearest crossing (after rescaling to the energy of the figure-eight)
python one3.py laps map.npz k n2 c1 c2 c3 d ...    certified laps for these constants (same lemma and tables as final3.py)
A shift of the centre of mass, or its constant velocity, does not matter and is left out by the relative coordinates."""
import sys, math, time, json, os


def part(job):
    from phys3 import nudged, np
    kind, d, n, pieces, sub, ip, K = job; tiny = d * 2. ** -60; ev = np.array([d] * 6 + [tiny] * 6) if kind == 'q' else np.array([tiny] * 6 + [2 * d / 3 * (1 + 1e-12)] * 6)
    A, rest, cE, tc, hp, pure, err = nudged(d, n, pieces, ip, K, ev); off = 0 if kind == 'q' else 9; out = []; N = lambda X: np.linalg.norm(X, 2)
    for rows in ([3, 5], [4, 6], [0, 1, 2]):
        w = 0.
        for b in range(3):                                              # one body: the 3 columns that belong to it; largest singular value
            X = A[:, rows][:, :, off + 3 * b:off + 3 * b + 3]; nrm = [N(x) for x in X]
            for q in range(sub): t = -1 + (2 * q + 1) / sub; w = max(w, N(np.tensordot(t ** np.arange(len(X) * 1.), X, 1)) + sum(k / sub * nrm[k] for k in range(1, len(X))))
        out.append((w + np.linalg.norm(rest[rows]) / d) * (1 + 1e-9))
    return out, cE, tc / 1.0543189971543656, pure


def inbound(kind, d, pieces=80, procs=5, n=3, sub=4, K=28):
    import multiprocessing as mpc
    t = time.time()
    with mpc.get_context('spawn').Pool(procs) as pool: R = pool.map(part, [(kind, d, n, pieces, sub, i, K) for i in range(pieces)], chunksize=1)
    c = [max(r[0][i] for r in R) for i in range(3)]; json.dump(dict(kind=kind, d=d, z1=c[0], z2=c[1], lam=c[2], E=max(r[1] for r in R), pieces=pieces), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'one3_in.json'), 'w', newline='\n'), indent=1); print('one body, %s changed by <= %.4e: |z1|<=%.4f d  |z2|<=%.4f d  |lambda|<=%.4f d  |E/E0-1|<=%.3e  (worst phases %s; %d parts, %.0f s)' % ('position' if kind == 'q' else 'velocity', d, *c, max(r[1] for r in R), ['%.2f' % max(R, key=lambda r: r[0][i])[2] for i in range(3)], pieces, time.time() - t), flush=True); return c


if __name__ == '__main__':
    if sys.argv[1] == 'in': inbound(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    if sys.argv[1] == 'laps':
        name, k, n2 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); C = [float(x) for x in sys.argv[5:8]]; ds = [float(x) for x in sys.argv[8:]]; sys.argv = ['final3.py', 'laps', name]
        import numba; numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        import final3 as f3; from final3 import *
        f3.C1, f3.C2, f3.C3 = C; t = time.time(); alg, Gh, Gl, er, sc, scl = load(name); n = alg.n; J = np.load(os.path.join(RES, 'J3_n%d.npz' % n))['J']; f = np.load(os.path.join(RES, 'main3_n%d_%d_%d.npz' % (n, k, n2))); bs = Basis(alg, light=True); D = Drift(alg, bs, Norms(bs), Gh, Gl, er, J, k, sc, scl, f['M'], f['maxpairs']); print('tables ready %.0f s' % (time.time() - t), flush=True); out = []
        for d in ds:
            c = certify(D, d)
            if c is None: print('d', d, 'no domain', flush=True); continue
            out.append(c); print('d %.4e  laps %.4e  years %.4e  R1 %.5e R2 %.5e s %.5e kappa %.4f [%.0f s]' % (d, c['laps'], c['laps'] * 1.0068 * 0.9999, c['R1'], c['R2'], c['s'], c['kappa'], time.time() - t), flush=True)
