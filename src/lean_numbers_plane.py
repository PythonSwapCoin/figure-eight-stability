"""The numbers that enter the last step of the theorem for nudges in the plane (Lemma lem:laps, R = 0.0028, r = 0.85 R), in plain units, rounded in the safe direction, for the Lean check.
python lean_numbers_plane.py threads  -> results/last_step_plane.json"""
import sys, os, time, json
import numba
from laps import *
from decimal import Decimal as Dc, ROUND_CEILING


def up(x, d=5):
    x = Dc(float(x)) * (1 + Dc('1e-9')); return x.quantize(Dc(1).scaleb(x.adjusted() - d + 1), ROUND_CEILING)


if __name__ == '__main__':
    numba.set_num_threads(min(int(sys.argv[1]), numba.config.NUMBA_NUM_THREADS)); t = time.time(); p, T, sc = loadG(20); g, al, dal, sc, info = canonical(p, T, sc, None, log=print); J, eJ, out, bl = integrals(g, al, dal, 20, log=None); print('integrals %.0f s' % (time.time() - t), flush=True)
    gb = np.max([x.bar() for x in g], axis=0); R, q = 2.8e-3, .85; lam = R / sc * (1 + 1e-12); Jw = J[0, 0] + J[1, 0]; aw = np.ones(2); n = bl.alg.n; best = None
    for mode in ('float', 'exact'):                                     # the same formulas as apint.table
        cj = np.zeros(22)
        for k in range(3, out[-1]['k'] + 1): cj[k] = bl.ball_norm(Jw, k) + 1e-14 * 2 * np.abs(J[:, 0]).sum() + (aw @ eJ[:, k] if mode == 'exact' else 0)
        for o in out:
            k = o['k']
            if k < 4: continue
            e = aw @ (o['ec'] if mode == 'exact' else o['ef']); a = o['acc'][0] + o['acc'][1]; res = lam ** (n + 1) * e[-1] + sum(lam ** d * (bl.ball_norm(a, d) + e[d]) for d in range(k + 1, n + 1))
            if mode == 'float': res += sum(lam ** d * (aw @ o['low'][:, d]) for d in range(3, k + 1))
            gap = lam ** 2 * (1 - q * q) - sum(lam ** j * cj[j] * (1 + q ** j) for j in range(3, k + 1)); N = gap / res / 6
            if best is None or N > best[0]: best = (N, mode, k, cj[:k + 1].copy(), res)
    N, mode, k, cj, res = best; lam1 = lam * (1 + 2 * sum(gb[d] * lam ** (d - 1) for d in range(2, len(gb)))) * (1 + 1e-9); c = {d: up(cj[d] * sc ** (2 - d)) for d in range(3, k + 1)}; de = up(res * sc ** 2 * (1 + 1e-9)); Rd, r, R1 = Dc('0.0028'), Dc('0.00238'), up(lam1 * sc)
    lhs = Rd ** 2 - r ** 2 - sum(c[d] * (Rd ** d + r ** d) for d in c); print('mode %s, order k = %d, laps %.6e (paper: 1.8e11), from the rounded numbers %.6e, slope sum %.3e < R' % (mode, k, N, lhs / de / 6, sum(d * c[d] * R1 ** (d - 1) for d in c)))
    json.dump(dict(R=str(Rd), r=str(r), R1=format(R1, 'f'), delta=format(de, 'E'), k=k, mode=mode, c={d: format(v, 'f') if v < 10 ** 6 else format(v, 'E') for d, v in c.items()}), open(os.path.join(RES, 'last_step_plane.json'), 'w', newline='\n'), indent=1); print(open(os.path.join(RES, 'last_step_plane.json')).read()); print('%.0f s' % (time.time() - t))
