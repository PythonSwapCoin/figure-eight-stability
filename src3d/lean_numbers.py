"""The numbers that enter the last step of the theorem for nudges in any direction (Lemma lem:any), in plain units and rounded in the safe direction, for the Lean check.
python lean_numbers.py map3_n16_8_9.npz 14 18  -> results/last_step_any.json"""
import sys
name, k, n2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ['final3.py', 'laps', name]
import numba; numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
from final3 import *
from decimal import Decimal as Dc, ROUND_CEILING, ROUND_FLOOR


def up(x, d=6):
    """decimal with d significant digits, not smaller than x (1 + 1e-12)"""
    x = Dc(float(x)) * (1 + Dc('1e-12')); return x.quantize(Dc(1).scaleb(x.adjusted() - d + 1), ROUND_CEILING)


if __name__ == '__main__':
    t = time.time(); alg, Gh, Gl, er, sc, scl = load(name); n = alg.n; J = np.load(os.path.join(RES, 'J3_n%d.npz' % n))['J']; f = np.load(os.path.join(RES, 'main3_n%d_%d_%d.npz' % (n, k, n2))); bs = Basis(alg, light=True); D = Drift(alg, bs, Norms(bs), Gh, Gl, er, J, k, sc, scl, f['M'], f['maxpairs']); phys = json.load(open(os.path.join(RES, 'physical3.json'))); rows = [r for r in phys['rows'] if r['eps'] <= phys['eps'] * (1 + 1e-9)]; out = []      # the rows of the table in the paper
    print('scale of z %.17g, of the spin %.17g [%.0f s]' % (sc, scl, time.time() - t))
    for r in rows:
        e = Dc(repr(r['eps'])); r1, r2, s0 = Dc('8.93') * e, Dc('7.08') * e, Dc('5.115') * e; R1, R2 = up(r['R1'], 5), up(r['R2'], 5); kap = up(spin_ratio(1.7 * float(r1), 1.8 * float(r2), 1.15 * float(s0)), 6); s = up(s0 * (1 + kap) / (1 - kap), 6)
        a, b, c = float(R1), float(R2), float(s); assert spin_domain(D, a, b, c) <= float(kap); g = D.growth(a, b, c); assert max(g[2:]) <= 1.1; g1, g2 = up(g[0], 5), up(g[1], 5); assert max(g1, g2) <= Dc('1.1')
        S2 = Dc(sc) ** 2 * (1 + Dc('1e-9')); h = [up(Dc(x) * S2) for x in D.rest(float(r1), float(r2), c)]; hh = [up(Dc(x) * S2) for x in D.rest(float(R1 * g1), float(R2 * g2), c)]; d = [up(Dc(x) * S2) for x in D.eval(a, b, c)]
        N = min((R1 ** 2 - r1 ** 2 - h[0] - hh[0]) / (6 * d[0]), (R2 ** 2 - r2 ** 2 - h[1] - hh[1]) / (6 * d[1])); q = dict(eps=e, r1=r1, r2=r2, s0=s0, R1=R1, R2=R2, s=s, kappa=kap, g1=g1, g2=g2, h1=h[0], h2=h[1], hh1=hh[0], hh2=hh[1], d1=d[0], d2=d[1]); print({a: str(b) for a, b in q.items()}, 'laps %.6e (paper %.4e)' % (N, r['laps'])); q['laps'] = N; out.append({a: format(b, 'f') for a, b in q.items()})
    json.dump(out, open(os.path.join(RES, 'last_step_any.json'), 'w', newline='\n'), indent=1); print('%.0f s' % (time.time() - t))
