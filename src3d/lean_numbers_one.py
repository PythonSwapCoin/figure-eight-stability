"""The same numbers as lean_numbers.py, for the case that only ONE body is moved (its position, by at most eps): constants from `one3.py in q 5.97e-4`.
python lean_numbers_one.py map3_n16_8_9.npz 14 18  -> results/last_step_one.json"""
import lean_numbers as ln
from lean_numbers import *
EPS, WAY = '0.000597', ('2.51', '1.975', '1.28')                # |z1|<=2.51 eps, |z2|<=1.975 eps, |lambda|<=1.28 eps  (certified: 2.5067, 1.9703, 1.2742)
OUT = (.00159, .00169, .00089)                                  # domain on which the way out and the time between crossings are certified

if __name__ == '__main__':
    import final3 as f3
    f3.C1, f3.C2, f3.C3 = map(float, WAY); t = time.time(); alg, Gh, Gl, er, sc, scl = load(name); n = alg.n; J = np.load(os.path.join(RES, 'J3_n%d.npz' % n))['J']; f = np.load(os.path.join(RES, 'main3_n%d_%d_%d.npz' % (n, k, n2))); bs = Basis(alg, light=True); D = Drift(alg, bs, Norms(bs), Gh, Gl, er, J, k, sc, scl, f['M'], f['maxpairs'])
    q = f3.certify(D, float(EPS)); e = Dc(EPS); r1, r2, s0 = (Dc(w) * e for w in WAY); R1, R2 = up(q['R1'], 5), up(q['R2'], 5); kap = up(spin_ratio(1.7 * float(r1), 1.8 * float(r2), 1.15 * float(s0)), 6); s = up(s0 * (1 + kap) / (1 - kap), 6); a, b, c = float(R1), float(R2), float(s); assert a <= OUT[0] and b <= OUT[1] and c <= OUT[2]
    assert spin_domain(D, a, b, c) <= float(kap); g = D.growth(a, b, c); assert max(g[2:]) <= 1.1; g1, g2 = up(g[0], 5), up(g[1], 5); assert max(g1, g2) <= Dc('1.1')
    S2 = Dc(sc) ** 2 * (1 + Dc('1e-9')); h = [up(Dc(x) * S2) for x in D.rest(float(r1), float(r2), c)]; hh = [up(Dc(x) * S2) for x in D.rest(float(R1 * g1), float(R2 * g2), c)]; d = [up(Dc(x) * S2) for x in D.eval(a, b, c)]; N = min((R1 ** 2 - r1 ** 2 - h[0] - hh[0]) / (6 * d[0]), (R2 ** 2 - r2 ** 2 - h[1] - hh[1]) / (6 * d[1]))
    q = dict(eps=e, r1=r1, r2=r2, s0=s0, R1=R1, R2=R2, s=s, kappa=kap, g1=g1, g2=g2, h1=h[0], h2=h[1], hh1=hh[0], hh2=hh[1], d1=d[0], d2=d[1], laps=N); json.dump({a: format(b, 'f') for a, b in q.items()}, open(os.path.join(RES, 'last_step_one.json'), 'w', newline='\n'), indent=1); print({a: str(b)[:14] for a, b in q.items()}); print('one body moved by %s: %.5e laps [%.0f s]' % (EPS, N, time.time() - t))
