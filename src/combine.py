"""One statement per orbit:  for all 0<r<=rmax and |z|<=r the iterates of P^K stay in |z|<=max(2r, C r^(1/3)) for at least
exp(c r^(-2/3)) laps.   python combine.py [name ...]     (uses results/final.json, laps_*.pkl; interval arithmetic)

r<=r0 : exponential theorem.   r0<=r<=rmax : approximate integral of order k in 'exact' mode, N(r,2r) >= N_i (R_i/(2r))^(k-1) for r<=R_i/2.
ln of the right side minus c r^(-2/3) is concave in ln(1/r), so it is enough to compare at the two ends."""
import sys, os, json, pickle, math
from mpmath import mp, mpf, iv
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); sys.path.insert(0, os.path.join(HERE, '..', 'check'))
mp.prec = 160; iv.prec = 160
lo = lambda x: mpf(x.a); hi = lambda x: mpf(x.b)


def down(x, d=3):
    e = math.floor(math.log10(x)) - d + 1; return float('%.*g' % (d, math.floor(float(x) / 10 ** e * (1 - 1e-12)) * 10 ** e))


def up(x, d=3):
    e = math.floor(math.log10(x)) - d + 1; return float('%.*g' % (d, math.ceil(float(x) / 10 ** e * (1 + 1e-12)) * 10 ** e))


def combine(name, f, chk, log=print):
    per = 6 if f['nf'].startswith('nf_G') else 1; L = pickle.load(open(os.path.join(RES, 'laps_%s.pkl' % ('G' if per == 6 else name)), 'rb'))
    r0 = down(chk['r0'], 4); C = up(chk['C'], 3); lam_max = .5 * 2 ** -6 if per == 6 else L['sc'] * (1 + 1e-9)      # radius where the crossing test holds
    lnN0 = iv.mpf(chk['c']) * iv.exp(iv.log(iv.mpf(r0)) * iv.mpf(-2) / 3) - 1 - iv.log(iv.mpf(per)) - iv.mpf(10) ** -9     # -1: integer part
    c = down(float(lo(lnN0 * iv.exp(iv.log(iv.mpf(r0)) * iv.mpf(2) / 3))), 3)      # (c r^-2/3 -1-ln per)/r^-2/3 is smallest at r0
    best = None
    for k, N in L['exact'].items():
        for Ri, n in zip(L['Rs'], N):
            if not n > 1 or Ri > lam_max: continue
            g = lambda r: iv.log(iv.mpf(float(n))) + (k - 1) * iv.log(iv.mpf(float(Ri)) / (2 * iv.mpf(r))) - iv.mpf(c) * iv.exp(iv.log(iv.mpf(r)) * iv.mpf(-2) / 3)
            r1 = float(Ri) / 2
            if lo(g(r1)) > 0 and lo(g(r0)) > 0 and (best is None or r1 > best[0] * (1 + 1e-9) or (abs(r1 / best[0] - 1) < 1e-9 and lo(g(r0)) > best[3])):
                best = (r1, k, float(n), lo(g(r0)))
    assert best, 'gap between the two bounds'
    out = dict(c=c, r0=r0, C=C, rmax=down(best[0], 3), k=best[1], N=best[2], margin=float(best[3]), lnN0=float(lo(lnN0)), R0=float(C * r0 ** (1 / 3)), K0=f['K0'], definite=f['definite'], cond=chk['cond'], cG=chk['c'])
    log('%-10s for 0<r<=%.3g: at least exp(%.3g r^(-2/3)) laps inside max(2r, %.3g r^(1/3));  r0=%.4g (ln N=%.1f, R=%.3g), polynomial bound k=%d N=%.2g covers r0..rmax with ln-margin %.1f at r0'
        % (name, out['rmax'], c, C, r0, out['lnN0'], out['R0'], best[1], best[2], out['margin']))
    return out


if __name__ == '__main__':
    from conditions import check
    fin = json.load(open(os.path.join(RES, 'final.json'))); path = os.path.join(RES, 'statement.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    for nm in sys.argv[1:] or fin:
        res[nm] = combine(nm, fin[nm], check(nm, fin[nm], log=lambda *a: None)); json.dump(res, open(path, 'w', newline='\n'), indent=1)
