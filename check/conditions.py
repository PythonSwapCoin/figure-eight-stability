"""Independent check of conditions (C1)-(C12) of the paper for ALL cut-offs K>=K0, in outward-rounded interval arithmetic.

Written from the text of the paper (paper/proof.tex), not from src/theorem2.py.  The code uses the certified inputs only:
rotation-free data  n0, N_p with error bounds, r_f, phi_d, displacement data, and the rounded parameters below.
How 'all K' is handled here (different from the main code): put K = K0*kk, kk>=1, and r = r_K = (ks/K)^(3/2).  All quantities are
monomials in K times functions that are monotone in K; a condition is checked at K0 and the ratio left/right is shown to be
non-increasing by evaluating exact exponents of every summand (sympy-free: a summand is (interval coefficient, exponent)).
    python conditions.py name ...        reads results/final.json and results/nf_*.pkl"""
import sys, os, json, pickle
from fractions import Fraction as Fr
from mpmath import mp, mpf, iv
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
mp.prec = 160; iv.prec = 160
I = lambda x: iv.mpf(x) if not isinstance(x, Fr) else iv.mpf(x.numerator) / x.denominator
hi = lambda x: mpf(x.b); lo = lambda x: mpf(x.a)


class M:
    """finite sum of c*K^e with nonnegative interval coefficients"""

    def __init__(s, d): s.d = {e: c for e, c in d.items() if mpf(c.b) != 0} or {Fr(0): I(0)}      # drop exact zeros
    def __add__(s, o):
        o = o if isinstance(o, M) else M({Fr(0): I(o)}); r = dict(s.d)
        for e, c in o.d.items(): r[e] = r[e] + c if e in r else c
        return M(r)
    __radd__ = __add__
    def __mul__(s, o):
        o = o if isinstance(o, M) else M({Fr(0): I(o)}); r = {}
        for e, c in s.d.items():
            for f, g in o.d.items(): r[e + f] = r[e + f] + c * g if e + f in r else c * g
        return M(r)
    __rmul__ = __mul__
    def pw(s, q):
        q = Fr(q)
        if len(s.d) == 1:
            (e, c), = s.d.items(); return M({e * q: iv.exp(iv.log(c) * I(q))})
        r = M({Fr(0): I(1)})
        assert q.denominator == 1 and q >= 0
        for _ in range(int(q)): r = r * s
        return r
    def over(s, o):
        (e, c), = (o.d if isinstance(o, M) else {Fr(0): I(o)}).items(); return M({f - e: g / c for f, g in s.d.items()})
    def at(s, K): return sum((c * iv.exp(iv.log(I(K)) * I(e)) for e, c in s.d.items()), I(0))


def _defer(name):
    old = getattr(iv.mpf, name)
    setattr(iv.mpf, name, lambda s, o: NotImplemented if isinstance(o, M) else old(s, o))


for _n in ('__mul__', '__add__'): _defer(_n)                  # interval*M and interval+M are handled by the class M


def poly(nf, sc):
    n0 = nf['n0']; rf = I(mpf(sc) * mpf(nf['rho'])) * iv.mpf([1 - mpf(2) ** -50, 1 + mpf(2) ** -50]); N = {}
    for a in range(nf['Nc'].shape[0]):
        for b in range(nf['Nc'].shape[0] - a):
            if a + b >= 2:
                c, e = mpf(float(nf['Nc'][a, b])), mpf(float(nf['Nr'][a, b])) + abs(mpf(float(nf['Nc'][a, b]))) * mpf(2) ** -50
                N[a, b] = iv.mpf([c - e, c + e]) / rf ** (2 * (a + b) - 2)
    phi = {d: I(float(nf['phi'][d])) for d in range(n0, len(nf['phi']))}
    return n0, rf, N, phi, [(I(mpf(sc) * mpf(q[0])), I(float(q[2]))) for q in nf['disp']]


mag = lambda x: I(max(abs(mpf(x.a)), abs(mpf(x.b))))


def check(name, f, log=print):
    nf, sc = pickle.load(open(os.path.join(RES, f['nf']), 'rb'))[:2]; n0, rf, N, phi, disp = poly(nf, sc)
    P = {k: I(str(v)) for k, v in f['par'].items()}; ks = I(str(f['kap'])); K0 = int(f['K0']); a = Fr(2, 3)
    lam, g, sig, tau, de, v, Lam, t1, th, w, bz, cube = (P[k] for k in ('lam', 'g', 'sig', 'sf', 'se', 'vs', 'Lam', 't1', 'th', 'ew', 'bz', 'cube'))
    ell = I('1.005') * lam; e_ = iv.exp(1); pi = iv.pi; s8 = 8 * iv.sin(pi / 8)
    assert lo(t1) >= .5 and hi(de) <= lo(sig) and lo(Lam) >= 1 and lo(lam * (K0 + 1)) >= 1 and lo(2 * s8 * g) > 1
    K = M({Fr(1): I(1)}); Mm = lam * (K + 1); r = M({Fr(-3, 2): iv.exp(iv.log(ks) * I(Fr(3, 2)))}); r0 = r.at(K0)
    beta = lambda x: sum((4 * b * x / R for R, b in disp), I(0))
    deg = lambda p: p[0] + p[1]; dm = max(map(deg, N)); ok = {}

    def cond(nm, left, right):
        """left <= right for all K>=K0"""
        q = left.over(right) if isinstance(left, M) else M({Fr(0): left / right}); x = hi(q.at(K0)); ok[nm] = float(x)
        assert max(q.d) <= 0 and x < 1, (nm, max(q.d), float(x))
    # ---- twist geometry -----------------------------------------------------------------------------------------
    F = lambda d, x, y: sum((c * x ** p[0] * y ** p[1] for p, c in N.items() if deg(p) == d), I(0))
    q = lambda u: F(2, 1 - u, u); A = [[2 * N[2, 0], N[1, 1]], [N[1, 1], 2 * N[0, 2]]]
    row = lambda u: (A[0][0] * (1 - u) + A[0][1] * u, A[1][0] * (1 - u) + A[1][1] * u)
    qa, qb, qc = N[2, 0] - N[1, 1] + N[0, 2], N[1, 1] - 2 * N[2, 0], N[2, 0]; disc = qb ** 2 - 4 * qa * qc; roots = []
    if lo(disc) > 0:
        roots = [(-qb + s * iv.sqrt(disc)) / (2 * qa) for s in (1, -1)]
    else:
        assert hi(disc) < 0
    ins = [u for u in roots if hi(u) > 0 and lo(u) < 1]; definite = not ins; assert definite == f['definite']
    for u in ins: assert lo(u) > 0 and hi(u) < 1
    cones = [(u - bz, u + bz) for u in ins]; edges = [I(0), I(1)] + [x for c in cones for x in c]
    for c in cones: assert lo(c[0]) > 0 and hi(c[1]) < 1
    if len(cones) == 2:
        c = sorted(cones, key=lambda z: lo(z[0])); assert hi(c[0][1]) < lo(c[1][0])
    # |q| on [0,1] minus cones: q has constant sign on each remaining interval; its minimum is at an end or at the vertex
    vx = -qb / (2 * qa); cand = list(edges)
    if hi(vx) > 0 and lo(vx) < 1 and not any(lo(c[0]) > lo(vx) and False for c in cones): cand.append(vx)
    qm = I(min(lo(abs(q(u))) for u in cand)); assert lo(qm) > 0

    def admitted(test, X2, X3, B, L, nm):
        """every direction (1,t),(t,1) accepted by test: |2 N2|>=q1 or |6 N3|>=c1; returns via the two thresholds q1,c1 the conditions"""
        c1 = None; cells = []; n = 1500
        for sw in (0, 1):
            for i in range(n):
                t = iv.mpf([mpf(2 * i) / n - 1, mpf(2 * i + 2) / n - 1]); e = (t, I(1)) if sw else (I(1), t)
                if test(e): cells.append(e)
        mid = lambda e: tuple(x if lo(x) == hi(x) else I((mpf(x.a) + mpf(x.b)) / 2) for x in e)

        def low(d, e):                                       # mean value form
            m = mid(e); j = 0 if lo(e[0]) != hi(e[0]) else 1; dx = e[j] - m[j]
            der = sum((c * p[j] * e[j] ** (p[j] - 1) * e[1 - j] ** p[1 - j] for p, c in N.items() if deg(p) == d and p[j]), I(0))
            z = F(d, *m) + der * dx; return max(mpf(0), -max(lo(-z), -lo(z)) if False else (lo(z) if lo(z) > 0 else (-hi(z) if hi(z) < 0 else mpf(0))))
        l2 = [2 * low(2, e) for e in cells]; l3 = [6 * low(3, e) for e in cells]
        if min(l2) > 0:
            cond(nm + 'a', 8 * B.over(L.pw(2)) + X2, I(min(l2))); return
        # cubic threshold: a fraction of its smallest value on the cells where the quadratic part may vanish
        c1 = min(y for x, y in zip(l2, l3) if x == 0) * mpf(str(f['par']['cube'])) ; assert c1 > 0, (nm, 'cubic part may vanish')
        q1 = min([x for x, y in zip(l2, l3) if y < c1] or [mpf(10) ** 9]); assert q1 > 0
        cond(nm + 'a', 8 * B.over(L.pw(2)) + X2, I(q1)); cond(nm + 'b', 108 * B.over(L.pw(3)) + X3, I(c1))
    # sums of coefficients
    tot = lambda d: sum((mag(c) for p, c in N.items() if deg(p) == d), I(0))

    def D(k, X):                                                 # k-th derivative along |e|_inf=1 of the part of degree >k... (>=k+1)
        s = M({Fr(0): I(0)})
        for d in range(k + 1, dm + 1):
            f_ = 1
            for i in range(k): f_ *= d - i
            s = s + tot(d) * f_ * X.pw(d - k)
        return s
    V3 = lambda S: sum((max((mag(c) for p, c in N.items() if deg(p) == d), key=hi) * S.pw(d) for d in range(3, dm + 1)), M({Fr(0): I(0)}))
    D1 = lambda X: sum((I(max(hi(sum((p[j] * mag(c) for p, c in N.items() if deg(p) == d), I(0))) for j in (0, 1))) * X.pw(d - 1) for d in range(3, dm + 1)), M({Fr(0): I(0)}))
    # ---- scales
    S0 = r.pw(2) * ((1 + beta(2 * r0)) ** 2 / 2); S1 = S0 * (1 + t1); r1 = (S1 * (2 * iv.exp(2 * ell + 2 * de))).pw(Fr(1, 2)); r2 = r1 * K * iv.sqrt(Lam)
    r2m = r2.at(K0); h = r2m ** 2 / 2
    a1 = I(max(hi(sum((p[j] * mag(c) * h ** (deg(p) - 1) for p, c in N.items() if p[j]), I(0))) for j in (0, 1))) / r2m ** 2
    s2 = iv.exp(-2 * ell - 2 * de) / 2 if definite else iv.exp(-2 * ell - 2 * sig) / I('2.04')
    Ss = r2.pw(2) * s2; g1 = 2 * pi * g * a1 * K * r1.pw(2); g2 = 2 * pi * g * a1 * K * r2.pw(2); kh = 1 / (2 * s8) / (1 - 1 / (2 * s8 * g))
    grow = iv.exp(2 * pi * a1 * r2m ** 2)

    def eps(rho):
        x = rho * grow; y = x * I('1.01')
        return sum(((d - 1) * p * y.over(rf).pw(d) for d, p in phi.items()), M({Fr(0): I(0)})) * x * (2 * rf / ((n0 + 1) * (n0 - 1))), x, y
    e1 = eps(r1)[0]; e2, x2, y2 = eps(r2)
    cond('C1', sum((p * y2.over(rf).pw(d) for d, p in phi.items()), M({Fr(0): I(0)})) * rf, x2 * I('0.01')); cond('C1r', y2 * 2, rf)
    cond('C2', g2 * 8, I(1))
    for nm, rh, ga, ep in (('C3,1', r1, g1, e1), ('C3,2', r2, g2, e2)):
        cond(nm, 2 * iv.exp(2 * ell - 2) / ell ** 2 * Mm.pw(2) * kh * ep, rh.pw(2) * ga * I('0.001'))
    D1s = (I('0.6') * kh / ell * Mm * e1).over(g1); b1 = e1 * (1 / (e_ * de)); cond('C4', D1s + 4 * b1, S0 * I('0.01'))
    L1 = S1 * ((t1 / (1 + t1) - I('0.02')) / 2); X = S1 * I('1.05')
    B1 = I('0.51') * e1 + 3 * (g1 + I('2.2') * a1 * S1) * b1 + (I('0.51') * iv.exp(2 * ell + 2 * de - 2) / de ** 2 * e1.pw(2)).over(r1.pw(2))
    adm = lambda e: hi(e[0] + e[1]) >= 0 and all(hi(x + I('1.06') / t1 * (e[0] + e[1])) >= 0 for x in e)
    neg = lambda e: adm((-e[0], -e[1]))
    admitted(lambda e: adm(e) or neg(e), D(2, X), D(3, X), B1, L1, 'C5')
    cond('C6', (Lam + 2) * K.pw(2) * g1, I(1)); cond('S1<S*', S1 + D1s, Ss)
    xi = 4 * pi * g * a1 / (s2 * Lam); D2s = (I('0.6') * kh / ell * Mm * e2).over(g2); b2 = e2 * (1 / (e_ * de))
    vs = S0.over(r1.pw(2) * (s2 * Lam)) + D2s.over(Ss); cond('C7a', 2 * vs, I(1))
    B2 = I('0.51') * e2 + (xi + 2 * a1) * Ss * b2 + (I('0.51') * iv.exp(2 * ell + 2 * de - 2) / de ** 2 * e2.pw(2)).over(r2.pw(2))
    n2 = I(max(hi(mag(N[p])) for p in ((2, 0), (1, 1), (0, 2))))
    cond('C7b', xi * (1 + vs) + n2 * vs.pw(2) + (1 + vs) * V3(Ss).over(Ss.pw(2)) + B2.over(Ss.pw(2)), qm)
    if not definite:
        # nu: minimum over the cones of max(|A-row|), linear functions of u: check on small pieces
        nu = mpf(10) ** 9
        for c in cones:
            for i in range(100):
                u = c[0] + (c[1] - c[0]) * iv.mpf([mpf(i) / 100, mpf(i + 1) / 100]); y = row(u); nu = min(nu, max(lo(abs(y[0])), lo(abs(y[1]))))
        nu = I(nu); assert lo(nu) > 0
        um = I(min(min(lo(c[0]), lo(1 - c[1])) for c in cones)); Kh = Mm * (ell / (sig * (1 - tau)) / lam); Kl = K * (ell / (sig * (1 - tau))); X = Ss * I('1.02')
        XX = X.at(K0); H2 = I(max(hi(sum((p[j] * (p[l] - (l == j)) * mag(c) * XX ** (deg(p) - 2) for p, c in N.items() for l in (0, 1) if p[j] * (p[l] - (l == j)) > 0), I(0))) for j in (0, 1)))
        cond('C8', xi + D1(Ss).over(Ss), w * nu)
        top = (1 - v) * (1 - w) * nu / (2 * H2)                    # rho_tot = top S*/Khat^2
        inv = Kh.pw(2).over(Ss * top)                              # 1/rho_tot  (upper bound: sums only)
        cond('C9a', M({Fr(-2): top / (ell / (sig * (1 - tau))) ** 2}), I('0.02')); cond('C9b', M({Fr(-2): 2 * top / (ell / (sig * (1 - tau))) ** 2}), um)
        k3 = (2 * Kh).over(2 * pi * v * (1 - w) * nu * Ss); b3 = e2 * (I('0.97') / (tau * sig))
        cond('C10', 2 / (e_ * sig * th) * inv * k3 * I('1.582') * e2 * Mm.pw(2) * (1 / (1 - tau) ** 2), I('0.001')); assert lo(Kh.at(K0)) >= 1
        assert lo(tau * (Mm.at(K0) - 1)) >= mpf(1) / 3
        cond('C11', I('0.002') * th / (1 - th) + 2 * b3 * inv * (1 / (1 - th)), I('0.02'))
        il = inv * (1 / ((1 - th) * I('0.98')))                    # 1/L3
        B3 = I('0.8') * e2 + 3 * (xi + I('2.2') * a1) * Ss * b3 + I('0.76') / (tau ** 2 * sig * th) * e2.pw(2) * inv
        lim = nu * (2 * w + 1 / (2 * I(lo(Kh.at(K0)))))

        def test(e):
            for c in cones:
                y0, y1 = (sum((x * y for x, y in zip(e, row(u))), I(0)) for u in c)     # linear in u
                if min(lo(y0), lo(y1)) <= hi(lim) and max(hi(y0), hi(y1)) >= -hi(lim): return True
            return False
        one = M({Fr(0): I(1)})

        class Inv:                                                 # division by L3 given as multiplication by il
            def pw(s, n): s2_ = il.pw(n); return s2_
        # reuse 'admitted' with B/L^n = B*il^n
        class BB:
            def over(s, z): return B3 * z
            def __rmul__(s, c): return s
        import types
        cells = []; n = 1500
        for sw in (0, 1):
            for i in range(n):
                t = iv.mpf([mpf(2 * i) / n - 1, mpf(2 * i + 2) / n - 1]); e = (t, I(1)) if sw else (I(1), t)
                if test(e): cells.append(e)

        def low(d, e):
            j = 0 if lo(e[0]) != hi(e[0]) else 1; m = I((mpf(e[j].a) + mpf(e[j].b)) / 2); me = (m, e[1]) if j == 0 else (e[0], m)
            der = sum((c * p[j] * e[j] ** (p[j] - 1) * e[1 - j] ** p[1 - j] for p, c in N.items() if deg(p) == d and p[j]), I(0)); z = F(d, *me) + der * (e[j] - m)
            return lo(z) if lo(z) > 0 else (-hi(z) if hi(z) < 0 else mpf(0))
        l2 = [2 * low(2, e) for e in cells]; l3 = [6 * low(3, e) for e in cells]
        c1 = min([y for x, y in zip(l2, l3) if x == 0] or [mpf(10) ** 30]) * mpf(str(f['par']['cube'])); assert c1 > 0, 'C12: cubic part may vanish'
        q1 = min([x for x, y in zip(l2, l3) if y < c1] or [mpf(10) ** 9]); assert q1 > 0
        cond('C12a', 8 * B3 * il.pw(2) + D(2, X), I(q1)); cond('C12b', 108 * B3 * il.pw(3) + D(3, X), I(c1))
    # ---- result
    c = lam * ks; R2 = 2 * (Ss + D2s) * (1 + beta(2 * iv.sqrt(2 * Ss.at(K0)))) ** 2
    # R(r) for r_{K+1}<r<=r_K :  R/r^(1/3) <= sqrt(R2(K)) / r_{K+1}^(1/3) , decreasing in K
    C = iv.sqrt(R2.at(K0)) / iv.exp(iv.log(r0) / 3) * iv.sqrt(1 + 1 / I(K0)); assert max(R2.d) <= -1
    log('%-10s conditions hold for all K>=%d.  exponent c=%.6e  r0=%.6e  C=%.6e   closest: %s' % (name, K0, float(lo(c)), float(lo(r0)), float(hi(C)), ', '.join('%s %.3f' % x for x in sorted(ok.items(), key=lambda z: -z[1])[:3])))
    return dict(c=float(lo(c)), r0=float(lo(r0)), C=float(hi(C)), cond=ok)


if __name__ == '__main__':
    fin = json.load(open(os.path.join(RES, 'final.json')))
    for nm in (sys.argv[1:] or list(fin)):
        check(nm, fin[nm])
