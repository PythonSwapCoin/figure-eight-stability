"""Explicit exponential stability for ALL small radii, from one certified finite normal form (Theorem 2 of the paper).

Input nf (normalize.normalize), sc: the exact map is conjugate to  R o T_N o (Id+phi)  on the polydisc |z|,|w|<=rf.
K = cut-off (integer).  The radius attached to K is r_K = (kap/K)^(1/a).
For r_{K+1} < r <= r_K the cut-off K is used; all conditions are monotone in r for fixed K.
Along r=r_K every quantity is a sum of monomials c K^e with c>=0 (class Pos); a condition LHS<=RHS is stored as
quotient Q = LHS/RHS and is proved for all K>=K0 by checking that all exponents of Q are <=0 and Q(K0)<=1/1.01.

Scheme of the proof (notation of the paper):
  scale rho1 ~ r        ball normal form; if the active resonances have rank <=1 the actions move on a line and
                        the energy + the 3-jet condition stop them;
  rank 2 at rho1        alpha = p/D + x, |x|<=2 K gamma1/D;  scale rho2 = sqrt(Lam/D) K rho1, energy conservation
                        excludes S=S* except near isotropic directions of the twist;  there a second normal form in
                        a box of size ~ S*/K^2 around the escape point leaves one direction, again stopped by the 3-jet.
"""
import math
from fractions import Fraction as Fr
import numpy as np
from mpmath import mp, mpf

mp.prec = 220
E1 = 1 / (1 - mp.exp(-1)) * mpf('1.0000001')          # 1/(1-1/e) = 1.58198
X0 = mpf('1e-3')                                      # smallness threshold of the iteration lemma
RATE = mpf('1.005')
S8 = 8 * mp.sin(mp.pi / 8)
SAFE = mpf('1.01')


class Pos:
    """sum of c K^e, c>=0"""
    __slots__ = ('t',)

    def __init__(self, t):
        self.t = t if isinstance(t, dict) else {Fr(0): mpf(t)}

    @staticmethod
    def of(x):
        return x if isinstance(x, Pos) else Pos(x)

    def __add__(self, o):
        r = dict(self.t)
        for e, c in Pos.of(o).t.items():
            r[e] = r.get(e, mpf(0)) + c
        return Pos(r)
    __radd__ = __add__

    def __mul__(self, o):
        r = {}
        for e, c in self.t.items():
            for f, d in Pos.of(o).t.items():
                r[e + f] = r.get(e + f, mpf(0)) + c * d
        return Pos(r)
    __rmul__ = __mul__

    def inv(self):
        (e, c), = self.t.items()                       # only monomials can be inverted
        return Pos({-e: 1 / c})

    def __truediv__(self, o):
        return self * Pos.of(o).inv()

    def __rtruediv__(self, o):
        return Pos.of(o) * self.inv()

    def __pow__(self, n):
        if len(self.t) == 1:
            (e, c), = self.t.items()
            return Pos({e * Fr(n): c ** (mpf(Fr(n).numerator) / Fr(n).denominator)})
        r = Pos(1)
        for _ in range(int(n)):
            r = r * self
        return r

    def at(self, K):
        return sum(c * mpf(K) ** (mpf(e.numerator) / e.denominator) for e, c in self.t.items())

    def top(self):
        return max(e for e, c in self.t.items() if c > 0)


class Twist:
    """polynomial data of the twist Hamiltonian calN (turns), with coefficient errors"""

    def __init__(self, nf, sc):
        self.n0, self.n = nf['n0'], nf['n']
        self.rf = mpf(sc) * mpf(nf['rho'])
        self.phi = [mpf(float(x)) for x in nf['phi']]
        P = nf['Nc'].shape[0]; self.c = {}; self.e = {}
        for a in range(P):
            for b in range(P - a):
                if a + b >= 2:
                    s = self.rf ** (2 * (a + b) - 2)
                    self.c[a, b] = mpf(float(nf['Nc'][a, b])) / s
                    self.e[a, b] = mpf(float(nf['Nr'][a, b])) / s * (1 + mpf(10) ** -9) + abs(self.c[a, b]) * mpf(10) ** -14
        self.dmax = max(a + b for a, b in self.c)
        # relative displacement of the normalising map:  |Psi^{+-1}(z)-z| <= beta(r)|z|
        self.disp = [(mpf(sc) * mpf(q[0]), mpf(q[2])) for q in nf['disp']]

    def beta(self, r):
        return sum(4 * b * r / R for R, b in self.disp)

    def ab(self, p):
        return abs(self.c[p]) + self.e[p]

    def form(self, d, u):
        """(mid,rad) of the degree-d part on (1-u,u)"""
        m = r = mpf(0)
        for (a, b), c in self.c.items():
            if a + b == d:
                t = (1 - u) ** a * u ** b
                m += c * t; r += self.e[a, b] * abs(t)
        return m, r

    def low(self, d, u):
        m, r = self.form(d, u); return abs(m) - r

    def a1(self, rho):
        h = rho ** 2 / 2; best = mpf(0)
        for j in range(2):
            best = max(best, sum(p[j] * self.ab(p) * h ** (p[0] + p[1] - 1) for p in self.c if p[j]))
        return best / rho ** 2

    def total(self, d):
        return sum(self.ab(p) for p in self.c if sum(p) == d)

    def cmax(self, d):
        return max(self.ab(p) for p in self.c if sum(p) == d)

    def deriv(self, k, dmin, X, w):
        """bound of the k-th derivative along e (|e_j|<=w) of the part of degree>=dmin at |I_j|<=X;  X may be Pos"""
        s = Pos({})
        for d in range(max(dmin, k), self.dmax + 1):
            f = mpf(1)
            for i in range(k):
                f *= d - i
            s = s + self.total(d) * f * w ** k * Pos.of(X) ** (d - k)
        return s

    def grad(self, dmin, X):
        """bound of max_j |d_j calN_{>=dmin}| at |I_j|<=X"""
        s = Pos({})
        for d in range(dmin, self.dmax + 1):
            c = max(sum(p[j] * self.ab(p) for p in self.c if sum(p) == d) for j in range(2))
            s = s + c * Pos.of(X) ** (d - 1)
        return s

    def val(self, dmin, S):
        """bound of |calN_{>=dmin}(I)| for real I>=0, I1+I2=S"""
        s = Pos({})
        for d in range(dmin, self.dmax + 1):
            s = s + self.cmax(d) * Pos.of(S) ** d
        return s

    def quad(self):
        A, B, C = self.c[2, 0], self.c[1, 1], self.c[0, 2]     # q(u)=A(1-u)^2+B u(1-u)+C u^2
        a, b = A - B + C, B - 2 * A
        disc = b * b - 4 * a * A
        roots = [] if disc < 0 else sorted([(-b + s * mp.sqrt(disc)) / (2 * a) for s in (1, -1)])
        # error of the roots: |q| error / |q'|
        er = max(self.e[2, 0], self.e[1, 1], self.e[0, 2]) * 4
        return a, b, roots, (4 * er / abs(mp.sqrt(disc)) if roots else mpf(0)), er


DEF = dict(lam=.5, g=.2, sig=1.0, sf=.1, se=.05, vs=.3, t1=1.0, Lam=1e5, cube=.5, th=.3, ew=.05, b=.2)
Z1 = mpf('1.582'); CZ = mpf('0.51'); CB = mpf('0.80'); CX = mpf('0.76'); CE = mpf('0.97'); CD = mpf('0.6')


class Thm2:
    """conditions (C1)-(C12) of the paper, same names and same constants"""

    def __init__(self, tw, par, kap, K0, a=Fr(2, 3)):
        self.tw = tw; p = dict(DEF); p.update({k: v for k, v in par.items() if k in DEF}); p = {k: mpf(v) for k, v in p.items()}
        self.p = p; Q = self.Q = {}; self.K0 = K0 = mpf(K0); self.a = a = Fr(a); self.kap = kap = mpf(kap); n0 = tw.n0
        lam, g, se, sig, sf, vs, Lam, t1, th, ew = (p[k] for k in ('lam', 'g', 'se', 'sig', 'sf', 'vs', 'Lam', 't1', 'th', 'ew'))
        ell = RATE * lam; be = ell / (sig * (1 - sf))        # K^ = be (K+1): cut-off in the box
        assert t1 >= .5 and lam * (K0 + 1) >= 1 and Lam >= 1 and 2 * S8 * g > 1 and se <= sig and be * (K0 + 1) >= 1
        self.directions(p['cube'], p['b'], ew, be * (K0 + 1), t1)
        K = Pos({Fr(1): mpf(1)}); Kp = K + 1; M = lam * Kp   # m = floor(lam (K+1)) <= M
        r = Pos({-1 / a: kap ** (mpf(a.denominator) / a.numerator)}); self.r = r; self.r0 = r.at(K0)
        # ---- scales
        S0 = r ** 2 * ((1 + tw.beta(self.r0 * 2)) ** 2 / 2); S1 = S0 * (1 + t1)
        rho1 = (S1 * (2 * mp.exp(2 * ell + 2 * se))) ** Fr(1, 2); rho2 = rho1 * K * mp.sqrt(Lam)      # D=1 is the worst case
        r2 = rho2.at(K0); a1 = self.a1 = tw.a1(r2)
        assert mpf('1.01') * r2 * mp.exp(2 * mp.pi * a1 * r2 ** 2) < tw.rf / 2, 'radius'      # y<r_f/2 in the suspension lemma
        s2 = mp.exp(-2 * ell - 2 * se) / 2 if self.definite else mp.exp(-2 * ell - 2 * sig) / mpf('2.04')
        Sm = self.Sm = rho2 ** 2 * s2                        # S*
        gam1 = 2 * mp.pi * g * a1 * K * rho1 ** 2; gam2 = 2 * mp.pi * g * a1 * K * rho2 ** 2
        kh = 1 / (2 * S8) / (1 - 1 / (2 * S8 * g))           # kappa = kh/gamma
        E0 = mp.exp(2 * mp.pi * a1 * r2 ** 2)

        def eps(rho):
            x = rho * (E0 / tw.rf); y = x * mpf('1.01'); s = Pos({}); V = Pos({})
            for d in range(n0, tw.n + 2):
                s = s + tw.phi[d] * y ** d; V = V + (d - 1) * tw.phi[d] * y ** d
            return tw.rf ** 2 * 2 / (mpf(n0) + 1) / (n0 - 1) * x * V, s / (x * mpf('.01'))
        e1, _ = eps(rho1); e2, inv = eps(rho2)
        Q['C1 inverse of Id+phi'] = inv
        Q['C2 gamma2<=1/8'] = gam2 * 8
        for nm, rho, gam, e in (('C3a', rho1, gam1, e1), ('C3b', rho2, gam2, e2)):
            Q[nm + ' ball iteration'] = 2 * mp.exp(2 * ell - 2) * kh / X0 / ell ** 2 * M ** 2 * e / (rho ** 2 * gam)
        # ---- scale rho1, rank <= 1
        dp1 = CD * kh / ell * M * e1 / gam1; eb1 = e1 / (mp.e * se)
        assert (S1 * mpf('1.01')).at(K0) <= Sm.at(K0) and max(x[0] for x in S1.t.items()) <= max(x[0] for x in Sm.t.items())
        Q['C4 start'] = (dp1 + 4 * eb1) / (S0 * mpf('.01'))
        L1 = S1 * ((t1 / (1 + t1) - mpf('.02')) / 2); X1 = S1 * mpf('1.05')
        B1 = CZ * e1 + 3 * (gam1 + mpf('2.2') * a1 * S1) * eb1 + CZ * mp.exp(2 * ell + 2 * se - 2) / se ** 2 * e1 ** 2 / rho1 ** 2
        Q['C5a rank 1, quadratic'] = (8 * B1 / L1 ** 2 + tw.deriv(2, 3, X1, 1)) / self.q1
        if self.c1 is not None:
            Q['C5b rank 1, cubic'] = (108 * B1 / L1 ** 3 + tw.deriv(3, 4, X1, 1)) / self.c1
        # ---- rank 2: rational point, energy
        Q['C6 rational point'] = (Lam + 2) * K ** 2 * gam1
        xS = 4 * mp.pi * g * a1 / (s2 * Lam); xm = 2 * K * gam1                                       # |x|/S*, |x|
        dp2 = CD * kh / ell * M * e2 / gam2; eb2 = e2 / (mp.e * se)
        sg = S0 / (rho1 ** 2 * (s2 * Lam)) + dp2 / Sm                                                 # S(0)/S*
        B2 = CZ * e2 + (xm + 2 * a1 * Sm) * eb2 + CZ * mp.exp(2 * ell + 2 * se - 2) / se ** 2 * e2 ** 2 / rho2 ** 2
        Q['C7a energy'] = (xS * (1 + sg) + tw.cmax(2) * sg ** 2 + tw.val(3, Sm) / Sm ** 2 * (1 + sg) + B2 / Sm ** 2) / self.qm
        Q['C7b start'] = sg * 2
        if not self.definite:
            nu = self.nur; X = Sm * mpf('1.02'); H2 = self.hess(X.at(K0)); Kh = be * Kp
            Q['C8 frequency'] = (xS + tw.grad(3, Sm) / Sm) / (ew * nu)
            top = (1 - vs) * (1 - ew) * nu / (2 * H2)        # total box  = top S*/K^2
            irt = Kh * Kh / (Sm * top); rtu = top / (be * K) ** 2
            Q['C9a box size'] = rtu / mpf('.02'); Q['C9b actions positive'] = 2 * rtu / self.umin
            ir = irt / th; irb = irt / (1 - th)              # 1/(complex margin), 1/(real box)
            k2 = 2 * Kh / (2 * mp.pi * vs * (1 - ew) * nu * Sm)
            Q['C10 box iteration'] = 2 / (mp.e * sig) * ir * k2 * Z1 * e2 * M ** 2 / (1 - sf) ** 2 / X0
            eb3 = CE / (sf * sig) * e2
            assert sf * (lam * (K0 + 1) - 1) >= mpf(1) / 3      # (C10): tau m >= 1/3
            B3 = CB * e2 + 3 * (xm + mpf('2.2') * a1 * Sm) * eb3 + CX / (sf ** 2 * sig) * e2 ** 2 * ir
            Q['C11 shifts'] = (mpf('.002') * th / (1 - th) + 2 * eb3 * irb) / mpf('.02')
            il = irb / mpf('.98')
            Q['C12a box, quadratic'] = (8 * B3 * il ** 2 + tw.deriv(2, 3, X, 1)) / self.q1b
            Q['C12b box, cubic'] = (108 * B3 * il ** 3 + tw.deriv(3, 4, X, 1)) / self.c1b
        self.R2 = 2 * (Sm + dp2) * ((1 + tw.beta(mp.sqrt(2 * Sm.at(K0)) * 2)) ** 2 * mpf('1.0001'))
        self.bad = [k for k, q in Q.items() if q.top() > 0 or not q.at(K0) * SAFE <= 1]

    def ok(self):
        return not self.bad

    def hess(self, X):
        """max_j sum_l |d_j d_l calN| at |I|<=X"""
        best = mpf(0)
        for j in range(2):
            s = mpf(0)
            for p in self.tw.c:
                for l in range(2):
                    f = p[j] * (p[l] - (l == j))
                    if f > 0:
                        s += f * self.tw.ab(p) * X ** (sum(p) - 2)
            best = max(best, s)
        return best

    def directions(self, cube, bfrac, ew, K2min, t1):
        """3-jet condition: every admissible e (|e|_max=1) has |2 N2(e)|>=q1 or |6 N3(e)|>=c1.
        Admissible at scale rho1: directions from a point with S<=S0 to a point with S=(1+t1)S0 of the quadrant I>=0,
        i.e. both components >= -(1/t1)(e1+e2) for the sign with e1+e2>0.  Isotropic directions in the quadrant: cones."""
        tw = self.tw; key = (float(cube), float(bfrac), float(ew), K2min >= 20, float(t1)); cache = tw.__dict__.setdefault('_dir', {})
        if key in cache:
            self.__dict__.update(cache[key]); return
        a, b, roots, er, qer = tw.quad(); out = {}
        M = 400; h = mpf(2) / M

        def cell(d, t, sw):
            """lower bound of |form_d(1,t')| (sw=0) or |form_d(t',1)| (sw=1) for |t'-t|<=h/2"""
            m = [mpf(0)] * (d + 1); r = mpf(0)
            for (i, j), c in tw.c.items():
                if i + j == d:
                    q = i if sw else j
                    for k in range(q + 1):
                        m[k] += c * math.comb(q, k) * t ** (q - k)
                    r += tw.e[i, j] * mpf('1.01')
            return abs(m[0]) - r - sum(abs(m[k]) * (h / 2) ** k for k in range(1, d + 1))
        if '_cells' not in tw.__dict__:                       # independent of the parameters
            cells = [(sw, -1 + h * (mpf(i) + mpf(1) / 2)) for sw in (0, 1) for i in range(M)]
            tw._cells = cells, [2 * cell(2, t, sw) for sw, t in cells], [6 * cell(3, t, sw) for sw, t in cells]
        cells, q, cubic = tw._cells
        lim = mpf('1.06') / t1
        adm1 = []
        for sw, t in cells:                                   # margin h for the cell width
            sg = 1 if 1 + t >= 0 else -1
            adm1.append(min(t, mpf(1)) * sg + h >= -lim * (abs(1 + t) + h))
        q1 = [x for x, k in zip(q, adm1) if k]
        iso = {}
        for u in roots:
            m, rr = tw.form(3, u); iso[u] = 6 * (abs(m) - rr) / max(abs(u), abs(1 - u)) ** 3
        cu = None
        if min(q1) > 0:
            out['q1'], out['c1'] = min(q1), None
        else:
            cu = cubic
            near = [iso[u] for u in roots if min(u, 1 - u) >= -lim * mpf('1.1') - 3 * h]
            assert near, 'directions not resolved'
            out['c1'] = min(near) * cube; assert out['c1'] > 0, 'cubic form not certified nonzero on an isotropic direction'
            low = [x for x, y, k in zip(q, cu, adm1) if k and y < out['c1']]
            out['q1'] = min(low) if low else mpf(10) ** 6
            assert out['q1'] > 0, 'directions not resolved'
        ins = [u for u in roots if -er <= u <= 1 + er]
        out['cones'] = ins; out['definite'] = not ins; out['roots'] = roots
        pts = [mpf(0), mpf(1)]
        aa, bb = a, tw.c[1, 1] - 2 * tw.c[2, 0]; vx = -bb / (2 * aa) if aa else mpf(-1)
        if not ins:
            if 0 < vx < 1:
                pts.append(vx)
        else:
            bz = min([min(u, 1 - u) for u in ins] + [abs(ins[-1] - ins[0]) / 2 if len(ins) > 1 else mpf(1)]) * bfrac
            assert bz > 100 * er, 'isotropic direction too close to an axis'
            for u in ins:
                pts += [u - bz, u + bz]
            if len(ins) > 1 and 0 < vx < 1:
                pts.append(vx)                                # interior maximum of |q| between the roots: harmless
            out['bz'] = bz; out['umin'] = min(min(u - bz, 1 - u - bz) for u in ins)
            A = tw.c; nn = 200; best = None
            a_abs = max(2 * abs(A[2, 0]) + abs(A[1, 1]), abs(A[1, 1]) + 2 * abs(A[0, 2])) * mpf('1.01')
            for u in ins:
                for i in range(nn + 1):
                    v = u - bz + 2 * bz * mpf(i) / nn
                    x1 = abs(2 * A[2, 0] * (1 - v) + A[1, 1] * v); x2 = abs(A[1, 1] * (1 - v) + 2 * A[0, 2] * v)
                    sl = max(abs(A[1, 1] - 2 * A[2, 0]), abs(2 * A[0, 2] - A[1, 1])) * bz / nn + 3 * max(tw.e[2, 0], tw.e[1, 1], tw.e[0, 2])
                    y = max(x1, x2) - sl; best = y if best is None else min(best, y)
            out['nur'] = best; assert best > 0
            # directions e that can occur in the box:  |e.A(1-u,u)| <= tau for some u in a cone neighbourhood, where
            # e.Omega*/S* is at most nu/(2 K2 ) and |Omega*/S* - A(1-u,u)| <= ew nu  (two components)
            tau = best * (2 * ew + (mpf(1) / 40 if K2min >= 20 else mpf(1) / 2))
            adm = []
            for sw, t in cells:
                e = (t, mpf(1)) if sw else (mpf(1), t); ok = False
                for u in ins:
                    lo = None
                    f = [e[0] * (2 * A[2, 0] * (1 - v) + A[1, 1] * v) + e[1] * (A[1, 1] * (1 - v) + 2 * A[0, 2] * v) for v in (u - bz, u + bz)]
                    pad = h / 2 * (2 * a_abs) + tau
                    if min(f) <= pad and max(f) >= -pad:      # linear in v: values fill [min f, max f]
                        ok = True
                adm.append(ok)
            cu = cubic
            out['c1b'] = min(iso[u] for u in ins) * cube; assert out['c1b'] > 0, 'cubic form not certified nonzero on an isotropic direction'
            low = [x for x, y, k in zip(q, cu, adm) if k and y < out['c1b']]
            out['q1b'] = min(low) if low else mpf(10) ** 6
            assert out['q1b'] > 0, 'box directions not resolved'
        out['qm'] = min(tw.low(2, u) for u in pts) * mpf('.999'); assert out['qm'] > 0
        cache[key] = out; self.__dict__.update(out)
