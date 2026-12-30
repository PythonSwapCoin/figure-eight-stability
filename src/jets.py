"""Second, independent computation of the return maps: certified 5-jets at the EXACT periodic orbit.

Only Python integers are used for the numbers (fixed point, P fractional bits); floats are used for upward-safe bounds.
Nothing is shared with flowr/flowl/rigor (different variables, different error analysis):
  algebra  A_n = polynomials in 4 variables modulo degree n+1, l1 norm (a Banach algebra);
  B        = power series in the time s with coefficients in A_n, l1 norm at s=1 (a Banach algebra);
  ODE      x'=h F(x) for the 8 variables (A,B,p2,p3), A=x2-x1, B=x3-x1, C=B-A, masses 1,1,m, force r|r|^-3.
One step: the Taylor polynomial y^ of order K has a defect  d = y^' - h F(y^)  that is bounded in B from the coefficients;
the true solution satisfies  |y-y^| <= exp(h M) (|y(0)-y^(0)| + |d|)  with M >= |DF| on the tube (entrywise, B-norm).
Every map is computed from collinear configuration to collinear configuration (at most one close approach each), the
exact orbit is located by an interval Newton argument in local frames, and the local maps are composed.
"""
import os, sys, math, time, pickle
from operator import mul
import numpy as np
from mpmath import mp, mpf, matrix

mp.prec = 420
P = 200                                                # fractional bits
HALF = 1 << (P - 1); ONE = 1 << P
ULP = 2.0 ** -P
Q = 24                                                 # step sizes are multiples of 2^-Q
SF = 1 + 1e-9                                          # safety factor for float bounds

# ---- monomials ------------------------------------------------------------------------------------------------
NMAX = 5
EXPS = [(a, b, c, d) for g in range(NMAX + 1) for a in range(g, -1, -1) for b in range(g - a, -1, -1) for c in range(g - a - b, -1, -1) for d in [g - a - b - c]]
IDX = {e: i for i, e in enumerate(EXPS)}
DEG = [sum(e) for e in EXPS]
SIZE = [sum(1 for d in DEG if d <= n) for n in range(NMAX + 1)]
PAIRS = [[] for _ in EXPS]; SQP = [[] for _ in EXPS]; SQD = [None] * len(EXPS)
for _i, _e in enumerate(EXPS):
    for _j, _f in enumerate(EXPS):
        if DEG[_i] + DEG[_j] <= NMAX:
            _t = IDX[tuple(x + y for x, y in zip(_e, _f))]
            PAIRS[_t].append((_i, _j))
            if _i < _j:
                SQP[_t].append((_i, _j))
            elif _i == _j:
                SQD[_t] = _i
UNIT = [IDX[tuple(int(a == i) for a in range(4))] for i in range(4)]


def precision(p):
    global P, HALF, ONE, ULP
    P = p; HALF = 1 << (P - 1); ONE = 1 << P; ULP = 2.0 ** -P


def fx(x):
    """mp number -> fixed point (nearest)"""
    return int(mp.nint(mpf(x) * mpf(2) ** P))


def fl(n):
    """integer (fixed point) -> float upper bound of its absolute value"""
    return float(abs(n) >> max(0, abs(n).bit_length() - 60)) * 2.0 ** (max(0, abs(n).bit_length() - 60) - P) * (1 + 1e-15) + 2.0 ** (-P - 40)


class J:
    """jet with error: exact element = c + (anything of l1 norm <= e)"""
    __slots__ = ('c', 'e')

    def __init__(self, c, e=0.0):
        self.c, self.e = c, e

    def norm(self):
        return (fl(sum(map(abs, self.c))) + self.e) * SF

    def __add__(self, o):
        return J([a + b for a, b in zip(self.c, o.c)], (self.e + o.e) * SF)

    def __sub__(self, o):
        return J([a - b for a, b in zip(self.c, o.c)], (self.e + o.e) * SF)

    def __neg__(self):
        return J([-a for a in self.c], self.e)

    def __mul__(self, o):
        a, b = self.c, o.c; n = len(a)
        c = [(sum(a[i] * b[j] for i, j in PAIRS[t]) + HALF) >> P for t in range(n)]
        return J(c, (self.norm() * o.e + self.e * o.norm() + n * ULP) * SF)

    def rat(self, p, q):
        """times the rational p/q"""
        return J([(a * p) // q for a in self.c], (self.e * abs(p) / abs(q) + len(self.c) * ULP) * SF)

    def inv(self):
        n = len(self.c); a = J(self.c); x = J([fx(1 / mpf(self.c[0]) * mpf(2) ** P)] + [0] * (n - 1)); two = const(2, n)
        for _ in range(4):
            x = J((x * (two - a * x)).c)
        r = (const(1, n) - self * x).norm(); assert r < .5
        return J(x.c, x.norm() * r / (1 - r) * SF)

    def isqrt(self):
        """1/sqrt, positive constant term"""
        n = len(self.c); a = J(self.c); x = J([fx(1 / mp.sqrt(mpf(self.c[0]) * mpf(2) ** -P))] + [0] * (n - 1)); three = const(3, n)
        for _ in range(4):
            x = J([v >> 1 for v in (x * (three - a * (x * x))).c])
        r = (const(1, n) - self * (x * x)).norm(); assert r < .5
        return J(x.c, x.norm() * r * SF)                 # |(1-r)^(-1/2)-1|<=r for r<=1/2


def const(v, n):
    return J([int(v) << P] + [0] * (n - 1))


# ---- one Taylor step ------------------------------------------------------------------------------------------

def conv(a, br, n):
    out = []
    for t in range(n):
        s = 0
        for i, j in PAIRS[t]:
            s += sum(map(mul, a[i], br[j]))
        out.append((s + HALF) >> P)
    return out


def square(a, ar, n):
    out = []
    for t in range(n):
        s = 0
        for i, j in SQP[t]:
            s += sum(map(mul, a[i], ar[j]))
        s += s
        if SQD[t] is not None:
            s += sum(map(mul, a[SQD[t]], ar[SQD[t]]))
        out.append(s)
    return out


class Step:
    """Taylor coefficients (normalised to s in [0,1]) of the solution starting at the 8 jets y"""

    def __init__(self, y, hn, K, m):
        n = len(y[0]); self.n, self.K, self.hn, self.m = n, K, hn, m; mn, md = m
        R = range(n); Y = [[[v[i]] for i in R] for v in y]            # Y[v][monomial][order]
        C = [[[Y[2 + d][i][0] - Y[d][i][0]] for i in R] for d in range(2)]
        rs = [(Y[0], Y[1]), (Y[2], Y[3]), (C[0], C[1])]
        S = [[[] for _ in R] for _ in range(3)]; G = [[[] for _ in R] for _ in range(3)]; s0i = []; self.eg0 = []
        sh = Q; hh = 1 << (Q - 1)
        for k in range(K):
            f = []
            for c in range(3):
                rx, ry = rs[c]; rxr = [q[::-1] for q in rx]; ryr = [q[::-1] for q in ry]
                sq = [(a + b + HALF) >> P for a, b in zip(square(rx, rxr, n), square(ry, ryr, n))]
                for i in R:
                    S[c][i].append(sq[i])
                if k == 0:
                    u = J(sq).isqrt(); g = u * u * u; s0i.append(u * u)
                    self.eg0.append(((const(1, n) - J(sq) * J(sq) * J(sq) * (J(g.c) * J(g.c))).norm()) * SF)
                    gk = g.c
                else:
                    w = [[(j + 2 * k) * S[c][i][j] for j in range(1, k + 1)] for i in R]
                    q = conv(w, [G[c][i][::-1] for i in R], n)
                    b = s0i[c].c
                    gk = [-((sum(q[i] * b[j] for i, j in PAIRS[t]) >> P) // (2 * k)) for t in R]
                for i in R:
                    G[c][i].append(gk[i])
                gr = [q[::-1] for q in G[c]]
                f.append((conv(rx, gr, n), conv(ry, gr, n)))
            for d in range(2):
                p2, p3 = Y[4 + d], Y[6 + d]; fA, fB, fC = f[0][d], f[1][d], f[2][d]
                for i in R:
                    a2, a3 = p2[i][k], p3[i][k]; q3 = (a3 * md) // mn; mc = (fC[i] * mn) // md
                    Y[d][i].append(((2 * a2 + a3) * hn // (k + 1) + hh) >> sh)
                    Y[2 + d][i].append(((a2 + a3 + q3) * hn // (k + 1) + hh) >> sh)
                    Y[4 + d][i].append(((mc - fA[i]) * hn // (k + 1) + hh) >> sh)
                    Y[6 + d][i].append((-((fB[i] * mn) // md + mc) * hn // (k + 1) + hh) >> sh)
                    C[d][i].append(Y[2 + d][i][k + 1] - Y[d][i][k + 1])
        self.Y, self.C, self.S, self.G = Y, C, S, G; self.s0 = [s0i[c] for c in range(3)]
        nr = lambda Z: np.array([fl(sum(abs(Z[i][k]) for i in R)) for k in range(len(Z[0]))]) * SF
        self.NY = [nr(Z) for Z in Y]; self.NC = [nr(Z) for Z in C]; self.NS = [nr(Z) for Z in S]; self.NG = [nr(Z) for Z in G]

    def bounds(self, e):
        """(defect vector, exp(hM)) in the algebra B, for initial errors e (8 floats)"""
        K, n = self.K, self.n; m = self.m[0] / self.m[1]; h = self.hn / 2 ** Q; rnd = 8 * n * ULP
        nr = [(self.NY[0], self.NY[1]), (self.NY[2], self.NY[3]), (self.NC[0], self.NC[1])]
        er = [(e[0], e[1]), (e[2], e[3]), (e[0] + e[2], e[1] + e[3])]
        U = []; dg = []; X = []
        for c in range(3):
            conv2 = np.convolve(nr[c][0], nr[c][0]) + np.convolve(nr[c][1], nr[c][1])
            dS = conv2[K:].sum() * SF + K * rnd                         # |r^.r^ - S^|
            c0 = float(self.S[c][0][0] >> (P - 60)) * 2.0 ** -60 * (1 - 1e-12)
            x = [float(nr[c][d].sum()) * SF for d in range(2)]
            slack = 2 * sum(x[d] * er[c][d] for d in range(2)) + sum(q * q for q in er[c]) + dS
            z = (float(self.NS[c].sum()) * SF - c0 + slack) / c0
            assert z < .98, 'step too long %.3f' % z
            u = c0 ** -.5 * (1 - z) ** -.5 * SF                         # bound of |sigma^(-1/2)| on the tube
            sq = c0 ** .5 * (1 + z) ** .5 * SF
            cv = np.convolve(self.NS[c], self.NG[c]); k = np.arange(len(cv))
            Dg = 1.5 * (k[K:] * cv[K:]).sum() * SF + 4 * K * K * rnd * (1 + float(self.NS[c].sum())) * (1 + float(self.NG[c].sum()))
            dgh = u ** 3 * (self.eg0[c] + sq * Dg) * SF                 # |G^ - S^^(-3/2)|
            dg.append((dgh + 1.5 * u ** 5 * dS) * SF)
            U.append(u); X.append(x)
        df = [[(X[c][d] * dg[c] + np.convolve(nr[c][d], self.NG[c])[K:].sum() + K * rnd) * SF for d in range(2)] for c in range(3)]
        dd = np.zeros(8); r2 = 4 * K * rnd
        for d in range(2):
            p2, p3 = self.NY[4 + d][K], self.NY[6 + d][K]
            dd[d] = h * (2 * p2 + p3); dd[2 + d] = h * (p2 + p3 + p3 / m)
            dd[4 + d] = h * (df[0][d] + m * df[2][d]); dd[6 + d] = h * m * (df[1][d] + df[2][d])
        dd = (dd * SF + r2) * SF
        X = [[X[c][d] + er[c][d] for d in range(2)] for c in range(3)]
        D = [np.array([[U[c] ** 3 * ((i == j) + 3 * X[c][i] * X[c][j] * U[c] ** 2) for j in range(2)] for i in range(2)]) for c in range(3)]
        M = np.zeros((8, 8)); I = np.eye(2)
        M[0:2, 4:6] = 2 * I; M[0:2, 6:8] = I; M[2:4, 4:6] = I; M[2:4, 6:8] = (1 + 1 / m) * I
        M[4:6, 0:2] = D[0] + m * D[2]; M[4:6, 2:4] = m * D[2]; M[6:8, 0:2] = m * D[2]; M[6:8, 2:4] = m * (D[1] + D[2])
        A = M * h * SF; E = np.eye(8); T = np.eye(8)
        for k in range(1, 400):
            T = T @ A / k; E = E + T
            if k > 2 * A.sum(axis=1).max() and T.max() < 1e-20 * E.max():
                break
        self.M = M
        return dd, E * SF

    def end(self):
        return [[sum(q) for q in v] for v in self.Y]

    def at(self, tau):
        """the 8 variables and their s-derivatives at s=tau (jet, norm<=1), as jets without the integration error"""
        n = self.n; out = []; der = []
        for v in self.Y:
            x = J([q[self.K] for q in v]); d = J([0] * n)
            for k in range(self.K - 1, -1, -1):
                d = d * tau + x
                x = x * tau; x.c = [a + q[k] for a, q in zip(x.c, v)]
            out.append(x); der.append(d)
        return out, der


# ---- a piece: collinear -> collinear ----------------------------------------------------------------------------

def start(X, T, sc, E, m, sgn, n):
    """jets of the 8 variables at a collinear configuration with section coordinates X + T sc xi"""
    mn, md = m; q = []
    for i in range(4):
        c = [fx(X[i])] + [0] * (n - 1)
        if n > 1:
            for j in range(4):
                c[UNIT[j]] = fx(mpf(T[i, j]) * sc)
        q.append(J(c, 6 * ULP))
    Q1, Q2, P1, P2 = q; one = const(1, n)
    i1 = Q1.inv(); d = Q1 - Q2; a2 = Q2 if Q2.c[0] > 0 else -Q2; a3 = d if d.c[0] > 0 else -d
    V = i1 + (a2.inv() + a3.inv()).rat(mn, md)
    rat = Q2 * i1; r1 = rat - one; p1 = P1 + P2
    D = rat * rat + r1 * r1; D.c = list(D.c); D.c[0] += fx(mpf(md) / mn); D.e += ULP
    En = J([fx(E)] + [0] * (n - 1), ULP)
    N = (V + En).rat(2, 1) - p1 * p1 - P1 * P1 - (P2 * P2).rat(md, mn)
    w = N * (N * D).isqrt()                               # sqrt(N/D)
    if sgn < 0:
        w = -w
    z = J([0] * n)
    return [Q1, z, Q2, z, P1, -(rat * w), P2, w]


def plan(X, E, m, sgn, tend, K, D, sc=0, T=None):
    """step sizes from a scalar (n=0) run"""
    y = [q.c for q in start(X, T, 0, E, m, sgn, 1)]; t = 0; hs = []; tq = int(round(tend * 2 ** Q)); h = int(.02 * 2 ** Q)
    while t < tq:
        for _ in range(60):
            left = tq - t
            hh = left if h >= left else (left // 2 if 2 * h > left else h)
            s = Step(y, max(1, hh), K, m)
            v = max(max(float(q[K]) for q in s.NY), 1e-300); g = (10.0 ** -D / v) ** (1 / K)
            if v > 10.0 ** -D * 3:
                h = max(1, int(hh * min(.9, g * .97))); continue
            break
        hs.append(max(1, hh)); t += hs[-1]; y = s.end(); h = max(1, int(hh * min(1.6, g * .97)))
    # last step: the crossing is at |s| <= 1 with some room
    c = lambda i: mpf(y[i][0]) * mpf(2) ** -P
    mm = mpf(m[0]) / m[1]
    va = [2 * c(4) + c(6), 2 * c(5) + c(7)]; vb = [c(4) + c(6) * (1 + 1 / mm), c(5) + c(7) * (1 + 1 / mm)]
    tau = -(c(0) * c(3) - c(1) * c(2)) / (va[0] * c(3) + c(0) * vb[1] - va[1] * c(2) - c(1) * vb[0])
    return hs, tau


def piece(X, T, E, m, sgn, X1, Ti1, sc, tend, n, K, D, delta, log=None):
    """local 5-jet  T1^-1 (Pi(X+T sc xi) - X1)/sc, error bound valid for every centre within delta (max norm) of X"""
    N = SIZE[n]; t0 = time.time()
    hs, tau0 = plan(X, E, m, sgn, tend, K, D)
    y = start(X, T, sc, E, m, sgn, N)
    # dependence of the start on the centre: bounded by 1e3 (1+max|coef|)^3 delta, checked with a shifted centre below
    lip = start_lip(X, E, m)
    e = np.array([q.e for q in y]) + delta * lip; c = [q.c for q in y]; amp = np.eye(8)
    for hn in hs:
        s = Step(c, hn, K, m); dd, Ex = s.bounds(e); e = Ex @ (e + dd) * SF; c = s.end(); amp = Ex @ amp
    e1 = e
    for fac in (.1, .3, .8, 1.6):
        hl = max(int(hs[-1] * fac), 1 << 6, int(abs(tau0) * 2 ** Q * 4) + 1)
        if tau0 < 0:                                      # crossing slightly before the end of the regular steps: step back
            hl = -hl
        s = Step(c, hl, K, m); dd, Ex = bounds_signed(s, e1); e = Ex @ (e1 + dd) * SF
        tau = J([fx(tau0 * 2 ** Q / hl)] + [0] * (N - 1))
        for _ in range(6):
            v, d = s.at(tau); F = v[0] * v[3] - v[1] * v[2]; dF = d[0] * v[3] + v[0] * d[3] - d[1] * v[2] - v[1] * d[2]
            a = J(dF.inv().c); tau = J((tau - a * F).c)
            if tau.norm() > 50:
                break
        if tau.norm() < .85:
            break
    v, d = s.at(tau); F = v[0] * v[3] - v[1] * v[2]; dF = d[0] * v[3] + v[0] * d[3] - d[1] * v[2] - v[1] * d[2]; a = dF.inv()
    nt = tau.norm(); assert nt < .9, 'crossing outside the last step %.3f' % nt
    ny = [float(q.sum()) * SF for q in s.NY]; nd = [float((np.arange(K + 1) * q).sum()) * SF for q in s.NY]
    ndd = [float((np.arange(K + 1) ** 2 * q).sum()) * SF for q in s.NY]
    eD = ny[0] * e[3] + ny[3] * e[0] + ny[1] * e[2] + ny[2] * e[1] + 2 * max(e) ** 2
    rad = 2 * a.norm() * (F.norm() + eD) * SF
    # derivative of the exact D minus dF on the ball |tau'-tau|<=rad  (|eps'|<=|h|(M|eps|+..)<=1e6 max e is generous, checked)
    hM = float((s.M * abs(hl) / 2 ** Q).sum(axis=1).max()); ed = (hM * e.max() + dd.max()) * 2 * SF
    dv = 4 * max(ny) * ed + 4 * max(nd) * e.max() + rad * (4 * max(ny) * max(ndd) + 4 * max(nd) ** 2)
    assert a.norm() * dv + (const(1, N) - a * dF).norm() < .5 and nt + rad < 1
    st = [J(q.c, q.e + e[i] + rad * nd[i]) for i, q in enumerate(v)]
    u = (st[0] * st[0] + st[1] * st[1]).isqrt(); ex, ey = st[0] * u, st[1] * u
    sec = [ex * st[0] + ey * st[1], ex * st[2] + ey * st[3], ex * st[4] + ey * st[5], ex * st[6] + ey * st[7]]
    val = [mpf(q.c[0]) * mpf(2) ** -P for q in sec]; w3 = ex * st[7] - ey * st[6]
    dif = [J([q.c[0] - fx(X1[i])] + list(q.c[1:]), q.e + ULP) for i, q in enumerate(sec)]
    out = []
    for i in range(4):
        r = J([0] * N)
        for j in range(4):
            f = mpf(Ti1[i, j]) / sc; fi = int(mp.nint(f * mpf(2) ** P)); q = dif[j]
            r = r + J([(a * fi) >> P for a in q.c], (q.e * float(abs(f)) * (1 + 1e-9) + N * ULP + q.norm() * ULP) * SF)
        out.append(r)
    t = mpf(sum(hs)) / 2 ** Q + mpf(tau.c[0]) * mpf(2) ** -P * hl / 2 ** Q
    return dict(c=[r.c for r in out], e=max(r.e for r in out), t=t, val=val, sgn=1 if w3.c[0] > 0 else -1, steps=len(hs) + 1, amp=float(amp.sum(axis=1).max()),
                ephys=float(e.max()), time=time.time() - t0)


def bounds_signed(s, e):
    """a step with negative h: same bounds with |h|"""
    if s.hn > 0:
        return s.bounds(e)
    s.hn = -s.hn
    try:
        return s.bounds(e)
    finally:
        s.hn = -s.hn


def start_lip(X, E, m):
    """|d(state)/d(Q1,Q2,P1,P2)| (max row sum), evaluated on intervals of half width 1e-6 around X"""
    from mpmath import iv
    iv.prec = 100
    I = [iv.mpf([mp.nstr(mpf(x) - mpf('1e-6'), 30), mp.nstr(mpf(x) + mpf('1e-6'), 30)]) for x in X]
    q1, q2, p1, p2 = I; mm = iv.mpf(m[0]) / m[1]; E = iv.mpf(mp.nstr(mpf(E), 40))
    ab = lambda z: z if z.a > 0 else -z; sg = lambda z: 1 if z.a > 0 else -1
    assert all(z.a > 0 or z.b < 0 for z in (q2, q1 - q2))
    V = 1 / q1 + mm / ab(q2) + mm / ab(q1 - q2)
    N = 2 * (V + E) - (p1 + p2) ** 2 - p1 ** 2 - p2 ** 2 / mm
    rt = q2 / q1; D = 1 / mm + rt ** 2 + (rt - 1) ** 2
    dV = [-1 / q1 ** 2 - mm * sg(q1 - q2) / (q1 - q2) ** 2, -mm * sg(q2) / q2 ** 2 + mm * sg(q1 - q2) / (q1 - q2) ** 2]
    dN = [2 * dV[0], 2 * dV[1], -2 * (p1 + p2) - 2 * p1, -2 * (p1 + p2) - 2 * p2 / mm]
    dr = [-q2 / q1 ** 2, 1 / q1]; dD = [2 * (2 * rt - 1) * d for d in dr] + [0, 0]
    w = iv.sqrt(N / D); mag = lambda z: float(max(abs(z.a), abs(z.b)))
    dw = [(dN[j] / N - dD[j] / D) * w / 2 for j in range(4)]
    dy = [-(rt * dw[j] + (dr[j] * w if j < 2 else 0)) for j in range(4)]
    return max(1.0, sum(mag(iv.mpf(z)) for z in dw), sum(mag(iv.mpf(z)) for z in dy)) * 1.01


def tm(p):
    return mpf(float(p[0])) + mpf(float(p[1]))


def job(a):
    i, args, prec = a
    precision(prec); args = list(args); args[1] = matrix(args[1]); args[6] = matrix(args[6])
    try:
        r = piece(*args); r['i'] = i; return r
    except AssertionError as ex:
        return dict(i=i, fail=str(ex))


def load(name):
    HERE = os.path.dirname(os.path.abspath(__file__))
    d = pickle.load(open(os.path.join(HERE, '..', 'results', 'orbit_%s.pkl' % name), 'rb'))
    X = [[tm(v) for v in x] for x in d['X']]
    T = [matrix([[tm(v) for v in r] for r in t]) for t in d['T']]
    return d, X, T


def fmat(r, sc=1):
    return matrix([[mpf(r['c'][a][UNIT[b]]) * mpf(2) ** -r['P'] for b in range(4)] for a in range(4)])


def shoot(pool, d, X, Ts, sc, n, K, D, delta, prec):
    """all pieces in parallel;  Ts: frames (list) or None"""
    M = len(X); Id = mp.eye(4)
    jobs = [(i, (X[i], (Ts[i] if Ts else Id).tolist(), d['E'], d['m3'], d['sgn'][i], X[(i + 1) % M], ((Ts[(i + 1) % M] ** -1) if Ts else Id).tolist(), sc, float(d['ts'][i]), n, K, D, delta), prec) for i in range(M)]
    jobs.sort(key=lambda j: -j[1][8]); R = [None] * M
    for r in pool.imap_unordered(job, jobs, chunksize=1):
        assert 'fail' not in r, r
        r['P'] = prec; R[r['i']] = r
    for i in range(M):
        assert R[i]['sgn'] == d['sgn'][(i + 1) % M]
    return R


def refine(pool, d, X, K=84, D=74, prec=330, log=print):
    """Newton (multiple shooting) with linear jets in plain coordinates; not rigorous, only improves the centres X"""
    M = len(X); sc = mpf(2) ** -60
    for it in range(4):
        R = shoot(pool, d, X, None, sc, 1, K, D, 0.0, prec)
        F = [matrix([mpf(r['c'][k][0]) * mpf(2) ** -prec * sc for k in range(4)]) for r in R]
        Js = [fmat(r) for r in R]
        A = mp.eye(4); b = matrix(4, 1)
        for i in range(M):
            b = Js[i] * b + F[i]; A = Js[i] * A
        x = mp.lu_solve(mp.eye(4) - A, b); big = 0
        for i in range(M):
            X[i] = [X[i][k] + x[k] for k in range(4)]; big = max(big, float(mp.norm(x))); x = Js[i] * x + F[i]
        log('  refine %d: residual %.1e correction %.1e' % (it, float(max(mp.norm(f) for f in F)), big))
        if big < 1e-60:
            break
    return X


rows = lambda A: max(sum(abs(A[i, j]) for j in range(A.cols)) for i in range(A.rows))


def existence(R0, R, d, X, Ts, sc, delta, log=print):
    """interval Newton argument for the closed orbit in the local frames.
    R0: exact-centre run (constant terms c0 with error e0), R: run valid for all centres within delta (derivatives L_i +- e_i)"""
    M = len(X); L = [fmat(r) for r in R]; A = mp.eye(4)
    c0 = max(max(abs(mpf(r['c'][k][0])) * mpf(2) ** -r['P'] for k in range(4)) for r in R0); e0 = max(r['e'] for r in R0); e1 = max(r['e'] for r in R)
    # solution operator of  x_{i+1} = L_i x_i + g_i  (cyclic):  C = bound of max|x_i| / max|g_i|
    for l in L:
        A = l * A
    B = (mp.eye(4) - A) ** -1; Phi = [mp.eye(4)]                     # Phi[i]=L_{i-1}..L_0
    for l in L:
        Phi.append(l * Phi[-1])
    Pi = [f ** -1 for f in Phi]
    s0 = sum(rows(B * A * Pi[i + 1]) for i in range(M))
    C = max(rows(Phi[i]) * s0 + sum(rows(Phi[i] * Pi[j + 1]) for j in range(i)) for i in range(M)) * mpf('1.001')
    rho = 2 * C * (c0 + e0); assert C * e1 < mpf(1) / 4
    phys = rho * sc * max(rows(T) for T in Ts)
    log('  existence: residual %.1e+-%.1e  solution operator %.1e  |xi*|<=%.1e  physical shift<=%.1e (allowed %.1e)' % (float(c0), e0, float(C), float(rho), float(phys), delta))
    assert phys < delta
    return float(rho)


def compose(f, g):
    """jets with zero constant term:  f o g"""
    N = len(g[0].c); ng = max(1.0, max(x.norm() for x in g)); mon = [const(1, N)] + [None] * (N - 1); pw = ng ** NMAX * SF
    for t in range(1, N):
        k = next(a for a in range(4) if EXPS[t][a]); e = list(EXPS[t]); e[k] -= 1; b = IDX[tuple(e)]
        mon[t] = mon[b] * g[k] if b else J(list(g[k].c), g[k].e)
    out = []
    for q in f:
        c = [0] * N; e = q.e * pw
        for t in range(1, N):
            a = q.c[t]
            if a:
                m = mon[t]; fa = fl(a); e += fa * m.e + N * ULP
                c = [x + a * y for x, y in zip(c, m.c)]
        out.append(J([(x + HALF) >> P for x in c], e * SF))
    return out


def degs(q):
    """l1 norms per degree (float upper bounds) of one polynomial"""
    out = [0] * (NMAX + 1)
    for a, d in zip(q.c, DEG):
        out[d] += abs(a)
    return [fl(x) * SF for x in out]


def compose_all(fs, log=print):
    """F_M o ... o F_1 for jets with errors, F_i = f_i + E_i, |E_i|<=e_i (f_i: the polynomials).
    P_i = F_i..F_1 (exact prefix), G_i = f_M o..o f_{i+1}.  Telescoping:
         P_M - f_M..f_1 = sum_i [ G_i(F_i(P_{i-1})) - G_i(f_i(P_{i-1})) ],
    |E_i(P_{i-1})| <= d_i = e_i max(1,|P_{i-1}|)^5,  |f_i(P_{i-1})| <= |P_i|+d_i,  |G(w+d)-G(w)| <= sum_k |G|_k k (|w|+|d|)^(k-1) |d|.
    |P_i| is bounded by the crude product of enclosures (first loop).  The polynomial compositions are done with 600 more bits, because
    their own rounding bound is multiplied by |f_i|^5 at every step."""
    p0, more = P, 600; precision(p0 + more); fs = [[J([a << more for a in q.c], q.e) for q in f] for f in fs]
    M = len(fs); poly = [[J(list(q.c), 0.0) for q in f] for f in fs]; e = [max(q.e for q in f) for f in fs]
    crude = poly_p = None; u = [1.0]
    for f, g in zip(fs, poly):
        crude = compose(f, crude) if crude else f; u.append(max(1.0, max(q.norm() for q in crude)))
        poly_p = compose(g, poly_p) if poly_p else g        # only rounding errors here
    tot = max(q.e for q in poly_p); G = None
    for i in range(M - 1, -1, -1):
        d = e[i] * u[i] ** NMAX * SF; w = u[i + 1] + 2 * d
        tot += d if G is None else max(sum(k * x * w ** (k - 1) for k, x in enumerate(degs(q)) if k) * d + 2 * q.e * w ** NMAX for q in G) * SF
        G = compose(G, poly[i]) if G else poly[i]
    precision(p0); tot = (tot + SIZE[NMAX] * ULP) * SF
    log('  composition: crude error %.1e, telescoped error %.1e' % (max(q.e for q in crude), tot))
    return [J([a >> more for a in q.c], tot) for q in poly_p]


def recompose(name, log=print):
    """repeat the composition from the saved local maps (results/pieces_<name>.pkl) and update results/jet_<name>.pkl"""
    HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
    d = pickle.load(open(os.path.join(RES, 'pieces_%s.pkl' % name), 'rb')); f = os.path.join(RES, 'jet_%s.pkl' % name); j = pickle.load(open(f, 'rb'))
    precision(d['P']); g = compose_all([[J(list(c), e) for c in cs] for cs, e in d['fs']], log); j['c'] = [q.c for q in g]; j['e'] = [q.e for q in g]
    pickle.dump(j, open(f, 'wb')); return j


def run(name, pool, K=48, D=42, prec=200, log=print):
    t0 = time.time(); d, X, Ts = load(name); M = len(X)
    dm = dict(eight=.69, moth1=.0795, moth2=.0497, butterfly3=.0083, bumblebee=.0119, h9=.0294, h10=.408, m97_80=.0792, m31_16=.0408)[name]
    se = math.ceil(math.log2(max(d['Tnorm']) / dm / .03)); sc = mpf(2) ** -se; Xdd = [list(x) for x in X]
    log(name, 'pieces', M, 'sc=2^-%d' % se)
    X = refine(pool, d, X, log=log)
    log('  centres moved by %.1e' % float(max(abs(a - b) for x, y in zip(X, Xdd) for a, b in zip(x, y))), 'time %.0f' % (time.time() - t0))
    delta = 1e-50
    R0 = shoot(pool, d, X, Ts, sc, 1, 84, 74, 0.0, 330)
    R = shoot(pool, d, X, Ts, sc, NMAX, K, D, delta, prec)
    log('  jets: steps %d  CPU %.0f s  max amplification %.1e  max local error %.1e  time %.0f' % (sum(r['steps'] for r in R), sum(r['time'] for r in R), max(r['amp'] for r in R), max(r['e'] for r in R), time.time() - t0))
    rho = existence(R0, R, d, X, Ts, sc, delta, log)
    precision(prec); HERE = os.path.dirname(os.path.abspath(__file__))
    fs = [[J([0] + list(c[1:]), r['e']) for c in r['c']] for r in R]
    pickle.dump(dict(P=prec, fs=[([q.c for q in f], f[0].e) for f in fs]), open(os.path.join(HERE, '..', 'results', 'pieces_%s.pkl' % name), 'wb'))
    g = compose_all(fs, log)
    T = sum(r['t'] for r in R)
    log('  composed: error %.1e  norms' % max(q.e for q in g), ' '.join('%.3e' % max(sum(abs(q.c[j]) for j in range(len(q.c)) if DEG[j] == k) * 2.0 ** -P for q in g) for k in range(NMAX + 1)), ' period', mp.nstr(T, 25), 'time %.0f' % (time.time() - t0))
    pickle.dump(dict(name=name, se=se, P=prec, c=[q.c for q in g], e=[q.e for q in g], X0=[mp.nstr(x, 70) for x in X[0]], shift=[mp.nstr(a - b, 20) for a, b in zip(X[0], Xdd[0])],
                     T0=d['T'][0], rho=rho, delta=delta, period=mp.nstr(T, 40), steps=sum(r['steps'] for r in R), cpu=sum(r['time'] for r in R)), open(os.path.join(HERE, '..', 'results', 'jet_%s.pkl' % name), 'wb'))


if __name__ == '__main__':
    import multiprocessing as mpc
    if sys.argv[1] == 'recompose':
        for nm in sys.argv[2:]: print(nm); recompose(nm)
        sys.exit()
    with mpc.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for nm in sys.argv[2:]:
            try:
                run(nm, pool, log=lambda *a: print(*a, flush=True))
            except AssertionError as ex:
                print(nm, 'FAILED', str(ex)[:300], flush=True)
