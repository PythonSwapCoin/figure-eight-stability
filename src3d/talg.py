"""Truncated polynomials in 7 variables with graded error bounds, for the figure-eight with nudges in any direction.

Variables: (e1,e2,e3) = scaled spin variables, (x1,x2,y1,y2) = scaled planar variables; total degree <= n.
The mirror symmetry (reflection in the plane of the orbit) changes the sign of e1,e2.  Every function that occurs is even or odd in
(e1,e2); monomials are stored with the even class first, then the odd class.  Position of  spin monomial L, planar monomial Z :
off[L]+Z, where the planar monomials are sorted by degree (so that truncation is a contiguous range).

The object TAlg offers the interface of rigor.RAlg (size, deg, n, products), so the class GP and the functions of rigor.py
(lincomb, dot, inverse, sqrt_pos, ...) work with it.  Coefficients of degree <= D0 are double-double, the others plain double.
Rounding: dd part  error <= (N+4)^2 u^2 sum|a||b| ,  plain part  error <= 2(N+8) u sum|a||b| , N = number of products per coefficient."""
import os, sys, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from numba import njit, prange, get_num_threads
from ddkernel import fma, two_sum, renorm
from rigor import U, UP, up, degnorm, conv_bounds


def monos(nv, n):
    out = [()]
    for _ in range(nv): out = [e + (a,) for e in out for a in range(n + 1 - sum(e))]
    out.sort(key=lambda e: (sum(e), e)); return np.array(out, dtype=np.int64)


def prodtable(E, n):
    base = n + 1; w = base ** np.arange(E.shape[1]); key = E @ w; look = np.full(base ** E.shape[1], -1, dtype=np.int32); look[key] = np.arange(len(E)); d = E.sum(axis=1)
    T = np.full((len(E), len(E)), -1, dtype=np.int32)
    for i in range(len(E)):
        j = np.nonzero(d <= n - d[i])[0]; T[i, j] = look[key[i] + key[j]]
    return T


class TAlg:
    def __init__(self, n, D0=4, odd=(1, 1, 0), nz=4):
        """odd: parity of the variables of the first group (default: spin e1,e2 odd, e3 even), nz: number of variables of the second group (all even)"""
        nl = self.nl = len(odd); self.n, self.nv, self.D0 = n, nl + nz, min(D0, n)
        self.Z = monos(nz, n); self.dz = self.Z.sum(axis=1); self.cz = np.array([(self.dz <= d).sum() for d in range(n + 1)], dtype=np.int64)
        L = monos(nl, n); p = (L @ np.array(odd)) % 2; o = np.argsort(p, kind='stable'); self.L = L[o]; self.pl = p[o]; self.dl = self.L.sum(axis=1)
        self.nL0 = int((self.pl == 0).sum())
        self.off = np.zeros(len(self.L) + 1, dtype=np.int64); self.off[1:] = np.cumsum(self.cz[n - self.dl]); self.size = int(self.off[-1]); self.N0 = int(self.off[self.nL0])
        self.mz = prodtable(self.Z, n); self.ml = prodtable(self.L, n); self.mu = self.mz.astype(np.uint32); self.ofc = self.off[:-1] - np.where(self.pl == 1, self.N0, 0); self.tot = np.where(self.ml >= 0, self.ofc[self.ml], 0); self.pos = np.r_[np.arange(self.N0), np.arange(self.size - self.N0)]
        self.exps = np.concatenate([np.c_[np.repeat(self.L[i][None], self.cz[n - self.dl[i]], 0), self.Z[:self.cz[n - self.dl[i]]]] for i in range(len(self.L))])
        self.deg = self.exps.sum(axis=1); self.degl = self.exps[:, :nl].sum(axis=1)
        mp = np.prod(self.exps + 1, axis=1); self.maxpairs = np.array([mp[self.deg == d].max() for d in range(n + 1)], dtype=float)
        self.low = np.nonzero(self.deg <= self.D0)[0]; self.lowof = np.full(self.size, -1, dtype=np.int64); self.lowof[self.low] = np.arange(len(self.low))
        # tasks: pairs of spin monomials with their cost
        self.pairs = [(i, j, int(self.ml[i, j]), math.comb(n - int(self.dl[i] + self.dl[j]) + 2 * nz, 2 * nz)) for i in range(len(self.L)) for j in range(len(self.L)) if self.dl[i] + self.dl[j] <= n]
        self.pairs.sort(key=lambda t: -t[3]); self.PA = np.array([t[:3] for t in self.pairs], dtype=np.int64); self.PC = np.array([t[3] for t in self.pairs], dtype=float)
        # low pairs (dd)
        lp = []; low = self.low; ix = {tuple(e): i for i, e in enumerate(self.exps[low].tolist())}
        for a, ea in enumerate(self.exps[low].tolist()):
            for b, eb in enumerate(self.exps[low].tolist()):
                if sum(ea) + sum(eb) <= self.D0: lp.append((low[a], low[b], low[ix[tuple(x + y for x, y in zip(ea, eb))]]))
        self.lowpairs = np.array(lp, dtype=np.int64)

    def index(self, e):
        l = [i for i in range(len(self.L)) if tuple(self.L[i]) == tuple(e[:self.nl])][0]; z = [i for i in range(len(self.Z)) if tuple(self.Z[i]) == tuple(e[self.nl:])][0]; return int(self.off[l]) + z

    def unit(self, v):
        return self.index([int(a == v) for a in range(self.nv)])

    def parity(self, h):
        """0 even, 1 odd, 2 both (for skipping empty classes)"""
        a = bool(np.any(h[:self.N0])); b = bool(np.any(h[self.N0:])); return 2 if a and b else (1 if b else 0)

    def products(self, H, L, NU, ER, terms, ntg):
        """terms: (va,ka,vb,kb,weight,target) as in rigor.RAlg.products"""
        t = np.array([x[:4] + (x[5],) for x in terms], dtype=np.int64).reshape(-1, 5); wt = np.array([x[4] for x in terms], dtype=float); ch = np.zeros((ntg, self.size)); cl = np.zeros((ntg, self.size))
        for x, w in zip(t, wt):
            a, b = H[x[0], x[1]], H[x[2], x[3]]
            mul_plain(ch[x[4]], a, b, w, self.PA, self.off, self.dl, self.dz, self.cz, self.mu, self.n, self.D0)
        for x, w in zip(t, wt): mul_low(ch[x[4]], cl[x[4]], H[x[0], x[1]], L[x[0], x[1]], H[x[2], x[3]], L[x[2], x[3]], w, self.lowpairs)
        for g in range(ntg): fixlow(ch[g], cl[g], self.low)
        S, E, c = conv_bounds(NU, ER, t[:, 0], t[:, 1], t[:, 2], t[:, 3], wt, t[:, 4], ntg, self.n)
        N = c[:, None] * self.maxpairs[None, :] + 32; d = np.arange(self.n + 1)[None, :]
        E[:, :-1] += np.where(d <= self.D0, (N + 4) ** 2 * U * U, 2 * (N + 8) * U) * S
        nu = np.array([degnorm(ch[g], cl[g], self.deg, self.n) for g in range(ntg)]); return ch, cl, up(nu), up(E)

    def mul(self, a, b):
        """plain float product (no bounds)"""
        c = np.zeros(self.size); mul_plain(c, a, b, 1., self.PA, self.off, self.dl, self.dz, self.cz, self.mu, self.n, -1); return c


@njit(cache=True, fastmath={'reassoc', 'contract'})
def _scatter(o, r, t, m):
    """o[r[i]] += t[i];  the entries of r (row of the product table, uint32) are distinct"""
    for i in range(m): o[r[i]] += t[i]


@njit(cache=True, fastmath={'reassoc', 'contract'})
def _axpys(o, r, x, b, m):
    for i in range(m): o[r[i]] += x * b[i]


@njit(cache=True, parallel=True)
def mul_plain(c, a, b, w, PA, off, dl, dz, cz, mu, n, D0):
    nt = get_num_threads(); C = np.zeros((nt, len(c))); nb = len(dl); za = np.zeros(nb, dtype=np.bool_); zb = np.zeros(nb, dtype=np.bool_)
    for i in range(nb):
        for r in range(off[i], off[i + 1]):
            if a[r] != 0.: za[i] = True
            if b[r] != 0.: zb[i] = True
    for t in prange(nt):
        for r in range(t, len(PA), nt):
            i = PA[r, 0]; j = PA[r, 1]
            if not (za[i] and zb[j]): continue
            bb = dl[i] + dl[j]; m = n - bb; oa = off[i]; ob = off[j]; ot = off[PA[r, 2]]; o = C[t, ot:ot + cz[n - dl[PA[r, 2]]]]
            for z1 in range(cz[m]):
                x = a[oa + z1] * w
                if x == 0.: continue
                d1 = dz[z1]; lo = D0 - bb - d1; l0 = cz[lo] if lo >= 0 else 0; hi = cz[m - d1]
                if hi > l0: _axpys(o, mu[z1, l0:hi], x, b[ob + l0:ob + hi], hi - l0)
    N = len(c)
    for q in prange(nt):
        for t in range(nt):
            for k in range(q * N // nt, (q + 1) * N // nt): c[k] += C[t, k]


@njit(cache=True)
def mul_low(ch, cl, ah, al, bh, bl, w, P):
    for r in range(len(P)):
        p, q, t = P[r, 0], P[r, 1], P[r, 2]; x = ah[p] * w; y = bh[q]
        if x == 0. or y == 0.: continue
        pr = x * y; e = fma(x, y, -pr) + (x * bl[q] + al[p] * w * y); s, d = two_sum(ch[t], pr); ch[t] = s; cl[t] += d + e


@njit(cache=True)
def fixlow(ch, cl, low):
    for r in range(len(low)):
        i = low[r]; s = ch[i] + cl[i]; cl[i] = cl[i] - (s - ch[i]) if abs(ch[i]) >= abs(cl[i]) else ch[i] - (s - cl[i]); ch[i] = s


# ------------------------------------------------ time convolutions
def assign(cost, nt):
    """greedy distribution of tasks (sorted by decreasing cost) to threads"""
    load = np.zeros(nt); out = np.zeros(len(cost), dtype=np.int64)
    for i in np.argsort(-cost, kind='stable'): t = int(np.argmin(load)); out[i] = t; load[t] += cost[i]
    return out


class Plan:
    """one pass of time convolutions  target_g(k) = sum_specs w * sum_j  c_j a_j b_{k-j};  spec = (ia, pa, ib, pb, target, w, sym):
    ia, ib = rows of the series array, pa, pb = their parity classes;  sym: a and b are the same series.
    Tasks: blocks of pairs  (spin degree da, planar degree d1) x (spin degree db, planar degrees allowed by the truncation), so that the
    sum over the time index is a matrix product.  Pairs of total degree <= D0 are left out (they are done in double-double by tlow)."""

    def __init__(self, alg, specs, NR=64, NC=1536, chunks=120):
        T = []; W = []; C = []; n = alg.n; cz = alg.cz; cls = {}
        for p in (0, 1):
            for d in range(n + 1): ix = np.nonzero((alg.pl == p) & (alg.dl == d))[0]; cls[p, d] = (int(ix[0]), int(ix[-1]) + 1) if len(ix) else (0, 0)
        for ia, pa, ib, pb, g, w, sym in specs:
            for da in range(n + 1):
                i0, i1 = cls[pa, da]
                for db in range(da if sym else 0, n + 1 - da):
                    j0, j1 = cls[pb, db]
                    if i1 == i0 or j1 == j0: continue
                    for d1 in range(n + 1 - da - db):
                        z0 = int(cz[d1 - 1]) if d1 else 0; z1 = int(cz[d1]); lo = alg.D0 - da - db - d1; za = int(cz[lo]) if lo >= 0 else 0; zb = int(cz[n - da - db - d1]); lz = zb - za
                        if lz <= 0: continue
                        st = max(1, NC // lz); sr = max(1, NR // (i1 - i0))
                        for r in range(z0, z1, sr):
                            for ja in range(j0, j1, st):
                                for a in range(za, zb, NC):
                                    e = min(r + sr, z1); jb = min(ja + st, j1); b = min(a + NC, zb); T.append((ia, ib, g, i0, i1, r, e, ja, jb, a, b)); W.append(2 * w if sym and da != db else w); C.append(((e - r) * (i1 - i0) + 2.) * (jb - ja) * (b - a + 4) + 600.)
        if not T: T = [(0,) * 11]; W = [0.]; C = [1.]                                       # everything is done by tlow
        C = np.array(C); o = np.argsort(-C, kind='stable'); self.T = np.array(T, dtype=np.int64)[o]; self.w = np.array(W, dtype=float)[o]; c = np.cumsum(C[o]); self.cut = np.unique(np.searchsorted(c, c[-1] * np.arange(chunks + 1) / chunks)); self.cut[-1] = len(T); self.cut[0] = 0
        self.ntg = 1 + max(s[4] for s in specs); self.specs = specs; self.pt = np.array([(s[1] + s[3]) % 2 for s in sorted({x[4]: x for x in specs}.values(), key=lambda x: x[4])]); self.low = []
        for ia, pa, ib, pb, g, w, sym in specs:
            P = alg.lowpairs; q = P[(P[:, 0] >= alg.N0) == bool(pa)]; q = q[(q[:, 1] >= alg.N0) == bool(pb)]; self.low.append(q)


@njit(cache=True, nogil=True, fastmath={'contract'})
def _tasks(F, T, w, ofc, tot, mu, k, j0, half, C, A_, B_, M_):
    kk = k + 1 - j0
    for x in range(len(T)):
        ia, ib, g, i0, i1, r0, r1, ja, jb, za, zb = T[x]; nz = r1 - r0; ni = i1 - i0; nr = nz * ni; lz = zb - za; nc = (jb - ja) * lz
        if nr * nc == 0: continue
        A = A_[:nr * kk].reshape(nr, kk); B = B_[:kk * nc].reshape(kk, nc); M = M_[:nr * nc].reshape(nr, nc)
        for q in range(kk):
            f = w[x] * (k + .5 * (j0 + q)) if half else w[x]; a = F[ia, j0 + q]; b = F[ib, k - j0 - q]; bq = B[q]
            for i in range(ni):
                s = a[ofc[i0 + i] + r0:ofc[i0 + i] + r1]; r = i * nz
                for z in range(nz): A[r + z, q] = s[z] * f
            for j in range(ja, jb):
                s = b[ofc[j] + za:ofc[j] + zb]; d = bq[(j - ja) * lz:(j - ja + 1) * lz]
                for y in range(lz): d[y] = s[y]
        np.dot(A, B, M); o = C[g]
        for i in range(ni):
            for z in range(nz):
                tab = mu[r0 + z, za:zb]; m = M[i * nz + z]
                for j in range(ja, jb):
                    oo = o[tot[i0 + i, j]:]; mm = m[(j - ja) * lz:(j - ja + 1) * lz]
                    for y in range(lz): oo[tab[y]] += mm[y]


@njit(cache=True, parallel=True)
def _reduce(C, ntg, size):
    nt = len(C); out = np.zeros((ntg, size)); P = 4
    for q in prange(ntg * P):
        g = q // P; a = (q % P) * size // P; b = (q % P + 1) * size // P
        for t in range(nt):
            for i in range(a, b): out[g, i] += C[t, g, i]
    return out


class Work:
    """threads that take the chunks of a pass one after the other (the cores of the machine have different speeds)"""

    def __init__(self, nt, K, ntg, size, NR=64, NC=1536):
        from concurrent.futures import ThreadPoolExecutor
        self.nt = nt; self.ex = ThreadPoolExecutor(nt); NR += 80; NC += 64; self.buf = [(np.zeros(NR * (K + 2)), np.zeros(NC * (K + 2)), np.zeros(NR * NC)) for _ in range(nt)]; self.C = np.zeros((nt, ntg, size))

    def run(self, F, P, alg, k, j0, half):
        it = iter(range(len(P.cut) - 1)); lock = __import__('threading').Lock()

        def job(t):
            C = self.C[t]; C[:P.ntg] = 0.
            while True:
                with lock: c = next(it, None)
                if c is None: return
                a, b = P.cut[c], P.cut[c + 1]; _tasks(F, P.T[a:b], P.w[a:b], alg.ofc, alg.tot, alg.mu, k, j0, half, C, *self.buf[t])
        list(self.ex.map(job, range(self.nt))); return _reduce(self.C, P.ntg, self.C.shape[2])


@njit(cache=True)
def tlow(oh, ol, ah, al, bh, bl, P, pos, lowof, k, j0, half, w):
    """dd part of one time convolution (degrees <= D0);  ah[time, position], al[time, low index];  pos: position of a monomial in the series array"""
    for r in range(len(P)):
        p, q, t = P[r, 0], P[r, 1], P[r, 2]; pi = pos[p]; qi = pos[q]; ti = pos[t]; pl = lowof[p]; ql = lowof[q]; s = 0.; c = 0.
        for j in range(j0, k + 1):
            f = (k + .5 * j) if half else 1.; x = ah[j, pi] * f; xe = fma(ah[j, pi], f, -x) + al[j, pl] * f; y = bh[k - j, qi]; pr = x * y; e = fma(x, y, -pr) + (x * bl[k - j, ql] + xe * y); s2, d = two_sum(s, pr); s = s2; c += d + e
        z = w * s; e = fma(w, s, -z) + w * c; s2, d = two_sum(oh[ti], z); oh[ti] = s2; ol[lowof[t]] += d + e
