"""Approximate integrals of the 7-variable map (spin e1,e2,e3; planar x1,x2,y1,y2) and rigorous bounds of their change per step.
J^(1)=|z1|^2+..., J^(2)=|z2|^2+... are found level by level in floating point; the bound of |J o G - J| for the explicit polynomial J
uses the enclosure of G and is rigorous.  Composition: depth-first walk through the monomials, row(m*u_v) = row(m) * G_v."""
import os, sys, time, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np, scipy.sparse as sps
from numba import njit, prange, get_num_threads
from talg import *
from apint import basis_matrix
AL = (-0.21634875483412502, 0.33473712078468856)


class Basis:
    """real monomials in x,y  <->  monomials in z=x+iy, w=x-iy (positions: x_j -> z_j, y_j -> w_j)"""

    def __init__(self, alg, light=False):
        self.alg = alg; n = alg.n; Z = alg.Z; ix = {tuple(e): i for i, e in enumerate(Z.tolist())}; r = []; c = []; v = []; r2 = []; c2 = []; v2 = []; M = {}; Mi = {}
        for m in range(n + 1):
            re, im = basis_matrix(m); M[m] = (re.astype(float) + 1j * im.astype(float)) * 2.0 ** -m; Mi[m] = np.linalg.inv(M[m]) if m < 40 else None
        for m1 in range(n + 1):
            for m2 in range(n + 1 - m1):
                T = np.array([[ix[(a, b, m1 - a, m2 - b)] for b in range(m2 + 1)] for a in range(m1 + 1)]).ravel(); K = np.kron(M[m1], M[m2]); Ki = np.kron(Mi[m1], Mi[m2]); p, q = np.nonzero(np.abs(K) > 0); r += [T[p]]; c += [T[q]]; v += [K[p, q]]; p, q = np.nonzero(np.abs(Ki) > 1e-14); r2 += [T[p]]; c2 += [T[q]]; v2 += [Ki[p, q]]
        s = (len(Z), len(Z)); self.S = sps.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=s); self.Si = sps.csr_matrix((np.concatenate(v2), (np.concatenate(r2), np.concatenate(c2))), shape=s)
        self.mask = np.zeros((len(alg.L), len(Z)), bool)
        for i in range(len(alg.L)): self.mask[i, :alg.cz[n - alg.dl[i]]] = True
        self.deg = alg.dl[:, None] + alg.dz[None, :]
        if light: return
        a = 2 * np.pi * ((Z[:, 0] - Z[:, 2]) * AL[0] + (Z[:, 1] - Z[:, 3]) * AL[1]); self.lam = np.where((alg.L[:, 1] + alg.L[:, 2]) % 2, -1., 1.)[:, None] * np.exp(1j * a)[None, :]; self.res = ((Z[:, 0] == Z[:, 2]) & (Z[:, 1] == Z[:, 3]))[None, :] & ((alg.L[:, 1] + alg.L[:, 2]) % 2 == 0)[:, None] & self.mask

    def dense(self, h): D = np.zeros(self.mask.shape, h.dtype); D[self.mask] = h; return D

    def flat(self, D): return D[self.mask]

    def r2c(self, h): return (self.S.T @ self.dense(h).T).T

    def c2r(self, D): return self.flat((self.Si.T @ D.T).T)


@njit(cache=True)
def rowmul(o, a, pa, amin, bmin, g, pb, gb, off, N0, nL0, dl, dz, cz, mz, ml, n):
    """o = a * g for rows stored by parity class; a starts at degree amin and spin degree bmin; g starts at degree 1"""
    l0 = nL0 if pa else 0; l1 = len(dl) if pa else nL0; q0 = nL0 if pb else 0; q1 = len(dl) if pb else nL0; sa = N0 if pa else 0; sb = N0 if pb else 0; st = N0 if pa != pb else 0; o[:] = 0.
    for i in range(l0, l1):
        b1 = dl[i]
        if b1 < bmin: continue
        oa = off[i] - sa; z0 = cz[amin - b1 - 1] if amin - b1 > 0 else 0
        for j in range(q0, q1):
            b2 = dl[j]; m = n - b1 - b2
            if m < 0 or not gb[j]: continue
            ob = off[j] - sb; ot = off[ml[i, j]] - st; s0 = 1 if b2 == 0 else 0
            for z1 in range(z0, cz[m]):
                x = a[oa + z1]
                if x == 0.: continue
                for z2 in range(s0, cz[m - dz[z1]]): o[ot + mz[z1, z2]] += x * g[ob + z2]


@njit(cache=True, parallel=True)
def dfs(J, G, gp, gb, roots, order, kmin, kmax, off, N0, nL0, dl, dz, cz, mz, ml, n, size, ul, uz):
    """sum over monomials m with kmin<=|m|<=kmax of J[q,m]*(m o G) for all q; J even; returns the even class.  G[v]: rows by class"""
    nt = get_num_threads(); nJ = len(J); A = np.zeros((nt, nJ, N0)); N1 = max(N0, size - N0); s = roots.shape[1]; nr = len(order); nxt = np.zeros(nt, dtype=np.int64)
    for t in prange(nt):
        rows = np.zeros((kmax + 1, N1)); var = np.zeros(kmax + 1, dtype=np.int64); il = np.zeros(kmax + 1, dtype=np.int64); iz = np.zeros(kmax + 1, dtype=np.int64); par = np.zeros(kmax + 1, dtype=np.int64); bm = np.zeros(kmax + 1, dtype=np.int64); acc = A[t]
        for r in range(t, nr, nt):
            rt = roots[order[r]]
            for d in range(1, s + 1):                                                    # product along the path to the root
                v = rt[d - 1]; var[d] = v
                if d == 1:
                    il[1] = ul[v]; iz[1] = uz[v]; par[1] = gp[v]; bm[1] = 1 if v < 3 else 0; rows[1, :] = 0.; m = N0 if gp[v] == 0 else size - N0; rows[1, :m] = G[v, :m]
                else:
                    il[d] = ml[il[d - 1], ul[v]]; iz[d] = mz[iz[d - 1], uz[v]]; par[d] = (par[d - 1] + gp[v]) % 2; bm[d] = bm[d - 1] + (1 if v < 3 else 0); rowmul(rows[d], rows[d - 1], par[d - 1], d - 1, bm[d - 1], G[v], gp[v], gb[v], off, N0, nL0, dl, dz, cz, mz, ml, n)
            d = s; new = True
            while True:
                if new and d >= kmin and par[d] == 0:
                    p = off[il[d]] + iz[d]
                    for q in range(nJ):
                        c = J[q, p]
                        if c != 0.:
                            w = rows[d]
                            for i in range(N0): acc[q, i] += c * w[i]
                # next node: child with the same last variable, otherwise increase the last variable
                if new and d < kmax and not (var[d] >= 2 and par[d] == 1): d += 1; v = var[d - 1]
                else:
                    while d > s and var[d] == 6: d -= 1
                    if d == s: break
                    v = var[d] + 1
                var[d] = v; il[d] = ml[il[d - 1], ul[v]]; iz[d] = mz[iz[d - 1], uz[v]]; par[d] = (par[d - 1] + gp[v]) % 2; bm[d] = bm[d - 1] + (1 if v < 3 else 0); new = True
                if v >= 2 and par[d] == 1: continue                                      # odd in (e1,e2) for ever: no contribution
                rowmul(rows[d], rows[d - 1], par[d - 1], d - 1, bm[d - 1], G[v], gp[v], gb[v], off, N0, nL0, dl, dz, cz, mz, ml, n)
    out = np.zeros((nJ, N0))
    for q in range(nJ):
        for t in range(nt): out[q] += A[t, q]
    return out


class Comp:
    def __init__(self, alg, G):
        self.alg = alg; N1 = max(alg.N0, alg.size - alg.N0); self.G = np.zeros((7, N1)); self.gp = np.array([1, 1, 0, 0, 0, 0, 0]); self.gb = np.zeros((7, len(alg.L)), bool)
        for v in range(7):
            s = slice(alg.N0, alg.size) if self.gp[v] else slice(0, alg.N0); self.G[v, :s.stop - s.start] = G[v][s]
            for i in range(len(alg.L)): self.gb[v, i] = np.any(G[v][alg.off[i]:alg.off[i + 1]])
        u = np.eye(7, dtype=int); Li = {tuple(e): i for i, e in enumerate(alg.L.tolist())}; Zi = {tuple(e): i for i, e in enumerate(alg.Z.tolist())}; self.ul = np.array([Li[tuple(u[v][:3])] for v in range(7)]); self.uz = np.array([Zi[tuple(u[v][3:])] for v in range(7)])

    def __call__(self, J, kmin, kmax, s=None):
        a = self.alg; J = np.atleast_2d(J); s = s or (2 if kmin <= 2 else min(3, kmin)); s = min(s, kmin); R = np.array([r for r in itertools.combinations_with_replacement(range(7), s) if not (sum(1 for v in r if v < 2) % 2 and r[-1] >= 2)]); m = kmax - s
        cost = np.array([math.comb(m + 7 - r[-1], m) for r in R], float); o = np.argsort(-cost)
        return dfs(J, self.G, self.gp, self.gb, R, o, kmin, kmax, a.off, a.N0, a.nL0, a.dl, a.dz, a.cz, a.mz, a.ml, a.n, a.size, self.ul, self.uz)


@njit(cache=True)
def first_order(C, E, Lm, G2, Q, ix, base, target_res, out):
    """degree k+1 part of f o G for f = sum C[r,m] u^m (complex basis, exponents E[m]):  sum_v (d_v f)(Lam u) G2_v(u);  resonant targets only"""
    for m in range(len(E)):
        for v in range(7):
            if E[m, v] == 0: continue
            lam = 1. + 0j
            for i in range(7):
                for _ in range(E[m, i] - (1 if i == v else 0)): lam *= Lm[i]
            for q in range(len(Q)):
                g = G2[v, q]
                if g == 0: continue
                key = 0; b = 1
                for i in range(7): key += (E[m, i] - (1 if i == v else 0) + Q[q, i]) * b; b *= base
                if key in ix:
                    t = ix[key]
                    c = E[m, v] * lam * g
                    for r in range(C.shape[0]): out[r, t] += C[r, m] * c


def integrals(alg, G, kmax, rho=(.36, .36), log=print, greedy=True):
    """J (2 real even polynomials up to degree kmax, float) and ac[k] = J_{<=k} o G for all k (even class).
    The resonant part at order k satisfies the solvability condition of order k+1; the remaining freedom (products of formal integrals)
    is used to make the terms of order k+1 as small as possible at the radii rho (planar, spin) in scaled units"""
    from numba.typed import Dict; from numba import types
    bs = Basis(alg); cp = Comp(alg, G); n = alg.n; t0 = time.time(); J = np.zeros((2, alg.size)); acc = np.zeros((2, alg.N0)); ac = {}
    for j in range(2):
        for v in (3 + j, 5 + j): e = [0] * 7; e[v] = 2; J[j, alg.index(e)] = 1.
    # complex form of the degree 2 part of the map, variables ordered (e1,e2,e3,z1,z2,w1,w2)
    ex = np.concatenate([np.repeat(alg.L, len(alg.Z), 0), np.tile(alg.Z, (len(alg.L), 1))], axis=1).reshape(len(alg.L), len(alg.Z), 7); D = [bs.r2c(g) for g in G]; Gc = [D[0], D[1], D[2], D[3] + 1j * D[5], D[4] + 1j * D[6], D[3] - 1j * D[5], D[4] - 1j * D[6]]
    s2 = (bs.deg == 2) & bs.mask; Q = ex[s2]; G2 = np.array([g[s2] for g in Gc]); keep = np.abs(G2).max(axis=0) > 0; Q, G2 = Q[keep], np.ascontiguousarray(G2[:, keep]); Lm = np.array([1, -1, -1] + [np.exp(2j * np.pi * a) for a in (AL[0], AL[1], -AL[0], -AL[1])], complex); base = n + 2; pw = base ** np.arange(7)
    ev = ((alg.L[:, 0] + alg.L[:, 1]) % 2 == 0)[:, None] & bs.mask; wt = Norm_weights(bs); info = {}
    acc += cp(J, 2, 2); ac[2] = acc.copy()
    for k in range(3, kmax + 1):
        sk = (bs.deg == k) & ev; E = ex[sk]; res = bs.res[sk]; lam = bs.lam[sk]; C = []
        for q in range(2):
            h = np.zeros(alg.size); h[:alg.N0] = acc[q]; a = bs.r2c(h)[sk]; C.append(np.where(res, 0, -a / np.where(res, 1, lam - 1))); obs = np.abs(a[res]).max() if res.any() else 0.
        C = np.array(C); msg = ''
        if k + 1 <= n:                                                                    # resonant part
            s1 = (bs.deg == k + 1) & ev; E1 = ex[s1]; r1 = bs.res[s1]; rk = np.nonzero(res)[0]
            if len(rk) and (r1.any() or greedy):
                ix = Dict.empty(types.int64, types.int64)
                for i, key in enumerate((E1 @ pw).tolist()): ix[key] = i
                ob = np.zeros((2, len(E1)), complex); first_order(C, E, Lm, G2, Q, ix, base, 0, ob)
                for q in range(2): h = np.zeros(alg.size); h[:alg.N0] = acc[q]; ob[q] += bs.r2c(h)[s1]
                A = np.zeros((len(rk), len(E1)), complex); first_order(np.eye(len(rk), dtype=complex), E[rk], Lm, G2, Q, ix, base, 0, A); A = A.T; Y = np.zeros((len(rk), 2)); Nl = np.eye(len(rk))
                if r1.any():
                    M = np.r_[A[r1].real, A[r1].imag]; U_, S_, Vt = np.linalg.svd(M, full_matrices=False) if M.shape[0] >= M.shape[1] else np.linalg.svd(M, full_matrices=True); S_ = np.r_[S_, np.zeros(Vt.shape[0] - len(S_))] if len(S_) < Vt.shape[0] else S_; rank = int((S_ > 1e-9 * S_[0]).sum()); rhs = -np.r_[ob[:, r1].T.real, ob[:, r1].T.imag]; Y = Vt[:rank].T @ ((U_[:, :rank].T @ rhs) / S_[:rank, None]); Nl = Vt[rank:].T; gap = (S_[rank - 1] / S_[0], (S_[rank] / S_[0]) if rank < len(S_) else 0)
                if greedy and Nl.shape[1]:
                    w1 = wt[s1] * rho[0] ** (E1[:, 3:].sum(axis=1)) * rho[1] ** (E1[:, :3].sum(axis=1)); lam1 = bs.lam[s1]; f = np.where(r1, 0, w1 / np.abs(np.where(r1, 1, lam1 - 1))); w0 = wt[sk][rk] * rho[0] ** (E[rk, 3:].sum(axis=1)) * rho[1] ** (E[rk, :3].sum(axis=1)); B = f[:, None] * (A @ Nl); b = -f[:, None] * (ob.T + A @ Y); B = np.r_[B.real, B.imag, w0[:, None] * Nl]; b = np.r_[b.real, b.imag, -w0[:, None] * Y]; cs = np.linalg.norm(B, axis=0); cs[cs == 0] = 1; T_ = np.linalg.lstsq(B / cs, b, rcond=1e-10)[0] / cs[:, None]; msg = 'size of next order %.1e %.1e -> ' % tuple(np.linalg.norm(b, axis=0)) + '%.1e %.1e' % tuple(np.linalg.norm(b - B @ T_, axis=0)); Y = Y + Nl @ T_
                C[:, rk] += Y.T
                if r1.any(): msg += '  condition %.1e -> %.1e  free %d of %d (gap %.0e %.0e)' % (np.abs(ob[:, r1]).max(), np.abs((ob.T + A @ Y)[r1]).max(), Nl.shape[1], len(rk), *gap)
        for q in range(2):
            D_ = np.zeros(bs.mask.shape, complex); D_[sk] = C[q]; h = bs.c2r(D_); J[q] += np.where(alg.deg == k, h.real, 0) * (np.arange(alg.size) < alg.N0)
        acc = acc + cp(np.where(alg.deg == k, J, 0), k, k); ac[k] = acc.copy(); log('k=%2d obstruction %.1e  |J_k| %.2e %.2e  %s  [%.0f s]' % (k, obs, np.abs(C[0]).sum(), np.abs(C[1]).sum(), msg, time.time() - t0))
    return J, ac, bs, cp


def Norm_weights(bs):
    """sup of |monomial| on the unit balls (ball |z|<=1 times ball |e|<=1), as a table (spin, planar)"""
    a = bs.alg; Z, L = a.Z, a.L; lg = lambda m, d: np.where(m > 0, m / 2 * np.log(np.maximum(m, 1) / np.maximum(d, 1)), 0.); m1 = Z[:, 0] + Z[:, 2]; m2 = Z[:, 1] + Z[:, 3]
    return np.exp(sum(lg(L[:, i], a.dl) for i in range(3)))[:, None] * np.exp(lg(m1, a.dz) + lg(m2, a.dz))[None, :]


class Norms:
    """sup bounds on {|z|<=R or |z1|<=R1,|z2|<=R2} x {|e|<=s} for polynomials, by bidegree"""

    def __init__(self, bs):
        self.bs = bs; a = bs.alg; Z, L = a.Z, a.L; lg = lambda m, d: np.where(m > 0, m / 2 * np.log(np.maximum(m, 1) / np.maximum(d, 1)), 0.); m1 = Z[:, 0] + Z[:, 2]; m2 = Z[:, 1] + Z[:, 3]; self.m1, self.m2 = m1, m2; self.wz = np.exp(lg(m1, a.dz) + lg(m2, a.dz)); self.wl = np.exp(sum(lg(L[:, i], a.dl) for i in range(3)))
        lf = np.array([math.lgamma(i + 1) for i in range(a.n + 1)]); self.bz = np.exp(lf[Z].sum(axis=1) - lf[a.dz]); self.bl = np.exp(lf[L].sum(axis=1) - lf[a.dl]); self.bz2 = np.exp(lf[Z].sum(axis=1) - lf[m1] - lf[m2])

    def tables(self, h):
        """tab[dz,dl] for the ball (minimum of the two bounds) and tab2[m1,m2,dl] for the product of discs"""
        bs = self.bs; a = bs.alg; n = a.n; f = np.zeros(a.size); f[:len(h)] = h; D = bs.dense(f); C = np.abs(bs.r2c(f)); A = np.zeros((n + 1, n + 1)); B = np.zeros((n + 1, n + 1)); T = np.zeros((n + 1, n + 1, n + 1)); T2 = np.zeros((n + 1, n + 1, n + 1))
        X = C * self.wz[None] * self.wl[:, None]; Y = D ** 2 * self.bz[None] * self.bl[:, None]; dl = np.repeat(a.dl[:, None], len(a.Z), 1); dz = np.repeat(a.dz[None], len(a.L), 0); np.add.at(A, (dz, dl), X); np.add.at(B, (dz, dl), Y)
        M1 = np.repeat(self.m1[None], len(a.L), 0); M2 = np.repeat(self.m2[None], len(a.L), 0); np.add.at(T, (M1, M2, dl), C * self.wl[:, None]); np.add.at(T2, (M1, M2, dl), D ** 2 * self.bz2[None] * self.bl[:, None])
        return np.minimum(A, np.sqrt(B)), np.minimum(T, np.sqrt(T2)), A, np.sqrt(B)
