"""Numerical test of the certified normal form (section 6 of the paper), including the bounds phi_d of the remainder and beta of the coordinate change.

record:  repeats the normalisation of src/certify.py and stores the generating functions chi_3..chi_n0 and the map (results/chi_<name>.pkl);
         stops if the result is not identical to the stored results/nf_<name>_<n0>.pkl
test:    at random points z of the polydisc computes  Psi^-1(G(Psi(z)))  with separate code: every flow of chi_d is integrated by a 16-stage
         Gauss method in fixed-point arithmetic with 170 fractional bits, G is the polynomial map (tested against direct integration in points.py).
         Then compares with  R_alpha T_N (z + phi(z)),  |phi_j(z)| <= r_f sum phi_d (|z|/r_f)^d   and  |Psi(z)-z| <= beta(|z|)|z| .

    python nf_points.py record name n n0 threads
    python nf_points.py test name processes points
The polynomials in use are midpoints of enclosures, so the error bound of the map itself (last column but one) has to be allowed for as well."""
import sys, os, pickle, random, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from mpmath import mp, mpf, mpc
mp.prec = 200; B = 170; ONE = 1 << B


def themap(name, n, n0):
    import certify as C
    if name == 'G': p, T, sc = C.loadG(n); jet = None
    else:
        p, T, sc = C.load(name, n); f = os.path.join(RES, 'jet_%s.pkl' % name); jet = pickle.load(open(f, 'rb')) if os.path.exists(f) else None
    q = lambda *a: None; g, al, dal, sc, info = C.canonical(p, T, sc, jet, log=q)
    alg = C.CAlg(n0); return C, alg, C.embed(alg, C.from_real(C.CAlg(n), g)), al, dal, sc


def record(name, n, n0, threads):
    import numba; numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS)); q = lambda *a: None
    C, alg, G, al, dal, sc = themap(name, n, n0); rec = []; Gc = [x.c.copy() for x in G]; ex = alg.exps.copy(); er = np.maximum(G[0].er, G[1].er)
    r = C.normalize(alg, G, al, dal, n0, log=q, rec=rec); old = pickle.load(open(os.path.join(RES, 'nf_%s_%d.pkl' % (name, n0)), 'rb'))[0]
    same = r['rho'] == old['rho'] and np.array_equal(r['phi'], old['phi']) and np.array_equal(r['Nc'], old['Nc']) and np.array_equal(r['Nr'], old['Nr'])
    print(name, 'same result as the stored normal form:', same); assert same
    pickle.dump(dict(name=name, n0=n0, sc=sc, al=[mp.nstr(a, 45) for a in al], G=Gc, er=er, exps=ex, chi=rec), open(os.path.join(RES, 'chi_%s.pkl' % name), 'wb'))


def adderr(name, n, n0):
    """adds the error bounds of the map to a file written before they were stored"""
    f = os.path.join(RES, 'chi_%s.pkl' % name); d = pickle.load(open(f, 'rb')); G = themap(name, n, n0)[2]; assert all(np.array_equal(a, x.c) for a, x in zip(d['G'], G))
    d['er'] = np.maximum(G[0].er, G[1].er); pickle.dump(d, open(f, 'wb'))


# ---- fixed-point complex numbers: pairs of python integers (numpy object arrays) ------------------------------------
fx = lambda x: int(mp.nint(mpf(x) * ONE))
def cm(a, b): return ((a[0] * b[0] - a[1] * b[1]) >> B, (a[0] * b[1] + a[1] * b[0]) >> B)
two = lambda h, l: fx(mpf(float(h)) + mpf(float(l)))


class Poly:
    """sum c z1^a1 z2^a2 w1^b1 w2^b2 with w = conj z"""

    def __init__(self, exps, re, im):
        self.key1 = sorted({(int(e[0]), int(e[2])) for e in exps}); ix = {k: i for i, k in enumerate(self.key1)}
        self.key2 = sorted({(int(e[1]), int(e[3])) for e in exps}); iy = {k: i for i, k in enumerate(self.key2)}
        self.R = np.zeros((len(ix), len(iy)), dtype=object); self.I = np.zeros((len(ix), len(iy)), dtype=object)
        for e, a, b in zip(exps, re, im):
            i, j = ix[int(e[0]), int(e[2])], iy[int(e[1]), int(e[3])]; self.R[i, j] += a; self.I[i, j] += b
        self.top = max(max(k) for k in self.key1 + self.key2)

    def __call__(self, z):
        U = []
        for (x, y), keys in ((z[0], self.key1), (z[1], self.key2)):
            p = [(ONE, 0)]
            for _ in range(self.top): p.append(cm(p[-1], (x, y)))
            v = [cm(p[a], (p[b][0], -p[b][1])) for a, b in keys]; U.append((np.array([q[0] for q in v], dtype=object), np.array([q[1] for q in v], dtype=object)))
        (a, b), (c, d) = U; r = (self.R.dot(c) - self.I.dot(d)) >> B; s = (self.R.dot(d) + self.I.dot(c)) >> B
        return (int(a.dot(r) - b.dot(s)) >> B, int(a.dot(s) + b.dot(r)) >> B)


def gauss(s):
    x = [mp.mpf(1) / 2 + r / 2 for r in sorted(mp.polyroots([c for c in mp.taylor(lambda t: mp.legendre(s, t), 0, s)][::-1], maxsteps=500, extraprec=400), key=lambda r: mp.re(r))]
    x = [mp.re(t) for t in x]; A = []
    for i in range(s):                                       # a_ij = integral of the Lagrange polynomials: solve with monomials
        A.append([c for c in [x[i] ** (k + 1) / (k + 1) for k in range(s)]])
    V = mp.matrix(s, s)
    for k in range(s):
        for j in range(s): V[k, j] = x[j] ** k
    Vi = V ** -1; f = lambda row: [sum(Vi[j, k] * row[k] for k in range(s)) for j in range(s)]
    return np.array([[fx(v) for v in f(r)] for r in A], dtype=object), np.array([fx(v) for v in f([mpf(1) / (k + 1) for k in range(s)])], dtype=object)


class Flow:
    def __init__(self, exps, c, d):
        """zdot_j = -2i d chi/d w_j"""
        self.f = []
        for j in (0, 1):
            e2, re, im = [], [], []
            for e, h0, l0, h1, l1 in zip(exps.tolist(), *c):
                b = e[2 + j]
                if b == 0 or (h0 == 0 and h1 == 0): continue
                x, y = two(h0, l0), two(h1, l1); e = list(e); e[2 + j] -= 1; e2.append(e); re.append(2 * b * y); im.append(-2 * b * x)
            self.f.append(Poly(e2, re, im))

    def run(self, z, sg, A, w):
        s = len(w); z0 = np.array([z[0][0], z[0][1], z[1][0], z[1][1]], dtype=object); Z = np.array([z0] * s, dtype=object); last = None
        for it in range(200):
            F = np.array([[v for q in (f(((Z[i][0], Z[i][1]), (Z[i][2], Z[i][3]))) for f in self.f) for v in q] for i in range(s)], dtype=object) * sg
            Y = z0 + (A.dot(F) >> B); m = max(abs(int(v)) for v in (Y - Z).ravel()); Z = Y
            if m < 64 or (last is not None and m >= last and m < 1 << 20): break
            last = m
        else: raise RuntimeError('no convergence')
        o = z0 + (w.dot(F) >> B); return ((int(o[0]), int(o[1])), (int(o[2]), int(o[3])))


def scale(z, q): f = fx(q); return tuple(((a * f) >> B, (b * f) >> B) for a, b in z)
tomp = lambda z: [mpc(mpf(a) / ONE, mpf(b) / ONE) for a, b in z]


def job(a):
    name, seed, q = a; t0 = time.time(); d = pickle.load(open(os.path.join(RES, 'chi_%s.pkl' % name), 'rb')); r, sc = pickle.load(open(os.path.join(RES, 'nf_%s_%d.pkl' % (name, d['n0'])), 'rb'))[:2]
    A, w = gauss(16); fl = [(mpf(rho), Flow(e, c, deg)) for rho, deg, e, c in d['chi']]; G = [Poly(d['exps'], [two(x, y) for x, y in zip(c[0], c[1])], [two(x, y) for x, y in zip(c[2], c[3])]) for c in d['G']]
    rnd = random.Random(seed); rf = mpf(r['rho']); z = [mpc(mp.expjpi(2 * mpf(rnd.random()))) * q * (1 if rnd.random() < .6 else mpf(rnd.random())) for _ in (0, 1)]
    if max(abs(x) for x in z) < q: z[rnd.randrange(2)] *= 1 / max(abs(x) for x in z) * 0 + 1
    x = tuple((fx((v * rf).real), fx((v * rf).imag)) for v in z); start = x
    for rho, f in reversed(fl): x = scale(f.run(scale(x, 1 / rho), 1, A, w), rho)                  # Psi = P_3 o P_4 o ... o P_n0
    psi = tomp(x); x = tuple(g(x) for g in G)
    for rho, f in fl: x = scale(f.run(scale(x, 1 / rho), -1, A, w), rho)                            # Psi^-1
    out = [v / rf for v in tomp(x)]; I = [abs(v) ** 2 / 2 for v in out]; al = [mpf(s) for s in d['al']]; N = r['Nc']; m = N.shape[0]; res = []; eN = mpf(0)
    for j in (0, 1):
        ang = mpf(0)
        for a in range(m):
            for b in range(m - a):
                if a + b >= 2 and (a, b)[j]:
                    k = (a, b)[j]; mon = k * I[0] ** (a - (j == 0)) * I[1] ** (b - (j == 1)); ang += mpf(float(N[a, b])) * mon; eN += mpf(float(r['Nr'][a, b])) * mon * 2 * mp.pi
        res.append(abs(out[j] * mp.expjpi(-2 * (al[j] + ang)) - z[j]))
    y = max(abs(v) for v in z); phi = r['phi']; n0 = d['n0']; bound = sum(mpf(float(phi[k])) * y ** min(k, len(phi) - 1) for k in range(n0, len(phi)))
    er = d.get('er', np.zeros(n0 + 2)); u = max(max(abs(v) for v in tomp(q_)) for q_ in (start,)) + max(abs(a - v * rf) for a, v in zip(psi, z)); em = sum(mpf(float(e)) * u ** min(k, n0 + 1) for k, e in enumerate(er)) / rf
    nz = mp.sqrt(sum(abs(v * rf) ** 2 for v in z)); dz = mp.sqrt(sum(abs(a - v * rf) ** 2 for a, v in zip(psi, z))); beta = sum(4 * mpf(b) * nz / mpf(rho) for rho, _, b in r['disp'])
    return name, seed, float(y), float(max(res)), float(bound), float(eN + em), float(dz / nz), float(beta), time.time() - t0


if __name__ == '__main__':
    if sys.argv[1] == 'adderr': adderr(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == 'record': record(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        import multiprocessing as mpc_
        with mpc_.get_context('spawn').Pool(int(sys.argv[3])) as pool:
            for v in pool.imap_unordered(job, [(sys.argv[2], 1 + k, (1.0, 0.9, 0.8, 0.7)[k % 4]) for k in range(int(sys.argv[4]))]):
                print('%-10s point %2d |z|/r_f=%.2f: remainder %.2e  claimed bound %.2e (+ error of the map %.1e) %s | |Psi(z)-z|/|z| %.2e  claimed %.2e %s   [%.0f s]' % (v[0], v[1], v[2], v[3], v[4], v[5], 'ok' if v[3] <= v[4] + v[5] else 'VIOLATED', v[6], v[7], 'ok' if v[6] <= v[7] else 'VIOLATED', v[8]), flush=True)
