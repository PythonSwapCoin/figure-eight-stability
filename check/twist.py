"""Independent computation of the twist coefficients N2, N3 of a return map from its certified 5-jet (results/jet_*.pkl).

Different method from src/normalize.py: no symplectic normalising transformation is used.  The invariant tori are
parameterised formally,  F(K(zeta)) = K(zeta_j lambda_j exp(2 pi i nu_j(|zeta|^2))),  and the actions of the tori are
computed as loop integrals  I_j = (1/4 pi) int Im sum conj(z_l) dz_l = (1/2) sum_l sum_k k_j |c_{l,k}|^2.
That the frequencies nu(I) come out as a gradient is a check in itself.       python twist.py name ..."""
import os, sys, pickle, itertools
from mpmath import mp, mpf, mpc, matrix
mp.dps = 55
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
EXPS = [(a, b, c, d) for g in range(6) for a in range(g, -1, -1) for b in range(g - a, -1, -1) for c in range(g - a - b, -1, -1) for d in [g - a - b - c]]
D = 5


def mul(p, q, top=D):
    r = {}
    for a, x in p.items():
        sa = sum(a)
        for b, y in q.items():
            if sa + sum(b) <= top:
                k = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]); r[k] = r.get(k, 0) + x * y
    return r


def add(p, q, s=1):
    r = dict(p)
    for k, y in q.items():
        r[k] = r.get(k, 0) + s * y
    return r


def comp(p, sub):
    """p(sub_1..sub_4), sub without constant terms"""
    pw = [[{(0, 0, 0, 0): mpc(1)}] for _ in range(4)]
    for i in range(4):
        for _ in range(D):
            pw[i].append(mul(pw[i][-1], sub[i]))
    r = {}; cache = {}
    for k, x in p.items():
        a = (k[0], k[1]); b = (k[2], k[3])
        if (0, a) not in cache:
            cache[0, a] = mul(pw[0][a[0]], pw[1][a[1]])
        if (1, b) not in cache:
            cache[1, b] = mul(pw[2][b[0]], pw[3][b[1]])
        r = add(r, mul(cache[0, a], cache[1, b]), x)
    return r


bar = lambda p: {(k[2], k[3], k[0], k[1]): mp.conj(x) for k, x in p.items()}


def twist(name):
    d = pickle.load(open(os.path.join(RES, 'jet_%s.pkl' % name), 'rb')); se, P = d['se'], d['P']
    # physical scale: local coordinate = 2^-se xi, coefficients of degree k get 2^(se(k-1))
    F = [{e: mpf(c) * mpf(2) ** (se * (sum(e) - 1) - P) for e, c in zip(EXPS, f) if sum(e)} for f in d['c']]
    unit = [tuple(int(i == j) for j in range(4)) for i in range(4)]
    M = matrix(4, 4)
    for i in range(4):
        for j in range(4):
            M[i, j] = F[i][unit[j]]
    # exact linear normalisation: eigenvectors of M (the frame T0 already makes M a rotation up to ~1e-25)
    al = [mp.atan2(M[2 + j, j] - M[j, 2 + j], M[j, j] + M[2 + j, 2 + j]) / (2 * mp.pi) for j in range(2)]
    # to complex variables z=x+iy, w=x-iy
    h = mpf(1) / 2; X = [{unit[0]: h, unit[2]: h}, {unit[1]: h, unit[3]: h}, {unit[0]: mpc(0, -h), unit[2]: mpc(0, h)}, {unit[1]: mpc(0, -h), unit[3]: mpc(0, h)}]
    G = [comp(f, X) for f in F]; Z = [add(G[j], {k: mpc(0, 1) * x for k, x in G[2 + j].items()}) for j in range(2)]
    lam = [mp.expjpi(2 * a) for a in al]
    lin = max([abs(Z[j].get(unit[i], 0) - (lam[j] if i == j else 0)) for j in range(2) for i in range(4)])
    for j in range(2):
        for i in range(4):
            Z[j][unit[i]] = lam[j] if i == j else mpc(0)
    K = [{unit[0]: mpc(1)}, {unit[1]: mpc(1)}]; nu = [{}, {}]                 # nu_j[(p,q)] coefficient of |zeta1|^2p |zeta2|^2q
    for deg in range(2, D + 1):
        L = [comp(Z[j], K + [bar(K[0]), bar(K[1])]) for j in range(2)]
        # Lambda_j = lam_j zeta_j exp(2 pi i nu_j)
        La = []
        for j in range(2):
            nn = {(p, q, p, q): 2j * mp.pi * x for (p, q), x in nu[j].items()}; e = {(0, 0, 0, 0): mpc(1)}; pw = e
            for k in (1, 2):
                pw = {a: x / k for a, x in mul(pw, nn).items()}; e = add(e, pw)
            La.append(mul({unit[j]: lam[j]}, e))
        Rr = [comp(K[j], La + [bar(La[0]), bar(La[1])]) for j in range(2)]
        for j in range(2):
            for k in [e for e in EXPS if sum(e) == deg]:
                r = L[j].get(k, mpc(0)) - Rr[j].get(k, mpc(0)); w = (k[0] - k[2], k[1] - k[3])
                if w == (int(j == 0), int(j == 1)):
                    p = (k[2], k[3]); nu[j][p] = nu[j].get(p, 0) + r / (lam[j] * 2j * mp.pi)
                else:                                                        # lam_j K + r = lam^w K
                    K[j][k] = r / (lam[0] ** w[0] * lam[1] ** w[1] - lam[j])
    imag = max(abs(mp.im(x)) for v in nu for x in v.values())
    # actions as functions of s_j=|zeta_j|^2
    act = [{}, {}]
    for j in range(2):
        for l in range(2):
            four = {}
            for k, x in K[l].items():
                four.setdefault((k[0] - k[2], k[1] - k[3]), []).append((k, x))
            for w, t in four.items():
                for (a, x), (b, y) in itertools.product(t, t):
                    # |c|^2 : monomials zeta^a zetabar^a' ... moduli powers add up
                    e = (mpf(a[0] + a[2] + b[0] + b[2]) / 2, mpf(a[1] + a[3] + b[1] + b[3]) / 2)
                    if e[0] + e[1] <= 2:
                        act[j][e] = act[j].get(e, 0) + mpf(w[j]) / 2 * mp.re(x * mp.conj(y))
    A = [[act[j].get((mpf(p), mpf(q)), mpf(0)) for p, q in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))] for j in range(2)]
    # invert I=I(s) to second order:  s = 2 I - ...,   nu_j(I)
    N = {}; g = []
    for j in range(2):
        c = {k: mp.re(x) for k, x in nu[j].items()}; l1, l2 = c[1, 0], c[0, 1]
        # s1 = 2 I1 - 2 (A[0][2] s1^2 + A[0][3] s1 s2 + A[0][4] s2^2), s=2I inside
        quad = {}
        for idx, (p, q) in enumerate(((2, 0), (1, 1), (0, 2))):
            quad[p, q] = 4 * c.get((p, q), mpf(0)) - 8 * (l1 * A[0][2 + idx] + l2 * A[1][2 + idx])
        g.append(dict(l=(2 * l1, 2 * l2), q=quad))
    N[2, 0] = g[0]['l'][0] / 2; N[1, 1] = g[0]['l'][1]; N[0, 2] = g[1]['l'][1] / 2; c11 = g[1]['l'][0]
    N[3, 0] = g[0]['q'][2, 0] / 3; N[2, 1] = g[0]['q'][1, 1] / 2; N[1, 2] = g[0]['q'][0, 2]; N[0, 3] = g[1]['q'][0, 2] / 3
    grad = max(abs(c11 / N[1, 1] - 1), abs(g[1]['q'][2, 0] / N[2, 1] - 1), abs(g[1]['q'][1, 1] / (2 * N[1, 2]) - 1))
    return al, N, lin, imag, grad


if __name__ == '__main__':
    import multiprocessing as mpc_
    names = sys.argv[1:]
    with mpc_.get_context('spawn').Pool(min(4, len(names))) as pool:
        for name, (al, N, lin, imag, grad) in zip(names, pool.imap(twist, names)):
            print('%s: rotation numbers %s %s  (linear part is a rotation up to %.1e, imaginary parts %.1e, gradient test %.1e)' % (name, mp.nstr(al[0], 22), mp.nstr(al[1], 22), float(lin), float(imag), float(grad)))
            print('   ', '  '.join('N%d%d=%s' % (*k, mp.nstr(v, 16)) for k, v in N.items()))
            for f in ('nf_%s_18.pkl' % name, 'nf_%s_12.pkl' % name):
                f = os.path.join(RES, f)
                if os.path.exists(f):
                    r, sc = pickle.load(open(f, 'rb'))[:2]; R = sc * r['rho']; w = 0; rel = 0
                    for k, v in N.items():
                        s = R ** (2 * sum(k) - 2); d = abs(mpf(float(r['Nc'][k])) / s - v); w = max(w, float(d / (mpf(float(r['Nr'][k])) / s + abs(v) * mpf(10) ** -14))); rel = max(rel, float(d / abs(v)))
                    print('    against %s: largest difference / claimed error = %.2e, largest relative difference %.1e' % (os.path.basename(f), w, rel)); break
