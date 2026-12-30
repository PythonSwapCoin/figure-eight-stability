"""Direct test of the certified return maps, sharing no code with them.

Full planar three-body problem in Cartesian coordinates (12 variables), Taylor method of order 44 in 50-digit arithmetic.
Random start points on the boundary of the region where the map enclosure is claimed; after the full number of collinear
crossings the end point is compared with the polynomial map; the difference must be smaller than the claimed error.
    python points.py procs seed name ...            (name G = figure-eight, sixth of a period with relabelled bodies)"""
import sys, os, time, pickle, random, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from mpmath import mp, mpf, matrix
mp.dps = 50
KC = dict(eight=3, moth1=8, moth2=14, butterfly3=12, bumblebee=33, h9=24, h10=24, m97_80=8, m31_16=7)


def taylor(q, v, m, K):
    """series of the 6 positions and 6 velocities"""
    q = [[x] for x in q]; v = [[x] for x in v]; pr = [(0, 1), (0, 2), (1, 2)]
    s = [[] for _ in pr]; g = [[] for _ in pr]
    for k in range(K):
        ac = [mpf(0)] * 6
        for c, (i, j) in enumerate(pr):
            dx = [[b - a for a, b in zip(q[2 * i + d], q[2 * j + d])] for d in range(2)]
            s[c].append(sum(dx[0][a] * dx[0][k - a] + dx[1][a] * dx[1][k - a] for a in range(k + 1)))
            if k == 0:
                g[c].append(s[c][0] ** mpf(-1.5))
            else:                                               # s g' = -3/2 s' g
                g[c].append(sum((-mpf(3) / 2 * a - (k - a)) * s[c][a] * g[c][k - a] for a in range(1, k + 1)) / (k * s[c][0]))
            for d in range(2):
                f = sum(dx[d][a] * g[c][k - a] for a in range(k + 1))
                ac[2 * i + d] += m[j] * f; ac[2 * j + d] -= m[i] * f
        for a in range(6):
            q[a].append(v[a][k] / (k + 1)); v[a].append(ac[a] / (k + 1))
    return q, v


def ev(c, t):
    r = mpf(0)
    for x in reversed(c):
        r = r * t + x
    return r


def flow(X, E, m3, sgn, crossings, K=44, eps=mpf(10) ** -44):
    m = [mpf(1), mpf(1), m3]; Q1, Q2, P1, P2 = X
    # transverse momenta b2,b3 of bodies 2,3:  Q1 b2+Q2 b3=0 (zero angular momentum), energy E
    pot = 1 / abs(Q1) + m3 / abs(Q2) + m3 / abs(Q1 - Q2); k0 = ((P1 + P2) ** 2 + P1 ** 2 + P2 ** 2 / m3) / 2; r = -Q2 / Q1
    b3 = sgn * mp.sqrt(2 * (E + pot - k0) / ((1 + r) ** 2 + r * r + 1 / m3)); b2 = r * b3
    q = [mpf(0), mpf(0), Q1, mpf(0), Q2, mpf(0)]; v = [-(P1 + P2), -(b2 + b3), P1, b2, P2 / m3, b3 / m3]
    t = mpf(0); n = 0; area = lambda q: (q[2] - q[0]) * (q[5] - q[1]) - (q[3] - q[1]) * (q[4] - q[0]); first = True
    while True:
        a, b = taylor(q, v, m, K)
        rad = min((abs(c[0]) + 1) and (max(abs(c[K]), abs(c[K - 1]), mpf(10) ** -200)) ** (-mpf(1) / K) for c in b)
        h = rad * eps ** (mpf(1) / K); h = min(h, mpf('.2'))
        at = lambda s: [ev(c, s) for c in a]
        N = 12; ar = [area(at(h * i / N)) for i in range(N + 1)]
        for i in range(N):
            if first and i == 0:
                continue
            if ar[i] * ar[i + 1] < 0:
                n += 1
                if n == crossings:
                    lo, hi = h * i / N, h * (i + 1) / N; x = (lo + hi) / 2
                    for _ in range(12):
                        f = area(at(x)); d = (area(at(x + mpf(10) ** -20)) - area(at(x - mpf(10) ** -20))) * mpf(10) ** 20 / 2; x -= f / d
                    assert lo - h / N < x < hi + h / N
                    return at(x), [ev(c, x) for c in b], t + x
        q = at(h); v = [ev(c, h) for c in b]; t += h; first = False


def section(q, v, m3, lab=(0, 1, 2)):
    m = [mpf(1), mpf(1), m3]; r = [q[2 * i:2 * i + 2] for i in lab]; p = [[m[i] * x for x in v[2 * i:2 * i + 2]] for i in lab]
    A = [r[1][d] - r[0][d] for d in range(2)]; B = [r[2][d] - r[0][d] for d in range(2)]; L = mp.sqrt(A[0] ** 2 + A[1] ** 2); e = [A[0] / L, A[1] / L]
    dot = lambda x: x[0] * e[0] + x[1] * e[1]
    return [L, dot(B), dot(p[1]), dot(p[2])]


def job(a):
    name, seed, scale = a; t0 = time.time()
    import numpy as np
    from certify import load, loadG
    G = name == 'G'; d = pickle.load(open(os.path.join(HERE, '..', 'results', 'orbit_%s.pkl' % ('eight' if G else name)), 'rb'))
    p, T, sc = loadG(int(os.environ.get('GN', '20'))) if G else load(name, 12 if name != 'bumblebee' else 8)
    two = lambda x: mpf(float(x[0])) + mpf(float(x[1])); X0 = [two(x) for x in d['X'][0]]
    if G:
        import numpy as _n
        f = _n.load(os.path.join(HERE, '..', 'results', 'section_eight.npz')); X0 = [two(x) for x in f['x']] if 'x' in f.files else X0
    Tm = matrix(4, 4)
    for i in range(4):
        for j in range(4):
            Tm[i, j] = two(T[i][j])
    rnd = random.Random(seed); xi = [mpf(rnd.choice((-1, 1))) if rnd.random() < .5 else mpf(rnd.uniform(-1, 1)) for _ in range(4)]; xi = [x * mpf(scale) for x in xi]
    y = Tm * matrix(xi) * mpf(sc); X = [X0[i] + y[i] for i in range(4)]; m3 = mpf(d['m3'][0]) / d['m3'][1]
    E = mpf(float(f['E'])) if G else mpf(d['E'])
    q, v, t = flow(X, E, m3, d['sgn'][0], 1 if G else 2 * KC[name])
    S = section(q, v, m3, (1, 2, 0) if G else (0, 1, 2)); z = Tm ** -1 * matrix([S[i] - X0[i] for i in range(4)]) / mpf(sc)
    alg = p[0].alg; mono = []
    for e in alg.exps:
        w = mpf(1)
        for i in range(4):
            w *= xi[i] ** int(e[i])
        mono.append(w)
    dif, bnd = [], []
    for i in range(4):
        w = sum((mpf(float(h)) + mpf(float(l))) * u for h, l, u in zip(p[i].h, p[i].l, mono)); dif.append(float(abs(w - z[i])))
        bnd.append(float(sum(p[i].er[k] * scale ** k for k in range(len(p[i].er)))))
    # part of the difference that is not explained by the low-degree error floor: size of the last kept degree
    return name, seed, scale, max(dif), max(bnd), float(t), time.time() - t0


if __name__ == '__main__':
    import multiprocessing as mpc
    names = sys.argv[3:]; s0 = int(sys.argv[2])
    with mpc.get_context('spawn').Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(job, [(n, s0 + k, sc) for n in names for k, sc in enumerate((1.0, 0.5) if len(names) > 1 else (1.0, 1.0, 0.5))], chunksize=1):
            print('%-10s point %d (scale %.1f): difference %.2e  claimed bound %.2e  %s   time to return %.10f   [%.0f s]' % (*r[:5], 'ok' if r[3] <= r[4] else 'VIOLATED', *r[5:]), flush=True)
