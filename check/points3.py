"""Direct test of the certified 7-variable map (nudges in any direction) and of the change of the integrals J, sharing no code with them.

Full three-body problem in space, Cartesian coordinates (18 variables), Taylor method of order 40 in 50-digit arithmetic.
Start points: random points with |z1|=R1, |z2|=R2, |lambda|=s, turned by a random rotation in space.  The state on the section is found
by solving the defining equations with Newton's method.  At the next crossing the section coordinates are measured and compared.
    python points3.py map3_file count procs R1 R2 s [J-file k]"""
import sys, os, time, random, warnings
warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
from mpmath import mp, mpf, matrix
import numpy as np
mp.dps = 50
two = lambda x: mpf(float(x[0])) + mpf(float(x[1])); dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; sub = lambda a, b: [x - y for x, y in zip(a, b)]


def taylor(q, v, K):
    q = [[[x] for x in b] for b in q]; v = [[[x] for x in b] for b in v]; pr = [(0, 1), (0, 2), (1, 2)]; s = [[] for _ in pr]; g = [[] for _ in pr]
    for k in range(K):
        ac = [[mpf(0)] * 3 for _ in range(3)]
        for c, (i, j) in enumerate(pr):
            dx = [[b - a for a, b in zip(q[i][d], q[j][d])] for d in range(3)]; s[c].append(sum(dx[d][a] * dx[d][k - a] for d in range(3) for a in range(k + 1)))
            g[c].append(s[c][0] ** mpf(-1.5) if k == 0 else sum((-mpf(3) / 2 * a - (k - a)) * s[c][a] * g[c][k - a] for a in range(1, k + 1)) / (k * s[c][0]))
            for d in range(3): f = sum(dx[d][a] * g[c][k - a] for a in range(k + 1)); ac[i][d] += f; ac[j][d] -= f
        for b in range(3):
            for d in range(3): q[b][d].append(v[b][d][k] / (k + 1)); v[b][d].append(ac[b][d] / (k + 1))
    return q, v


def ev(c, t):
    r = mpf(0)
    for x in reversed(c): r = r * t + x
    return r


def rotation(rnd):
    a = [mpf(rnd.gauss(0, 1)) for _ in range(4)]; n = mp.sqrt(sum(x * x for x in a)); w, x, y, z = [t / n for t in a]
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def state(X, b3, q3, l3, E):
    """bodies 1,2 on the first axis, velocity of body 3 in the plane of axes 1,2, body 3 in the plane of axes 1,3 at height b3, velocity of
    body 2 with third component q3;  third component of the angular momentum l3, energy E"""
    Q1, Q2, P1, P2 = X

    def make(u):
        q2, s = u; p2 = [P1, q2, q3]; p3 = [P2, s, mpf(0)]; p1 = [-(a + b) for a, b in zip(p2, p3)]; q = [[mpf(0)] * 3, [Q1, mpf(0), mpf(0)], [Q2, mpf(0), b3]]; return q, [p1, p2, p3]

    def eqs(*u):
        q, p = make(u); L = [sum(cross(q[b], p[b])[d] for b in range(3)) for d in range(3)]; H = sum(dot(a, a) for a in p) / 2 - sum(1 / mp.sqrt(dot(sub(q[i], q[j]), sub(q[i], q[j]))) for i, j in ((0, 1), (0, 2), (1, 2)))
        return [L[2] - l3, H - E]
    u = mp.findroot(eqs, (mpf('-0.53'), mpf('1.065')), tol=mpf(10) ** -90, maxsteps=30); return make(list(u))


def measure(q, p, lab):
    """section coordinates and spin components of a state on the section, bodies in the order lab"""
    r = [q[i] for i in lab]; w = [p[i] for i in lab]; A = sub(r[1], r[0]); B = sub(r[2], r[0]); a = mp.sqrt(dot(A, A)); e1 = [x / a for x in A]; M = cross(A, w[2]); m = mp.sqrt(dot(M, M)); e3 = [x / m for x in M]; e2 = cross(e3, e1)
    cm = [sum(q[b][d] for b in range(3)) / 3 for d in range(3)]; L = [sum(cross(sub(q[b], cm), p[b])[d] for b in range(3)) for d in range(3)]
    return [a, dot(B, e1), dot(w[1], e1), dot(w[2], e1)], [dot(B, e3), dot(w[1], e3), dot(L, e3)], dot(B, e2), mp.sqrt(dot(L, L))


def sigma(q, p):
    A = sub(q[1], q[0]); B = sub(q[2], q[0]); C = sub(B, A); return dot(cross(A, B), cross(C, p[0]))


def nxt(q, p, K=40, eps=mpf(10) ** -44):
    t = mpf(0); first = True
    while True:
        a, b = taylor(q, p, K); top = max(abs(b[i][d][j]) for i in range(3) for d in range(3) for j in (K, K - 1)); h = min(mpf('.2'), (eps / top) ** (mpf(1) / K)); at = lambda s: ([[ev(c, s) for c in x] for x in a], [[ev(c, s) for c in x] for x in b]); N = 8; v = [sigma(*at(h * i / N)) for i in range(N + 1)]
        for i in range(1 if first else 0, N):
            if v[i] * v[i + 1] < 0 and t + h * i / N > .9:                                     # (sigma also vanishes at t=0.347, where the bodies are not close to a line)
                x = mp.findroot(lambda s: sigma(*at(s)), (h * i / N, h * (i + 1) / N), solver='anderson', tol=mpf(10) ** -84); return *at(x), t + x
        q, p = at(h); t += h; first = False


def job(a):
    name, seed, R1, R2, s, jf, k = a; rnd = random.Random(seed); f = np.load(os.path.join(RES, name)); g = np.load(os.path.join(RES, 'section_eight.npz')); fr = np.load(os.path.join(RES, 'frame3d.npz')); X0 = [two(x) for x in g['x']]; T = matrix(4, 4); V = matrix(2, 2); c = [two(x) for x in fr['c']]
    for i in range(4):
        for j in range(4): T[i, j] = two(g['T'][i][j])
    for i in range(2):
        for j in range(2): V[i, j] = two(fr['V'][i][j])
    th = [rnd.uniform(0, 2 * np.pi) for _ in range(2)]; e = [rnd.gauss(0, 1) for _ in range(3)]; m = sum(x * x for x in e) ** .5; lam = [mpf(x / m) * mpf(s) for x in e]; z = [mpf(R1) * mp.cos(th[0]), mpf(R2) * mp.cos(th[1]), mpf(R1) * mp.sin(th[0]), mpf(R2) * mp.sin(th[1])]

    Q1s, Q2s, P1s, P2s = X0; s0 = state(X0, mpf(0), mpf(0), mpf(0), mpf(float(g['E'])))[1][2][1]; W = matrix(2, 2)
    for j in range(2): W[0, j] = -V[0, j] / s0; W[1, j] = (-V[0, j] / s0 * P2s - V[1, j]) / Q1s                 # coordinates of the vertical degrees of freedom: (b3, q3) = W (lam1, lam2)

    def tolocal(X, l): zz = T ** -1 * matrix([X[i] - X0[i] for i in range(4)]); h = W ** -1 * matrix(l[:2]); return [h[0], h[1], l[2]] + [zz[i] - c[i] * l[2] for i in range(4)]
    X = T * matrix([z[i] + c[i] * lam[2] for i in range(4)]); X = [X0[i] + X[i] for i in range(4)]; lh = W * matrix(lam[:2]); q, p = state(X, lh[0], lh[1], lam[2], mpf(float(g['E']))); L0 = measure(q, p, (0, 1, 2))[3]; O = rotation(rnd); ro = lambda x: [dot(r, x) for r in O]; sh = [mpf(rnd.random()) for _ in range(3)]
    q = [[a + b for a, b in zip(ro(x), sh)] for x in q]; p = [ro(x) for x in p]; q1, p1, t = nxt(q, p); X1, l1, off, L1 = measure(q1, p1, (1, 2, 0)); u1 = tolocal(X1, l1); sc, sl = float(f['sc']), float(f['scl']); scal = [sl] * 3 + [sc] * 4
    # polynomial map at the same point
    n = int(f['n']); sys.path.insert(0, os.path.join(HERE, '..', 'src3d')); from talg import TAlg
    alg = TAlg(n, min(4, n)); u = [lam[0] / sl, lam[1] / sl, lam[2] / sl] + [x / sc for x in z]; pw = [[mpf(1)] for _ in range(7)]
    for i in range(7):
        for _ in range(n): pw[i].append(pw[i][-1] * u[i])
    out = [mpf(0)] * 7; H, Lo = f['h'], f['l']; rho = float(max(abs(x) for x in u)); val = lambda e: pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]] * pw[3][e[3]] * pw[4][e[4]] * pw[5][e[5]] * pw[6][e[6]]; mono = {}
    size = np.array([1.] * alg.size)
    for i in range(7): size = size * float(abs(u[i])) ** alg.exps[:, i]
    keep = np.nonzero(np.abs(H).max(axis=0) * size > 1e-24)[0]
    for j in keep:
        x = val(alg.exps[j])
        for i in range(7):
            if H[i, j]: out[i] += (mpf(float(H[i, j])) + mpf(float(Lo[i, j]))) * x
    err = [float(abs(out[i] - u1[i] / scal[i])) for i in range(7)]; bound = [float((f['er'][i] * rho ** np.arange(n + 2.)).sum()) for i in range(7)]; txt = ''; dj = None
    if jf:
        J = np.load(jf)['J']; w1 = [u1[i] / scal[i] for i in range(7)]; k = int(k); dj = []
        for q_ in range(2):
            ix = np.nonzero((J[q_] != 0) & (alg.deg <= k))[0]; pa = [[mpf(1)] for _ in range(7)]; pb = [[mpf(1)] for _ in range(7)]
            for i in range(7):
                for _ in range(k): pa[i].append(pa[i][-1] * u[i]); pb[i].append(pb[i][-1] * w1[i])
            s_ = mpf(0)
            for j in ix:
                e = alg.exps[j]; x = y = mpf(float(J[q_, j]))
                for i in range(7):
                    if e[i]: x *= pa[i][e[i]]; y *= pb[i][e[i]]
                s_ += y - x
            dj.append(float(s_))
    lin = float(L1 / L0 - 1); kap = float(L0 / mpf(s) - 1); return max(e / b for e, b in zip(err, bound)), max(err), max(bound), dj, 'seed %d  t=%.6f  off-section %.0e  |L| rel. change %.0e  |L|/|lam|-1 %.1e  |map-integration| %.1e  bound %.1e  worst ratio %.2e' % (seed, float(t), float(abs(off)), lin, kap, max(err), max(bound), max(e / b for e, b in zip(err, bound))) + ('   change of J: %.2e %.2e' % tuple(dj) if dj else '')


if __name__ == '__main__':
    import multiprocessing as mpc
    name, cnt, procs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R = [float(x) for x in sys.argv[4:7]]; jf, k = (sys.argv[7], sys.argv[8]) if len(sys.argv) > 8 else ('', 0); worst = 0; D = []; t0 = time.time()
    with mpc.get_context('spawn').Pool(procs) as pool:
        for r, e, b, dj, txt in pool.imap(job, [(name, 100 + i, *R, jf, k) for i in range(cnt)]):
            worst = max(worst, r); D.append(dj); print(txt, flush=True)
    print('worst ratio (difference / claimed bound): %.3e' % worst, ' largest change of J: ' + ' '.join('%.3e' % x for x in np.abs(np.array(D)).max(axis=0)) if jf else '', ' [%.0f s]' % (time.time() - t0)); print('ALL BELOW THE BOUND' if worst < 1 else 'FAILURE')
