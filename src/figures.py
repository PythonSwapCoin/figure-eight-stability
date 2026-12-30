"""Figures of the paper -> paper/fig_*.svg|pdf|png :  python figures.py [laps nine nudge]"""
import os, sys, json, math, pickle
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', 'results'); PAP = os.path.join(HERE, '..', 'paper')
KF = os.environ.get('KATEX_FONTS', '')                                                            # folder with the KaTeX fonts of the paper; without it the default font is used
if os.path.exists(KF):
    for f in ('Main-Regular', 'Main-Italic', 'Main-Bold'): fm.fontManager.addfont(os.path.join(KF, 'KaTeX_%s.ttf' % f))
    plt.rcParams['font.family'] = 'KaTeX_Main'
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.size': 10, 'axes.unicode_minus': False, 'svg.fonttype': 'path', 'axes.linewidth': .6})
INK, SEC, GRID, C = '#191919', '#666666', '#e3e3e3', ['#257de0', '#f47230', '#00b894']
KC = dict(eight=3, moth1=8, moth2=14, butterfly3=12, bumblebee=33, h9=24, h10=24, m97_80=8, m31_16=7)
UW = dict(eight=(.347117, .532725), moth1=(.464445, .396060), moth2=(.439166, .452968), butterfly3=(.405916, .230163), bumblebee=(.184278, .587188), h9=(.230257, .569655), h10=(.423263, .566236), m97_80=(.354551, .586349), m31_16=(.669159, .793482))
NAME = dict(eight='figure-eight', moth1='moth I', moth2='moth II', butterfly3='butterfly III', bumblebee='bumblebee', h9='orbit 9', h10='orbit 10', m97_80='third mass 97/80', m31_16='third mass 31/16')


def save(fig, name):
    for e in ('svg', 'pdf', 'png'): fig.savefig(os.path.join(PAP, 'fig_%s.%s' % (name, e)), dpi=220, bbox_inches='tight', pad_inches=.03)
    plt.close(fig)


def rhs(m):
    m = np.asarray(m, float)
    def f(t, y):
        q = y[:6].reshape(3, 2); a = np.zeros((3, 2))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            d = q[j] - q[i]; g = d / (d @ d) ** 1.5; a[i] += m[j] * g; a[j] -= m[i] * g
        return np.concatenate([y[6:], a.ravel()])
    return f


def orbit(name, T, N=4000):
    u, w = UW[name]; m3 = {'m97_80': 97 / 80, 'm31_16': 31 / 16}.get(name, 1.)
    y0 = np.array([-1, 0, 1, 0, 0, 0, u, w, u, w, -2 * u / m3, -2 * w / m3])
    s = solve_ivp(rhs((1, 1, m3)), (0, T), y0, method='DOP853', rtol=1e-12, atol=1e-12, t_eval=np.linspace(0, T, N)); return s.y[:6].reshape(3, 2, -1)


def laps():
    L = pickle.load(open(os.path.join(R, 'laps_G.pkl'), 'rb')); S = json.load(open(os.path.join(R, 'statement.json')))['eight']; Rs = L['Rs']
    r = 10 ** np.linspace(-11.3, -2.45, 700); poly = np.zeros_like(r)
    for k, a in L['exact'].items():                            # valid for all radii below the grid point
        for Ri, n in zip(Rs, a):
            if n > 1: poly = np.maximum(poly, np.where(2 * r <= Ri, math.log10(n) + (k - 1) * np.log10(Ri / (2 * r)), 0))
    W = pickle.load(open(os.path.join(R, 'sweep_G.pkl'), 'rb')); g = {float('%.6g' % x): max(a[i] for md in ('exact', 'float') for a in L[md].values()) for i, x in enumerate(Rs)}
    for x, n in zip(W['Rs'], W['N'][0]): g[float('%.6g' % x)] = max(n, g.get(float('%.6g' % x), 0))      # certified grid values, joined by straight lines
    gx = np.array(sorted(g)); gy = np.log10([g[x] for x in gx]); m = 2 * r >= gx[0]; poly[m] = np.maximum(poly[m], np.interp(np.log(2 * r[m]), np.log(gx), gy, right=0))
    ex = S['c'] * r ** (-2 / 3) / math.log(10); r = r[(poly > 1)]; ex = ex[-len(r):] if len(ex) != len(r) else ex; poly = poly[poly > 1]
    cross = r[np.argmin(np.abs(np.log(ex / poly)))]; dig = float(np.interp(math.log(cross), np.log(r), poly))
    fig, ax = plt.subplots(figsize=(5.2, 3.4)); ax.set_xscale('log'); ax.set_yscale('log')
    ax.plot(r, poly, color=C[1], lw=2, solid_capstyle='round'); m = ex > .8; ax.plot(r[m], ex[m], color=C[0], lw=2, solid_capstyle='round')
    ax.axhline(math.log10(13.8e9 / 1.0068), color=SEC, lw=1.2, ls=(0, (5, 3.5)), zorder=1); ax.set_ylim(1, 5000); ax.set_xlim(r[0], 4e-3)
    ax.text(1.5e-11, 11.2, 'age of the universe', color=SEC, va='bottom', fontsize=9)
    ax.text(5e-6, 110, 'approximate integrals\n(Theorem 2)', color=INK, fontsize=9, ha='left', va='center'); ax.text(2.6e-10, 900, 'exponential bound\n(Theorem 1)', color=INK, fontsize=9, ha='left', va='center')
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(['1', '10', '100', '1000']); ax.minorticks_off(); ax.set_xticks([1e-11, 1e-9, 1e-7, 1e-5, 1e-3])
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right')]; [ax.spines[s].set_color('#b5b5b5') for s in ('left', 'bottom')]; ax.tick_params(length=0, colors=SEC)
    ax.set_xlabel('starting radius $r$', color=INK); ax.set_ylabel('digits of the certified lap number', color=INK); save(fig, 'laps')
    json.dump(dict(cross=float(cross), digits=dig), open(os.path.join(R, 'cross.json'), 'w')); print('exponential bound better below r=%.2e, digits %.0f' % (cross, dig))


def nine():
    names = list(NAME); fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.2)); ext = []
    tm = {n: sum(pickle.load(open(os.path.join(R, 'orbit_%s.pkl' % n), 'rb'))['ts']) for n in names}; tm['eight'] = 6.325913982917770
    for n, ax in zip(names, axs.ravel()):
        q = orbit(n, float(tm[n]), 24000 if tm[n] > 20 else 6000); ext.append((n, np.abs(q[:, 0]).max(), np.abs(q[:, 1]).max(), float(np.abs(q[:, :, -1] - np.array([[-1, 0], [1, 0], [0, 0]])).max())))
        for b in range(3):
            if n == 'eight' and b: continue
            ax.plot(q[b, 0], q[b, 1], color=C[b] if n != 'eight' else '#9a9a9a', lw=.8 if tm[n] < 20 else .45, alpha=.95, solid_joinstyle='round')
        for b, x in enumerate((-1, 1, 0)): ax.plot([x], [0], 'o', ms=6.5, color=C[b], mec='white', mew=1.2, zorder=5)
        ax.set_title(NAME[n], fontsize=10, color=INK, pad=2); ax.text(.5, -.02, 'period %.2f,  $K=%d$' % (tm[n], KC[n]), transform=ax.transAxes, ha='center', va='top', fontsize=8.5, color=SEC); ax.set_aspect('equal'); ax.axis('off')
    X = max(e[1] for e in ext) * 1.04; Y = max(e[2] for e in ext) * 1.04
    for ax in axs.ravel(): ax.set_xlim(-X, X); ax.set_ylim(-Y, Y)
    fig.subplots_adjust(wspace=.04, hspace=.34); save(fig, 'nine'); print(ext)


def nudge():
    ph = json.load(open(os.path.join(R, 'physical3.json'))); w = math.ceil((ph['OUT']['pos'] + 5e-6) * 1e4) / 1e4; km = math.floor(ph['eps'] * 1.495978707e8 / 10) * 10
    q = orbit('eight', 6.325913982917770, 3000)[0]; fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=(1.72, 1)))
    d = np.gradient(q, axis=1); n = np.array([-d[1], d[0]]) / np.hypot(*d); a.fill(np.r_[(q + w * n)[0], (q - w * n)[0][::-1]], np.r_[(q + w * n)[1], (q - w * n)[1][::-1]], color='#9dc8f7', lw=0, zorder=1)
    a.plot(q[0], q[1], color='#0f4a96', lw=.5, zorder=2); u = np.array(UW['eight'])
    for i, (x, v) in enumerate((((-1, 0), u), ((1, 0), u), ((0, 0), -2 * u))):
        a.add_patch(FancyArrowPatch(x, np.array(x) + .32 * v, arrowstyle='-|>', mutation_scale=9, lw=1.3, color=INK, zorder=4, shrinkA=4, shrinkB=0)); a.plot(*x, 'o', ms=9, color=C[i], mec='white', mew=1.6, zorder=5)
    a.plot([-1, 0], [-.63, -.63], color=SEC, lw=1.2); [a.plot([x, x], [-.655, -.605], color=SEC, lw=1.2) for x in (-1, 0)]; a.text(-.5, -.68, '1 astronomical unit', ha='center', va='top', color=SEC, fontsize=9)
    a.set_aspect('equal'); a.set_xlim(-1.2, 1.2); a.set_ylim(-.82, .58); a.axis('off')
    a.text(1.14, -.66, 'blue band: %s million km\non each side of the curve' % ('%.1f' % (math.ceil(w * 149.5978707 * 10) / 10)), ha='right', va='center', fontsize=9, color=INK)
    e = 6371 / km; b.add_patch(Circle((0, 0), 1, color='#cce3fd', lw=0)); b.add_patch(Circle((0, 0), .03, color=INK, lw=0)); b.add_patch(Circle((-.42, -.38), e, color='#8a8a8a', lw=0)); b.text(-.42 + e + .06, -.38, 'the Earth', va='center', fontsize=9, color=INK)
    b.add_patch(FancyArrowPatch((0, 0), (math.cos(.62), math.sin(.62)), arrowstyle='-|>', mutation_scale=9, lw=1.3, color=INK, shrinkA=0, shrinkB=0)); b.text(.12, .5, '{:,} km'.format(km).replace(',', ' '), ha='center', va='center', fontsize=9, color=INK)
    b.text(.07, -.05, "the star's centre", ha='left', va='top', fontsize=9, color=INK); b.set_aspect('equal'); b.set_xlim(-1.08, 1.08); b.set_ylim(-1.3, 1.08); b.axis('off'); b.text(0, -1.1, 'and any change of velocity up to %.1f m/s' % (math.floor(ph['eps'] * 29.7847 * 1e4) / 10), ha='center', va='top', fontsize=9, color=INK)
    fig.subplots_adjust(wspace=.02); save(fig, 'nudge'); print('band', w, 'km', km)


if __name__ == '__main__':
    for f in sys.argv[1:] or ('laps', 'nine', 'nudge'): globals()[f]()
